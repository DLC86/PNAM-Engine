// SPDX-License-Identifier: GPL-3.0-only
#include "training_model_layout.h"
#include "json.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

struct PnamTrainingModelLayout {
    std::array<std::vector<float>,2> storage;
    std::string info;
};

namespace pnam::training_model_layout {
using Json=nlohmann::json;
void require(bool ok,const char* why){if(!ok)throw std::invalid_argument(why);}
size_t integer(const Json& j) {
    require(j.is_number_integer()&&(j.is_number_unsigned()||j.get<int64_t>()>=0),"Invalid model layout integer");
    const auto n=j.get<uint64_t>();
    require(n<=std::numeric_limits<size_t>::max(),"Model layout integer overflow");
    return size_t(n);
}
float weight(const Json& j) {
    require(j.is_number(),"Invalid model weight");
    const auto v=j.get<float>();
    require(std::isfinite(v),"Non-finite model weight");
    return v;
}
std::string activation_name(const Json& x) {
    const auto v=x.is_object()?x.value("type",x.value("name",Json())):x;
    require(v=="LeakyReLU"||v=="Fasttanh","Unsupported A2 activation");
    return v.get<std::string>();
}
std::string acoustic(const Json& config) {
    auto layers=config.value("layers",config.value("layers_configs",Json()));
    if(layers.empty())return activation_name(config.value("activation",Json("LeakyReLU")));
    require(layers.is_array(),"Invalid A2 layers");
    std::string name;
    auto one=[&](const Json& v){auto next=activation_name(v);require(name.empty()||name==next,"A2 requires uniform acoustic activation");name=std::move(next);};
    for(const auto& layer:layers) {
        const auto v=layer.value("activation",Json("LeakyReLU"));
        if(v.is_array())for(const auto& n:v)one(n);else one(v);
    }
    require(!name.empty(),"Missing A2 activation");return name;
}
int channels(size_t count) {
    for(int c:{3,8,16})if(count==size_t(179*c*c+86*c+1))return c;
    throw std::invalid_argument("Unsupported A2 weight count");
}
size_t product(const Json& shape) {
    require(shape.is_array()&&!shape.empty()&&shape.size()<=2,"Invalid conditioner tensor rank");
    size_t n=1;
    for(const auto& dim:shape){auto d=integer(dim);require(d&&d<=std::numeric_limits<size_t>::max()/n,"Invalid conditioner tensor size");n*=d;}
    return n;
}
size_t learned_count(const Json& child,bool film) {
    const auto activation=child.at("config").at(film?"film":"hypernet").value("activation",Json("ReLU"));
    const auto name=activation.is_object()?activation.value("name",Json()):activation;
    const std::array<const char*,6> names{"LearnablePReLU","ParametricSwish","ParametricSoftplus","AdaptiveTanh","Rational","Spline"};
    const std::array<size_t,6> counts{1,1,1,2,3,5};
    for(size_t i=0;i<names.size();++i)if(name==names[i])return counts[i];
    return 0;
}
Json conditioner_slots(const Json& shapes,size_t base,size_t count,size_t learned) {
    require(shapes.is_array()&&shapes.size()>=2,"Missing conditioner shapes");
    Json slots=Json::array();
    size_t pos=base,previous=0;
    for(size_t i=0;i<shapes.size();) {
        require(i+1<shapes.size(),"Missing conditioner bias");
        const auto& w=shapes.at(i);const auto& b=shapes.at(i+1);
        require(w.is_array()&&w.size()==2&&b.is_array()&&b.size()==1,"Invalid conditioner weight/bias shapes");
        const auto out=integer(w[0]),in=integer(w[1]);
        require(out==integer(b[0])&&(!previous||in==previous),"Invalid conditioner layer dimensions");
        previous=out;
        auto slot=[&](const Json& shape){
            const auto n=product(shape);require(pos<=count&&n<=count-pos,"Conditioner tensor exceeds storage");
            slots.push_back({{"offset",pos},{"shape",shape},{"count",n}});pos+=n;
        };
        slot(w);slot(b);i+=2;
        if(i<shapes.size()&&learned) {
            const auto& coeff=shapes.at(i++);
            require(coeff.is_array()&&coeff.size()==1&&integer(coeff[0])==learned,"Invalid learned activation coefficient shape");
            slot(coeff);
            require(i<shapes.size(),"Missing conditioner readout");
        }
    }
    require(previous&&pos<=count&&count-pos==previous,"Invalid conditioner anchor size");
    return {{"params",slots},{"trainable_count",pos},{"anchor_count",previous}};
}
PnamTrainingModelLayout* create(const char* template_json) {
    require(template_json,"Missing training model template");
    const Json t=Json::parse(template_json);
    const auto& model=t.at("model");const auto& children=model.at("config").at("submodels");
    require(children.is_array()&&children.size()==2,"Training template requires two widths");
    const bool stat=model.at("architecture")=="SlimmableContainer",film=!t.at("layout").empty();
    require(stat?!film:model.at("architecture")=="ParametricSlimmableContainer","Unsupported training architecture");
    const auto& packed=model.at("weights");
    require(packed.is_array(),"Invalid packed weights");
    auto result=std::make_unique<PnamTrainingModelLayout>();
    Json sides=Json::array();
    size_t taps=0,last_end=0;std::string activation;
    for(size_t i=0;i<2;++i) {
        const auto& sub=children.at(i);
        const Json* wave=&sub;const Json* ir=nullptr;
        const Json* flat=&packed;size_t first=0,base_count=0,count=0,side_taps=0;
        if(stat) {
            wave=&sub.at("model");
            if(wave->at("architecture")=="Sequential") {
                const auto& models=wave->at("config").at("models");
                require(models.is_array()&&models.size()==2,"Invalid static sequential model");
                wave=&models.at(0);ir=&models.at(1);
                require(ir->at("architecture")=="Linear","Invalid trainable IR architecture");
                const auto& coeff=ir->at("weights");
                require(coeff.is_array()&&coeff.size()>=2&&coeff.size()<=8192,"Invalid trainable IR length");
                side_taps=coeff.size();
                require(coeff.at(0)==1.0&&integer(ir->at("config").at("receptive_field"))==side_taps&&
                        !ir->at("config").value("bias",false),"Invalid trainable IR");
            }
            require(wave->at("architecture")=="WaveNet","Invalid static WaveNet");
            flat=&wave->at("weights");require(flat->is_array(),"Invalid static weights");count=base_count=flat->size();
        } else {
            first=integer(sub.at("weight_offset"));count=integer(sub.at("weight_count"));base_count=integer(sub.at("base_weight_count"));
            require(first>=last_end&&first<=packed.size()&&count<=packed.size()-first&&base_count<=count,"Invalid packed submodel range");
            last_end=first+count;
        }
        require(base_count>1,"Missing acoustic weights");
        const auto width=channels(base_count-1);
        const auto act=acoustic(wave->at("config"));
        if(i==0){activation=act;taps=side_taps;}else require(act==activation&&side_taps==taps,"Training widths differ in activation or IR");
        auto& store=result->storage[i];
        const size_t tail=side_taps?side_taps-1:0;
        require(count-1<=store.max_size()-tail,"Training weight storage overflow");
        store.reserve((film&&i==0?base_count:count)-1+tail);
        const float scale=weight(flat->at(first+base_count-1));
        for(size_t k=0;k<base_count-1;++k)store.push_back(weight(flat->at(first+k)));
        if(ir)for(size_t k=1;k<taps;++k)store.push_back(weight(ir->at("weights").at(k)));
        const size_t base=store.size();
        Json descriptor={{"channels",width},{"scale",scale},{"base_count",base},{"trainable_count",base},{"params",Json::array()},{"anchor_count",0}};
        if(!stat&&!(film&&i==0)) {
            for(size_t k=base_count;k<count;++k)store.push_back(weight(flat->at(first+k)));
            const auto& shapes=t.at("shapes").at(film?0:i);
            auto mapping=conditioner_slots(shapes,base,store.size(),learned_count(sub,film));
            descriptor.update(mapping);
            if(film)require(width==8&&descriptor.at("anchor_count")==23*8*2,"Unsupported FiLMA2 width or anchor");
        }
        if(film&&i==0)require(width==3,"Unsupported FiLMA2 Lite width");
        descriptor["storage_count"]=store.size();
        sides.push_back(std::move(descriptor));
    }
    result->info=Json({{"static",stat},{"film",film},{"activation",activation},{"ir_taps",taps},{"sides",sides}}).dump();
    return result.release();
}
PnamTrainingModelLayout* clone(const PnamTrainingModelLayout* p){require(p,"Missing model layout");return new PnamTrainingModelLayout(*p);}
void destroy(PnamTrainingModelLayout* p){delete p;}
const char* info(PnamTrainingModelLayout* p){require(p,"Missing model layout");return p->info.c_str();}
float* storage(PnamTrainingModelLayout* p,size_t side,size_t* count){
    require(p&&side<2&&count,"Invalid model storage request");
    *count=p->storage[side].size();return p->storage[side].data();
}
} // namespace pnam::training_model_layout
