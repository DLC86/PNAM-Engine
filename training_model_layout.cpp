// SPDX-License-Identifier: GPL-3.0-only
#include "training_model_layout.h"
#include "json.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <memory>
#include <map>
#include <numeric>
#include <tuple>
#include <stdexcept>
#include <string>
#include <vector>

struct PnamTrainingModelLayout {
    std::array<std::vector<float>,2> storage;
    std::shared_ptr<const std::string> info;
    std::string exported;
    std::shared_ptr<const nlohmann::json> schema;
    std::array<size_t,2> base_count{},serialized_count{};
    std::array<float,2> scale{};
    std::vector<size_t> film_lite;
    size_t readout=0,bias=0,fan=0;
    bool stat=false,film=false;
    size_t taps=0;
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
// A compact validated HyperA2 target map. Python receives only native
// index arrays for its optional reference forward/backward path.
Json hyper_map(const Json& targets,size_t base,size_t anchor) {
    require(targets.is_array()&&!targets.empty(),"Missing HyperA2 targets");
    std::vector<bool> used(base);
    Json full_export=Json::array(),full_delta=Json::array(),groups=Json::array();
    std::map<std::tuple<size_t,size_t,size_t>,size_t> lookup;
    size_t pos=0;
    for(const auto& target:targets) {
        const auto start=integer(target.at("export_offset")),n=integer(target.at("numel"));
        require(n&&start<=base&&n<=base-start,"HyperA2 target outside base weights");
        for(size_t k=start;k<start+n;++k){require(!used[k],"Hypernetwork targets share base weights");used[k]=true;}
        const auto mode=target.at("mode");
        if(mode=="full") {
            require(pos<=anchor&&n<=anchor-pos,"HyperA2 target exceeds conditioner output");
            for(size_t k=0;k<n;++k){full_export.push_back(start+k);full_delta.push_back(pos+k);}
            pos+=n;
        } else {
            require(mode=="low_rank","Unknown HyperA2 target mode");
            const auto out=integer(target.at("out_features")),rank=integer(target.at("rank")),rest=integer(target.at("rest_features"));
            require(out&&rank&&rest&&n%out==0&&n/out==rest,"Low-rank target size differs from its factors");
            require(pos<=anchor&&out<=anchor-pos&&rank<=(anchor-pos)/out,"Invalid HyperA2 factor size");
            const auto u_count=out*rank;
            require(rank<=(anchor-pos-u_count)/rest,"Invalid HyperA2 factor size");
            const auto v_count=rank*rest;
            auto [it,inserted]=lookup.emplace(std::tuple{out,rank,rest},groups.size());
            if(inserted)groups.push_back({{"shape",Json::array({out,rank,rest})},{"u",Json::array()},{"v",Json::array()},{"export",Json::array()}});
            auto range=[](size_t first,size_t count){std::vector<size_t> a(count);std::iota(a.begin(),a.end(),first);return a;};
            auto& g=groups.at(it->second);
            g["u"].push_back(range(pos,u_count));g["v"].push_back(range(pos+u_count,v_count));g["export"].push_back(range(start,n));
            pos+=u_count+v_count;
        }
    }
    require(pos==anchor,"Hypernetwork targets do not cover its output");
    return {{"targets",targets},{"full_export",full_export},{"full_delta",full_delta},{"groups",groups}};
}
bool ends(const std::string& name,const char* suffix) {
    const std::string tail(suffix);return name.size()>=tail.size()&&name.compare(name.size()-tail.size(),tail.size(),tail)==0;
}
Json film_map(const Json& layout,size_t base,size_t lite_count,std::vector<size_t>& lite) {
    require(layout.is_array()&&!layout.empty(),"Missing FiLMA2 Full tensor layout");
    Json gamma=Json::array(),beta=Json::array();
    size_t offset=0;
    for(const auto& item:layout) {
        require(item.is_array()&&item.size()==2,"Invalid FiLMA2 tensor layout");
        const auto name=item.at(0).get<std::string>();const auto& shape=item.at(1);
        require(shape.is_array()&&!shape.empty()&&shape.size()<=3,"Invalid FiLMA2 tensor rank");
        size_t length=1;
        for(const auto& dim:shape){auto d=integer(dim);require(d&&d<=base/length,"Invalid FiLMA2 tensor shape");length*=d;}
        require(offset<=base&&length<=base-offset,"FiLMA2 layout exceeds base weights");
        const auto n0=integer(shape.at(0)),stride=length/n0;
        // Exact row-major slice ix[:3,:3] for 3D kernels, ix[:3] otherwise.
        for(size_t row=0;row<std::min(size_t(3),n0);++row) {
            const size_t selected=shape.size()==3?std::min(size_t(3),integer(shape.at(1)))*integer(shape.at(2)):stride;
            for(size_t k=0;k<selected;++k)lite.push_back(offset+row*stride+k);
        }
        const auto marker=name.find("._layers.");
        if(marker!=std::string::npos&&(ends(name,"_conv.weight")||ends(name,"_input_mixer.weight")||ends(name,"_conv.bias"))) {
            const auto first=marker+9,last=name.find('.',first);
            require(last!=std::string::npos&&last>first&&last-first<=2,"Invalid FiLMA2 layer name");
            size_t layer=0;
            for(size_t k=first;k<last;++k){require(name[k]>='0'&&name[k]<='9',"Invalid FiLMA2 layer index");layer=layer*10+size_t(name[k]-'0');}
            require(layer<23&&n0<=8,"Invalid FiLMA2 coefficient slot");
            std::vector<size_t> ix(length),slots(length);
            for(size_t k=0;k<length;++k){ix[k]=offset+k;slots[k]=(layer*8+k/stride)*2;}
            gamma.push_back(Json::array({ix,slots}));
            if(ends(name,"_conv.bias")) {
                require(shape.size()==1,"Invalid FiLMA2 bias layout");
                for(auto& slot:slots)++slot;
                beta.push_back(Json::array({ix,slots}));
            }
        }
        offset+=length;
    }
    require(offset==base&&lite.size()==lite_count&&!gamma.empty()&&!beta.empty(),"Invalid FiLMA2 Full/Lite layout");
    return {{"lite",lite},{"gamma",gamma},{"beta",beta}};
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
    result->stat=stat;result->film=film;
    Json schema=model;
    if(!stat)schema["weights"]=Json::array();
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
            require(first==last_end&&first<=packed.size()&&count<=packed.size()-first&&base_count<=count,"Invalid packed submodel range");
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
        result->scale[i]=scale;result->serialized_count[i]=count;
        if(stat) {
            auto& child=schema["config"]["submodels"][i]["model"];
            auto& acoustic=ir?child["config"]["models"][0]:child;
            acoustic["weights"]=Json::array({flat->at(first+base_count-1)});
            if(ir)child["config"]["models"][1]["weights"]=Json::array({ir->at("weights").at(0)});
        }
        for(size_t k=0;k<base_count-1;++k)store.push_back(weight(flat->at(first+k)));
        if(ir)for(size_t k=1;k<taps;++k)store.push_back(weight(ir->at("weights").at(k)));
        const size_t base=store.size();result->base_count[i]=base;
        Json descriptor={{"channels",width},{"scale",scale},{"base_count",base},{"trainable_count",base},{"params",Json::array()},{"anchor_count",0}};
        if(!stat&&!(film&&i==0)) {
            for(size_t k=base_count;k<count;++k)store.push_back(weight(flat->at(first+k)));
            const auto& shapes=t.at("shapes").at(film?0:i);
            auto mapping=conditioner_slots(shapes,base,store.size(),learned_count(sub,film));
            descriptor.update(mapping);
            if(film) {
                require(width==8&&descriptor.at("anchor_count")==23*8*2,"Unsupported FiLMA2 width or anchor");
                descriptor["maps"]=film_map(t.at("layout"),base,result->base_count[0],result->film_lite);
                const auto& params=descriptor.at("params");
                const auto& w=params.at(params.size()-2);const auto& b=params.back();
                result->readout=integer(w.at("offset"));result->bias=integer(b.at("offset"));
                result->fan=integer(w.at("shape").at(1));
            } else descriptor["maps"]=hyper_map(sub.at("config").at("hypernet").at("delta_map"),base,integer(descriptor.at("anchor_count")));
        }
        if(film&&i==0)require(width==3,"Unsupported FiLMA2 Lite width");
        descriptor["storage_count"]=store.size();
        sides.push_back(std::move(descriptor));
    }
    require(stat||last_end==packed.size(),"Unexpected trailing packed weights");
    result->taps=taps;result->schema=std::make_shared<const Json>(std::move(schema));
    result->info=std::make_shared<const std::string>(Json({{"static",stat},{"film",film},{"activation",activation},{"ir_taps",taps},{"sides",sides}}).dump());
    return result.release();
}
PnamTrainingModelLayout* clone(const PnamTrainingModelLayout* p) {
    require(p,"Missing model layout");
    auto result=std::make_unique<PnamTrainingModelLayout>();
    result->storage=p->storage;result->info=p->info;result->schema=p->schema;
    result->base_count=p->base_count;result->serialized_count=p->serialized_count;result->scale=p->scale;
    result->film_lite=p->film_lite;result->readout=p->readout;result->bias=p->bias;result->fan=p->fan;
    result->stat=p->stat;result->film=p->film;result->taps=p->taps;
    return result.release();
}
// Produce an entire NAM/PNAM document from the live buffers. Preserve
// original metadata, non-trainable static head scale and fixed first FIR tap.
const char* export_model(PnamTrainingModelLayout* p) {
    require(p&&p->schema,"Missing model layout");
    auto payload=*p->schema;
    auto append=[](Json& dest,const std::vector<float>& src,size_t first,size_t end) {
        require(first<=end&&end<=src.size(),"Invalid model serialization span");
        for(size_t i=first;i<end;++i){require(std::isfinite(src[i]),"Non-finite export weight");dest.push_back(src[i]);}
    };
    if(p->stat) {
        for(size_t side=0;side<2;++side){
            auto& child=payload["config"]["submodels"][side]["model"];
            auto& wave=p->taps?child["config"]["models"][0]:child;
            auto scale=wave["weights"][0];wave["weights"]=Json::array();
            append(wave["weights"],p->storage[side],0,p->base_count[side]-(p->taps?p->taps-1:0));
            wave["weights"].push_back(scale);
            if(p->taps)append(child["config"]["models"][1]["weights"],p->storage[side],p->base_count[side]-(p->taps-1),p->base_count[side]);
        }
    } else {
        auto& weights=payload["weights"];
        for(size_t side=0;side<2;++side) {
            const auto previous=weights.size();
            if(p->film&&side==0) {
                const auto& full=p->storage[1];
                for(auto ix:p->film_lite)append(weights,full,ix,ix+1);
                weights.push_back(p->scale[0]);
                append(weights,full,p->base_count[1],p->readout);
                // Full readout and anchor are [layer, channel, gamma/beta, fan].
                // Keep the first three channels of each layer, not a single prefix.
                for(size_t layer=0;layer<23;++layer) {
                    const auto row=layer*8*2;
                    append(weights,full,p->readout+row*p->fan,p->readout+(row+6)*p->fan);
                }
                for(size_t layer=0;layer<23;++layer)append(weights,full,p->bias+layer*16,p->bias+layer*16+6);
                const auto anchor=p->bias+23*8*2;
                for(size_t layer=0;layer<23;++layer)append(weights,full,anchor+layer*16,anchor+layer*16+6);
            } else {
                append(weights,p->storage[side],0,p->base_count[side]);
                weights.push_back(p->scale[side]);
                append(weights,p->storage[side],p->base_count[side],p->storage[side].size());
            }
            require(weights.size()-previous==p->serialized_count[side],"Export weight count differs from template");
        }
    }
    p->exported=payload.dump();return p->exported.c_str();
}
void destroy(PnamTrainingModelLayout* p){delete p;}
const char* info(PnamTrainingModelLayout* p){require(p,"Missing model layout");return p->info->c_str();}
float* storage(PnamTrainingModelLayout* p,size_t side,size_t* count){
    require(p&&side<2&&count,"Invalid model storage request");
    *count=p->storage[side].size();return p->storage[side].data();
}
} // namespace pnam::training_model_layout
