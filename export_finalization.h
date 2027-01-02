// SPDX-License-Identifier: GPL-3.0-only
#pragma once
#include "json.hpp"
#include <cmath>
#include <ctime>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace pnam::export_finalization {
using Json=nlohmann::json;
inline void require(bool ok,const char* why){if(!ok)throw std::invalid_argument(why);}
inline Json& object(Json& parent,const char* key){
    if(!parent.contains(key))parent[key]=Json::object();
    auto& value=parent.at(key);
    require(value.is_object(),"Expected export metadata object");
    return value;
}
inline Json get(const Json& j,const char* key,Json fallback=Json()){
    require(j.is_object(),"Expected export metadata object");
    return j.value(key,std::move(fallback));
}
inline void merge(Json& dest,const Json& src){
    require(dest.is_object()&&src.is_object(),"Expected export metadata mapping");
    dest.update(src);
}
inline bool truthy(const Json& j){
    if(j.is_null())return false;
    if(j.is_boolean())return j.get<bool>();
    if(j.is_number())return j.get<double>()!=0.;
    if(j.is_string())return !j.get_ref<const std::string&>().empty();
    return !j.empty();
}
inline Json date_now(){
    const auto now=std::time(nullptr);
    std::tm t{};
#ifdef _WIN32
    require(localtime_s(&t,&now)==0,"Cannot read export date");
#else
    require(localtime_r(&now,&t)!=nullptr,"Cannot read export date");
#endif
    return {{"year",t.tm_year+1900},{"month",t.tm_mon+1},{"day",t.tm_mday},
            {"hour",t.tm_hour},{"minute",t.tm_min},{"second",t.tm_sec}};
}
inline void erase_metrics(Json& md){md.erase("loudness");md.erase("gain");}
inline void measured(Json& md,const Json& values){
    require(values.is_object(),"Missing measured branch metadata");
    erase_metrics(md);
    for(const auto& item:values.items()){
        require((item.key()=="loudness"||item.key()=="gain")&&item.value().is_number()&&
                std::isfinite(item.value().get<double>()),"Invalid measured export metadata");
        md[item.key()]=item.value();
    }
}
inline void copy_metrics(Json& dest,const Json& src){
    for(auto key:{"loudness","gain"})if(src.contains(key))dest[key]=src.at(key);
}
inline void clear_calibration(Json& model){
    if(model.contains("metadata")){
        auto& md=model.at("metadata");
        if(md.contains("output_level_dbu")&&md.at("output_level_dbu").is_null())md.erase("output_level_dbu");
    }
    if(model.contains("config")&&model.at("config").contains("submodels"))
        for(auto& branch:model["config"]["submodels"])
            if(branch.contains("model")&&branch.at("model").is_object())clear_calibration(branch["model"]);
}
inline Json& training_slot(Json& metadata){
    return object(metadata,metadata.contains("training")&&!metadata.at("training").is_object()?"paranam_training":"training");
}
inline size_t index(const Json& j){
    require(j.is_number_integer()&&(j.is_number_unsigned()||j.get<int64_t>()>=0),"Invalid export weight interval");
    const auto v=j.get<uint64_t>();
    require(v<=std::numeric_limits<size_t>::max(),"Export weight interval overflow");
    return static_cast<size_t>(v);
}
// Same two-stage single-width selection as the reference exporter. Packed
// parametric slices use the serialized branch offsets, not inferred widths.
inline Json select(Json payload,const std::string& flavor,bool finalize){
    if(flavor=="packed")return payload;
    const auto arch=payload.at("architecture").get<std::string>();
    if(arch=="SlimmableContainer"){
        const auto& children=payload.at("config").at("submodels");
        require(children.is_array()&&!children.empty(),"Missing static export branch");
        Json model=children.at(flavor=="lite"?0:children.size()-1).at("model");
        const auto child=get(model,"metadata",Json::object());
        auto md=child;merge(md,get(payload,"metadata",Json::object()));copy_metrics(md,child);
        model["metadata"]=std::move(md);payload=std::move(model);
    }else if(arch=="HyperA2"||arch=="ParametricSlimmableContainer"){
        const auto& children=payload.at("config").at("submodels");
        const Json* child=nullptr;
        for(const auto& c:children)if(c.at("name")==flavor){require(!child,"Duplicate export width");child=&c;}
        require(child,"Missing parametric export branch");
        const auto start=index(child->at("weight_offset")),count=index(child->at("weight_count"));
        const auto& weights=payload.at("weights");
        require(weights.is_array()&&start<=weights.size()&&count<=weights.size()-start,"Invalid export weight slice");
        Json selected=Json::array();
        for(size_t i=start;i<start+count;++i)selected.push_back(weights.at(i));
        // Copy both before replacing the config containing child.
        auto child_config=child->at("config"),child_arch=child->at("architecture");
        auto child_md=get(*child,"metadata",Json::object());
        payload["weights"]=std::move(selected);payload["architecture"]=std::move(child_arch);
        payload["config"]=std::move(child_config);copy_metrics(object(payload,"metadata"),child_md);
    }
    auto& training=training_slot(object(payload,"metadata"));
    training["a2_flavor"]=flavor;
    if(finalize){
        const std::string other=flavor=="lite"?"full":"lite";
        for(auto stem:{"validation_esr_","train_esr_","epoch_"})training.erase(std::string(stem)+other);
        training.erase("validation_esr_mean");
        if(training.contains("validation_reference"))training["validation_reference"]=flavor;
    }
    return payload;
}
inline void annotate(Json& payload,const Json& training,const Json& advanced,bool stat,bool intermediate){
    if(get(training,"validation_esr_full").is_null())return;
    const auto full=training.at("validation_esr_full"),lite=training.at("validation_esr_lite");
    require(full.is_number()&&lite.is_number(),"Invalid export ESR");
    const auto epoch=get(training,"epoch_full",training.at("epoch"));
    Json summary={{"validation_esr_full",full},{"validation_esr_lite",lite},
        {"epoch",epoch},{"epoch_full",epoch},{"epoch_lite",get(training,"epoch_lite",epoch)},
        {"optimizer",get(training,"optimizer","Adam")},
        {"train_esr_full",stat?Json():get(training,"train_esr_full")},
        {"train_esr_lite",stat?Json():get(training,"train_esr_lite")},
        {"backend",get(training,"backend","Fast CPU (Mike Oliphant)")},
        {"waveform_loss",get(training,"waveform_loss","mse")},
        {"mrstft_weight",get(training,"mrstft_weight",0)}};
    if(stat){
        summary["validation_esr"]=full;summary["validation_reference"]="full";
        summary["validation_esr_mean"]=(full.get<double>()+lite.get<double>())/2;
    }else{
        Json effective=advanced;
        effective["waveform_loss"]=summary["waveform_loss"];
        effective["mrstft_weight"]=summary["mrstft_weight"];
        effective["fit_mrstft"]=truthy(summary["mrstft_weight"]);
        for(auto key:{"checkpoint_method","checkpoint_alpha","deterministic_training"})
            if(training.contains(key))effective[key]=training.at(key);
        summary["advanced_training"]=std::move(effective);
    }
    auto& root=training_slot(object(payload,"metadata"));
    if(!stat)for(auto key:{"validation_esr","validation_reference","validation_esr_mean"})root.erase(key);
    merge(root,summary);
    if(stat){
        auto& children=payload.at("config").at("submodels");
        for(size_t i=0;i<children.size();++i){
            const std::string size=i==0?"lite":"full";
            auto child_summary=summary;
            child_summary["epoch"]=summary.at("epoch_"+size);
            child_summary["validation_esr"]=size=="lite"?lite:full;
            child_summary["validation_reference"]=size;
            merge(training_slot(object(children[i]["model"],"metadata")),child_summary);
        }
    }
    if(intermediate)root["intermediate"]=true;
}
inline Json finalize(Json payload,const Json& request,const Json& date){
    require(payload.is_object()&&request.is_object(),"Invalid export finalization request");
    const auto advanced=get(request,"advanced_training",Json::object());
    require(advanced.is_object(),"Invalid advanced training settings");
    const auto flavor=get(advanced,"a2_flavor","packed").get<std::string>();
    require(flavor=="packed"||flavor=="lite"||flavor=="full","Invalid A2 export flavor");
    const bool stat=payload.at("architecture")=="SlimmableContainer";
    require(stat||payload.at("architecture")=="HyperA2"||payload.at("architecture")=="ParametricSlimmableContainer",
            "Expected packed native A2 export");
    auto& children=payload.at("config").at("submodels");
    require(children.is_array()&&children.size()==2,"Expected two native export branches");
    const auto& values=request.at("measured");
    require(values.is_array()&&values.size()==2,"Invalid measured branch layout");
    const std::vector<size_t> sides=flavor=="packed"?std::vector<size_t>{0,1}:
                                   std::vector<size_t>{flavor=="lite"?size_t(0):size_t(1)};
    auto& md=object(payload,"metadata");
    auto training=get(md,"training",Json::object());
    require(training.is_object(),"Invalid native training metadata");
    if(stat){
        Json user=md;
        for(auto key:{"date","loudness","gain","training","paranam_training"})user.erase(key);
        auto capture=get(request,"capture");
        if(!capture.is_null()){
            merge(user,get(capture,"metadata",Json::object()));
            user["name"]=capture.at("name");
        }
        merge(md,user);
        size_t highest=sides.front();
        for(auto i:sides){
            auto& branch=object(children.at(i).at("model"),"metadata");
            merge(branch,user);branch["date"]=date;measured(branch,values.at(i));
            if(children.at(i).at("max_value").get<double>()>children.at(highest).at("max_value").get<double>())highest=i;
        }
        md["date"]=date;erase_metrics(md);copy_metrics(md,children.at(highest).at("model").at("metadata"));
        clear_calibration(payload);
    }else{
        const auto scores=get(request,"train_scores",Json::object());
        require(scores.is_object(),"Invalid selected Train ESR");
        for(const auto& pair:scores.items()){
            require(pair.key()=="full"||pair.key()=="lite","Invalid selected Train ESR width");
            training["train_esr_"+pair.key()]=pair.value();
        }
        if(!scores.empty())md["training"]=training;
        for(auto i:sides)measured(object(children.at(i),"metadata"),values.at(i));
        md["date"]=date;measured(md,values.at(sides.back()));
        payload=select(std::move(payload),flavor,false);
        training=get(payload.at("metadata"),"training",Json::object());
    }
    annotate(payload,training,advanced,stat,get(request,"intermediate",false).get<bool>());
    return select(std::move(payload),flavor,true);
}
}
