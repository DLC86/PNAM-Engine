// SPDX-License-Identifier: GPL-3.0-only
#include "training_files.h"
#include "atomic_file.h"
#include "json.hpp" // pinned NeuralAudio/nlohmann dependency
#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <set>

namespace pnam::training_files {
namespace fs=std::filesystem;
using Json=nlohmann::json;
void require(bool ok,const char* reason){if(!ok)throw std::invalid_argument(reason);}
fs::path path(const char* p) {require(p&&*p,"Missing training file path");return fs::u8path(p);}
std::string candidate_name(uint64_t epoch) {
    require(epoch>0,"Invalid candidate epoch");
    std::string number=std::to_string(epoch);
    if(number.size()<6)number.insert(0,6-number.size(),'0');
    return "epoch-"+number+".json";
}
void write_bytes(const fs::path& dst,const char* data,size_t bytes) {
    require(data&&bytes&&bytes<=size_t(std::numeric_limits<std::streamsize>::max()),"Invalid training JSON bytes");
    pnam::atomic_file::replace(dst,".pnam-json-",[&](const fs::path& temp){
        std::ofstream out(temp,std::ios::binary|std::ios::trunc);
        if(!out)throw std::runtime_error("Cannot open temporary training JSON");
        out.write(data,static_cast<std::streamsize>(bytes));out.close();
        if(!out)throw std::runtime_error("Cannot write training JSON");
    });
}
void write(const char* dst,const char* data,size_t bytes) {write_bytes(path(dst),data,bytes);}
void save_candidate(const char* directory,uint64_t epoch,const char* data,size_t bytes) {
    write_bytes(path(directory)/candidate_name(epoch),data,bytes);
}
Json read(const fs::path& file) {
    std::ifstream in(file,std::ios::binary);
    if(!in)throw std::runtime_error("Cannot open selected training candidate");
    auto j=Json::parse(in);
    require(j.is_object(),"Invalid selected training candidate");return j;
}
void save(const fs::path& file,const Json& j) {const auto data=j.dump();write_bytes(file,data.data(),data.size());}
void publish(const char* directory,const char* dst,uint64_t full,uint64_t lite) {
    const auto dir=path(directory);
    auto payload=read(dir/candidate_name(full));
    if(lite!=full) {
        const auto other=read(dir/candidate_name(lite));
        const auto architecture=payload.at("architecture").get<std::string>();
        require(other.at("architecture")==architecture,"Selected candidate architecture mismatch");
        auto& subs=payload.at("config").at("submodels");
        const auto& other_subs=other.at("config").at("submodels");
        require(subs.is_array()&&subs.size()==2&&other_subs.is_array()&&other_subs.size()==2,"Invalid selected candidate submodels");
        if(architecture=="SlimmableContainer") {
            subs.at(0)=other_subs.at(0);
        } else {
            const auto& offset=subs.at(1).at("weight_offset");
            require(offset.is_number_unsigned()||offset.is_number_integer(),"Invalid selected candidate weight offset");
            if(offset.is_number_integer()&&!offset.is_number_unsigned())require(offset.get<int64_t>()>=0,"Invalid selected candidate weight offset");
            const auto boundary=offset.get<uint64_t>();
            auto& w=payload.at("weights"); const auto& ow=other.at("weights");
            require(w.is_array()&&ow.is_array()&&boundary<=w.size()&&w.size()==ow.size()&&
                other_subs.at(1).at("weight_offset")==offset,"Selected candidate weight layout mismatch");
            for(size_t i=0;i<boundary;++i)w.at(i)=ow.at(i);
        }
        auto& training=payload.at("metadata").at("training");
        const auto& old=other.at("metadata").at("training");
        for(const auto* key:{"validation_esr_lite","train_esr_lite","epoch_lite"})training[key]=old.at(key);
    }
    save(path(dst),payload);
}
void prune(const char* directory,const uint64_t* retained,size_t count) {
    require(!count||retained,"Missing retained candidate epochs");
    const auto dir=path(directory);std::set<std::string> keep;
    for(size_t i=0;i<count;++i)keep.insert(candidate_name(retained[i]));
    if(!fs::exists(dir))return;
    for(const auto& item:fs::directory_iterator(dir)) {
        const auto utf8=item.path().filename().u8string();
        const std::string name(utf8.begin(),utf8.end());
        // Only delete canonical epoch files, never unrelated user files or directories.
        if(name.size()<17||name.compare(0,6,"epoch-")||name.compare(name.size()-5,5,".json"))continue;
        const auto number=name.substr(6,name.size()-11);
        if(!std::all_of(number.begin(),number.end(),[](char c){return c>='0'&&c<='9';}))continue;
        uint64_t epoch=0;
        bool valid=true;for(char c:number){if(epoch>(UINT64_MAX-uint64_t(c-'0'))/10){valid=false;break;}epoch=epoch*10+uint64_t(c-'0');}
        if(valid&&epoch&&candidate_name(epoch)==name&&!keep.count(name)&&item.is_regular_file())fs::remove(item.path());
    }
}
void late_train(const char* directory,uint64_t epoch,int side,double value) {
    require((side==0||side==1)&&std::isfinite(value)&&value>=0,"Invalid late Train ESR");
    const auto file=path(directory)/candidate_name(epoch);
    if(!fs::exists(file))return;
    auto payload=read(file);
    auto& training=payload.at("metadata").at("training");
    const auto* key=side==0?"train_esr_full":"train_esr_lite";
    if(!training.contains(key)||training.at(key).is_null()) {training[key]=value;save(file,payload);}
}
} // namespace pnam::training_files
