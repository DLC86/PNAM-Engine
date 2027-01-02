// SPDX-License-Identifier: GPL-3.0-only
#include "training_files.h"
#include "training_control.h"
#include "training_progress.h"
#include <condition_variable>
#include <cerrno>
#include <mutex>
#include <thread>
#include <chrono>
#include <memory>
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
        errno=0;
        std::ofstream out(temp,std::ios::binary|std::ios::trunc);
        if(!out) {
            if(errno)throw fs::filesystem_error("Cannot open temporary training JSON",temp,std::error_code(errno,std::generic_category()));
            throw std::runtime_error("Cannot open temporary training JSON");
        }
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

// The worker protocol uses the same pinned JSON implementation and atomic writer
// as checkpoint/model files, rather than a second parser or a Python dependency.
struct PnamTrainingControl {
    std::filesystem::path job;
    bool static_members;
    nlohmann::json request;
    std::string export_path;
};
namespace pnam::training_control {
namespace fs=std::filesystem;
using Json=nlohmann::json;
using pnam::training_files::require;
Json object(const char* data) {
    auto j=Json::parse(data);
    require(j.is_object(),"Invalid training control document");return j;
}
Json optional(const fs::path& file) {
    std::ifstream in(file,std::ios::binary);
    if(!in) {
        if(!fs::exists(file))return Json::object();
        throw std::runtime_error("Cannot open training control document");
    }
    auto j=Json::parse(in);
    require(j.is_object(),"Invalid training control document");return j;
}
bool truthy(const Json& value) {
    if(value.is_null())return false;
    if(value.is_boolean())return value.get<bool>();
    if(value.is_string())return !value.get_ref<const std::string&>().empty();
    if(value.is_number())return value.get<double>()!=0.;
    return !value.empty();
}
int action_code(const Json& action) {
    if(action=="pause")return 1;
    if(action=="stop")return 2;
    if(action=="switch_device")return 3;
    return 0;
}
PnamTrainingControl* create(const char* job,bool static_members) {
    return new PnamTrainingControl{pnam::training_files::path(job),static_members,Json(),{}};
}
void destroy(PnamTrainingControl* c){delete c;}
PnamTrainingControlDecisionV1 decide(PnamTrainingControl* c,uint64_t member,int stage,
    bool pending,uint64_t epoch,uint64_t limit,const char* command_json,const char* holds_json) {
    require(c&&stage>=0&&stage<=3,"Invalid training control safe point");
    const auto command=command_json?object(command_json):optional(c->job/"command.json");
    const auto action=command.value("action",Json());
    int code=action_code(action);
    if(c->static_members&&stage!=3&&!truthy(action)) {
        const auto holds=holds_json?object(holds_json):optional(c->job/"member-control.json");
        const auto hold=holds.value(std::to_string(member),Json());
        if(hold=="paused")code=1;
        else if(hold=="stopped")code=2;
    }
    const bool stop=code==1||code==2;
    PnamTrainingControlDecisionV1 result{code,0,0,0};
    if(stage==0)result.interrupt=int(stop);
    else if(stage==1) {
        result.drain=int(pending&&(stop||code==3));
        result.interrupt=int(stop);
        result.switch_device=int(pending&&code==3);
    } else if(stage==2) {
        result.drain=int(pending&&(stop||code==3||epoch>=limit));
        result.interrupt=int(stop);
        result.switch_device=int(code==3&&epoch<limit);
    } else result.switch_device=int(code==3);
    return result;
}
uint64_t epoch_target(PnamTrainingControl* c,uint64_t fallback) {
    require(c,"Missing training control");
    const auto target=optional(c->job/"epoch-target.json");
    if(!target.contains("epochs"))return fallback;
    const auto& n=target.at("epochs");
    require(n.is_number_integer(),"Invalid training epoch target");
    if(!n.is_number_unsigned())require(n.get<int64_t>()>=0,"Invalid training epoch target");
    return n.get<uint64_t>();
}
const char* export_request(PnamTrainingControl* c) {
    require(c,"Missing training control");
    auto request=optional(c->job/"export-request.json");
    if(request.empty()||request.at("id")==optional(c->job/"export-result.json").value("id",Json())) {
        c->request=Json();c->export_path.clear();return nullptr;
    }
    auto path=request.at("path").get<std::string>();
    require(!path.empty()&&path.find('\0')==std::string::npos,"Invalid intermediate export path");
    c->request=std::move(request);c->export_path=std::move(path);return c->export_path.c_str();
}
void export_result(PnamTrainingControl* c,bool ok,const char* error) {
    require(c&&!c->request.empty(),"No captured intermediate export request");
    Json result={{"id",c->request.at("id")},{"ok",ok}};
    if(ok)result["path"]=c->export_path;
    else {require(error,"Missing export error");result["error"]=error;}
    pnam::training_files::save(c->job/"export-result.json",result);
    c->request=Json();c->export_path.clear();
}
} // namespace pnam::training_control

struct PnamTrainingProgress {
    using Clock=std::chrono::steady_clock;
    std::filesystem::path path;
    nlohmann::json data;
    Clock::time_point start=Clock::now();
    double origin=0,base=0;
    std::mutex mutex;
    std::condition_variable cv;
    std::thread heartbeat;
    bool started=false,stopping=false,permission_warned=false;
    std::string pending_warning,readback,warning_buffer;

    void persist(bool tolerate_permission) {
        try {
            pnam::training_files::save(path,data);
            permission_warned=false;
        } catch(const std::filesystem::filesystem_error& e) {
            const auto code=e.code();
            bool temporary=code==std::errc::permission_denied || code==std::errc::device_or_resource_busy;
#ifdef _WIN32
            temporary=temporary||(code.category()==std::system_category()&&(code.value()==32||code.value()==33));
#endif
            if(!tolerate_permission||!temporary)throw;
            if(!permission_warned) {
                pending_warning="Progress file temporarily locked; retrying without stopping training.";
                permission_warned=true;
            }
        }
    }
    void tick() {
        const double seconds=std::chrono::duration<double>(Clock::now()-start).count();
        data["elapsed"]=base+seconds;
        data["elapsed_sample_time"]=origin+seconds;
        persist(true);
    }
    void join() {
        {std::lock_guard lock(mutex);stopping=true;}
        cv.notify_all();
        if(heartbeat.joinable())heartbeat.join();
    }
    ~PnamTrainingProgress(){join();}
};

namespace pnam::training_progress {
using pnam::training_files::require;
using Json=nlohmann::json;
PnamTrainingProgress* create(const char* path,const char* initial,double origin) {
    require(initial&&std::isfinite(origin),"Invalid progress initialization");
    auto p=std::make_unique<PnamTrainingProgress>();
    p->path=pnam::training_files::path(path);
    p->data=pnam::training_control::object(initial);
    if(!p->data.contains("completed_epoch"))p->data["completed_epoch"]=0;
    const auto elapsed=p->data.value("elapsed",Json());
    if(!elapsed.is_null())p->base=elapsed.get<double>();
    require(std::isfinite(p->base),"Invalid progress elapsed time");
    p->origin=origin;p->start=PnamTrainingProgress::Clock::now();
    return p.release();
}
void destroy(PnamTrainingProgress* p){delete p;}
void start(PnamTrainingProgress* p) {
    require(p,"Missing progress reporter");
    std::lock_guard lock(p->mutex);
    require(!p->started&&!p->stopping,"Progress reporter already used");
    p->tick();
    p->heartbeat=std::thread([p]{
        std::unique_lock lock(p->mutex);
        while(!p->cv.wait_for(lock,std::chrono::seconds(1),[p]{return p->stopping;})) {
            try {p->tick();}
            catch(const std::exception& e){p->pending_warning=std::string("Progress heartbeat: ")+e.what();}
        }
    });
    p->started=true;
}
void update(PnamTrainingProgress* p,const char* changes) {
    require(p&&changes,"Missing progress update");
    const auto delta=pnam::training_control::object(changes);
    std::lock_guard lock(p->mutex);
    require(p->started&&!p->stopping,"Inactive progress reporter");
    // Match dict.update (replace nested objects; retain explicit null values).
    p->data.update(delta);
    p->tick();
}
const char* get(PnamTrainingProgress* p,const char* key) {
    require(p,"Missing progress reporter");
    std::lock_guard lock(p->mutex);
    if(key&&!p->data.contains(key))return nullptr;
    p->readback=(key?p->data.at(key):p->data).dump();
    return p->readback.c_str();
}
const char* warning(PnamTrainingProgress* p) {
    require(p,"Missing progress reporter");
    std::lock_guard lock(p->mutex);
    p->warning_buffer=std::move(p->pending_warning);
    p->pending_warning.clear();
    return p->warning_buffer.empty()?nullptr:p->warning_buffer.c_str();
}
void stop(PnamTrainingProgress* p,bool flush) {
    require(p,"Missing progress reporter");
    p->join();
    if(flush&&p->started)p->persist(false);
}
} // namespace pnam::training_progress
