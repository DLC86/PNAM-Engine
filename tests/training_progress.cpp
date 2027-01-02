// SPDX-License-Identifier: GPL-3.0-only
#include "engine.h"
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <thread>
namespace fs=std::filesystem;
using namespace std::chrono_literals;
std::string read(const fs::path& p){std::ifstream s(p,std::ios::binary);return {std::istreambuf_iterator<char>(s),{}};}
int main(){
    const fs::path job="pnam-training-progress-test",file=job/"progress.json";
    struct Cleanup {fs::path p;~Cleanup(){std::error_code e;fs::remove_all(p,e);}} cleanup{job};
    fs::remove_all(job);
    auto* p=pnam_training_progress_create_v1(file.string().c_str(),R"({"elapsed":5,"nested":{"a":1,"b":2}})",100);
    if(!p)return 1;
    struct Close {PnamTrainingProgress* p;~Close(){pnam_training_progress_destroy_v1(p);}} close{p};
    const char* value=nullptr;
    if(pnam_training_progress_get_v1(p,"completed_epoch",&value)||!value||std::string(value)!="0"||fs::exists(file))return 2;
    if(pnam_training_progress_start_v1(p)||pnam_training_progress_update_v1(p,R"({"nested":{"b":3},"nullable":null,"status":"running"})"))return 3;
    if(pnam_training_progress_get_v1(p,"nested",&value)||!value||std::string(value)!=R"({"b":3})")return 4;
    if(pnam_training_progress_get_v1(p,"nullable",&value)||!value||std::string(value)!="null")return 5;
    if(pnam_training_progress_get_v1(p,"absent",&value)||value)return 6;
    if(!pnam_training_progress_update_v1(p,"[]"))return 7;
    const auto old=read(file);
    for(int i=0;i<30&&read(file)==old;++i)std::this_thread::sleep_for(100ms);
    if(read(file)==old)return 8;
    if(pnam_training_progress_get_v1(p,"elapsed",&value)||!value||std::stod(value)<5.9)return 9;
    if(pnam_training_progress_update_v1(p,R"({"status":"paused","completed_epoch":2})")||pnam_training_progress_stop_v1(p,1))return 10;
    const auto terminal=read(file);
    if(terminal.find(R"("status":"paused")")==std::string::npos||terminal.find(R"("completed_epoch":2)")==std::string::npos)return 11;
    std::this_thread::sleep_for(1100ms);
    if(read(file)!=terminal||!pnam_training_progress_update_v1(p,"{}"))return 12;
    return 0;
}
