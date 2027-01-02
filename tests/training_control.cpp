// SPDX-License-Identifier: GPL-3.0-only
#include "engine.h"
#include <filesystem>
#include <fstream>
#include <string>
#include <iterator>

namespace fs=std::filesystem;
void write(const fs::path& p,const char* text){std::ofstream f(p,std::ios::binary);f<<text;}
std::string read(const fs::path& p){std::ifstream s(p,std::ios::binary);return {std::istreambuf_iterator<char>(s),{}};}
int main(){
    const fs::path job="pnam-training-control-test";
    struct Cleanup {fs::path p;~Cleanup(){std::error_code e;fs::remove_all(p,e);}} cleanup{job};
    fs::remove_all(job);fs::create_directories(job);
    auto* c=pnam_training_control_create_v1(job.string().c_str(),1);
    auto* s=pnam_training_session_create_v1(0,0,0,1);
    if(!c||!s)return 1;
    struct Close {PnamTrainingControl* c;PnamTrainingSession* s;~Close(){pnam_training_control_destroy_v1(c);pnam_training_session_destroy_v1(s);}} close{c,s};
    PnamTrainingControlDecisionV1 d{};
    write(job/"member-control.json",R"({"1":"paused"})");
    if(pnam_training_control_decide_v1(c,nullptr,1,0,0,nullptr,nullptr,&d)||!d.interrupt||d.action!=1)return 2;
    write(job/"command.json",R"({"action":"stop"})");
    if(pnam_training_control_decide_v1(c,nullptr,1,0,0,nullptr,nullptr,&d)||!d.interrupt||d.action!=2)return 3;
    write(job/"command.json",R"({"action":"switch_device"})");
    if(pnam_training_control_decide_v1(c,s,1,1,0,nullptr,nullptr,&d)||d.switch_device||d.drain)return 4;
    PnamTrainingSessionClocksV1 clocks{};
    if(pnam_training_session_begin_v1(s,0,1)||pnam_training_session_progress_v1(s,1,1,0,&clocks)||pnam_training_session_finish_v1(s,&clocks))return 5;
    if(pnam_training_control_decide_v1(c,s,1,1,0,nullptr,nullptr,&d)||!d.switch_device||!d.drain)return 6;
    if(pnam_training_control_decide_v1(c,s,1,2,1,nullptr,nullptr,&d)||d.switch_device||!d.drain)return 7;
    if(pnam_training_control_decide_v1(c,s,1,2,2,"{}",R"({"1":"stopped"})",&d)||!d.interrupt||d.action!=2||!d.drain)return 8;
    if(pnam_training_session_commit_v1(s,1,1,1)||pnam_training_control_decide_v1(c,s,1,2,2,nullptr,nullptr,&d)||!d.switch_device||d.drain)return 9;
    if(pnam_training_control_decide_v1(c,nullptr,1,3,0,nullptr,nullptr,&d)||!d.switch_device)return 10;
    uint64_t target=0;if(pnam_training_control_epoch_target_v1(c,17,&target)||target!=17)return 11;
    write(job/"epoch-target.json",R"({"epochs":23})");if(pnam_training_control_epoch_target_v1(c,17,&target)||target!=23)return 12;
    const char* path=nullptr;
    if(pnam_training_control_export_request_v1(c,&path)||path)return 13;
    write(job/"export-request.json",R"({"id":"a","path":"a.pnam"})");
    if(pnam_training_control_export_request_v1(c,&path)||!path||std::string(path)!="a.pnam")return 14;
    write(job/"export-request.json",R"({"id":"b","path":"b.pnam"})");
    if(pnam_training_control_export_result_v1(c,1,nullptr)||read(job/"export-result.json").find("\"id\":\"a\"")==std::string::npos)return 15;
    if(pnam_training_control_export_request_v1(c,&path)||!path||std::string(path)!="b.pnam"||pnam_training_control_export_result_v1(c,0,"failed"))return 16;
    if(pnam_training_control_export_request_v1(c,&path)||path||read(job/"export-result.json").find("\"error\":\"failed\"")==std::string::npos)return 17;
    return 0;
}
