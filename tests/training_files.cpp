// SPDX-License-Identifier: GPL-3.0-only
#include "engine.h"
#include <filesystem>
#include <fstream>
#include <string>
#include <cstring>
#include <iterator>

namespace fs=std::filesystem;
std::string read(const fs::path& p){std::ifstream s(p,std::ios::binary);return {std::istreambuf_iterator<char>(s),{}};}
int main(){
    const fs::path dir="pnam-training-file-test";
    struct Cleanup {fs::path p;~Cleanup(){std::error_code e;fs::remove_all(p,e);}} cleanup{dir};
    fs::remove_all(dir);
    const auto candidates=(dir/"native-selection").string(),best=(dir/"best.pnam").string();
    const char* a=R"({"architecture":"ParametricSlimmableContainer","config":{"submodels":[{}, {"weight_offset":1}]},"weights":[1,10],"metadata":{"training":{"validation_esr_lite":0.5,"train_esr_lite":null,"epoch_lite":1}}})";
    const char* b=R"({"architecture":"ParametricSlimmableContainer","config":{"submodels":[{}, {"weight_offset":1}]},"weights":[2,20],"metadata":{"training":{"validation_esr_lite":0.2,"train_esr_lite":null,"epoch_lite":2}}})";
    if(pnam_training_file_candidate_v1(candidates.c_str(),1,a,std::strlen(a))||pnam_training_file_candidate_v1(candidates.c_str(),2,b,std::strlen(b)))return 1;
    if(pnam_training_file_late_v1(candidates.c_str(),1,1,.125)||pnam_training_file_late_v1(candidates.c_str(),1,1,.9))return 2;
    if(pnam_training_file_publish_v1(candidates.c_str(),best.c_str(),2,1))return 3;
    const auto saved=read(best);
    if(saved.find("\"weights\":[1,20]")==std::string::npos||saved.find("\"train_esr_lite\":0.125")==std::string::npos)return 4;
    if(pnam_training_file_publish_v1(candidates.c_str(),best.c_str(),2,3)==PNAM_OK||read(best)!=saved)return 5;
    if(pnam_training_file_write_v1(best.c_str(),nullptr,0)==PNAM_OK||read(best)!=saved)return 6;
    const auto unrelated=fs::path(candidates)/"epoch-not-a-candidate.json";
    {std::ofstream f(unrelated);f<<"keep";}
    const uint64_t retained[]={2};
    if(pnam_training_file_prune_v1(candidates.c_str(),retained,1)||fs::exists(fs::path(candidates)/"epoch-000001.json")||!fs::exists(fs::path(candidates)/"epoch-000002.json")||!fs::exists(unrelated))return 7;
    return 0;
}
