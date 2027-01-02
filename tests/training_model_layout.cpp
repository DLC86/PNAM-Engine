// SPDX-License-Identifier: GPL-3.0-only
#include "engine.h"
#include <cstring>
#include <string>
std::string array(size_t n,float last=0.f) {
    std::string s="[";
    for(size_t i=0;i<n;++i){if(i)s+=",";s+=(i+1==n?std::to_string(last):"0.25");}
    return s+"]";
}
std::string wave(size_t n) {
    return "{\"architecture\":\"WaveNet\",\"config\":{\"activation\":\"Fasttanh\"},\"weights\":"+array(n+1,.01f)+"}";
}
std::string static_template() {
    return "{\"model\":{\"architecture\":\"SlimmableContainer\",\"weights\":[],\"config\":{\"submodels\":[{\"model\":"+wave(1870)+"},{\"model\":"+wave(12145)+"}]}},\"shapes\":[],\"layout\":[]}";
}
std::string hyper_template() {
    // one readout layer [2,3], bias [2], fixed anchor [2] per width
    std::string packed=array(1870+1+10+12145+1+10,.5f);
    return "{\"model\":{\"architecture\":\"ParametricSlimmableContainer\",\"weights\":"+packed+
      ",\"config\":{\"submodels\":[{\"weight_offset\":0,\"weight_count\":1881,\"base_weight_count\":1871,\"config\":{\"hypernet\":{\"delta_map\":[{\"mode\":\"full\",\"export_offset\":0,\"numel\":2}]}}},{\"weight_offset\":1881,\"weight_count\":12156,\"base_weight_count\":12146,\"config\":{\"hypernet\":{\"delta_map\":[{\"mode\":\"full\",\"export_offset\":0,\"numel\":2}]}}}]}},\"shapes\":[[[2,3],[2]],[[2,3],[2]]],\"layout\":[]}";
}
int main(){
    struct Close {PnamTrainingModelLayout* p;~Close(){pnam_training_model_layout_destroy_v1(p);}};
    auto a=static_template();Close x{pnam_training_model_layout_create_v1(a.c_str())};if(!x.p)return 1;
    const char* info=nullptr;float *lite=nullptr,*full=nullptr;size_t n=0;
    if(pnam_training_model_layout_info_v1(x.p,&info)||!info||!std::strstr(info,"\"activation\":\"Fasttanh\""))return 2;
    if(pnam_training_model_layout_storage_v1(x.p,0,&lite,&n)||n!=1870||lite[1869]!=.25f)return 3;
    if(pnam_training_model_layout_storage_v1(x.p,1,&full,&n)||n!=12145||full==lite||full[0]!=.25f)return 4;
    lite[0]=42.f;float* again=nullptr;
    if(pnam_training_model_layout_storage_v1(x.p,0,&again,&n)||again!=lite||again[0]!=42.f||full[0]!=.25f)return 5;
    Close duplicate{pnam_training_model_layout_clone_v1(x.p)};if(!duplicate.p)return 10;
    if(pnam_training_model_layout_storage_v1(duplicate.p,0,&again,&n)||again==lite||again[0]!=42.f)return 11;
    again[0]=7.f;if(lite[0]!=42.f)return 12;
    const char* exported=nullptr;
    if(pnam_training_model_layout_export_v1(x.p,&exported)||!exported||
       !std::strstr(exported,"42.0"))return 13;
    auto b=hyper_template();Close y{pnam_training_model_layout_create_v1(b.c_str())};if(!y.p)return 6;
    if(pnam_training_model_layout_storage_v1(y.p,1,&full,&n)||n!=12155||full[n-1]!=.5f)return 7;
    if(pnam_training_model_layout_info_v1(y.p,&info)||!std::strstr(info,"\"trainable_count\":12153"))return 8;
    if(pnam_training_model_layout_export_v1(y.p,&exported)||!exported||!std::strstr(exported,"ParametricSlimmableContainer"))return 14;
    auto pos=b.find("\"weight_offset\":1881");b.replace(pos,std::strlen("\"weight_offset\":1881"),"\"weight_offset\":1");
    if(auto* bad=pnam_training_model_layout_create_v1(b.c_str())){pnam_training_model_layout_destroy_v1(bad);return 9;}
    return 0;
}
