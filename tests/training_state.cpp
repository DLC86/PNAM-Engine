// SPDX-License-Identifier: GPL-3.0-only
#include "engine.h"
#include <cmath>
#include <limits>
#include <array>
int main() {
    std::array<double,10> rates{};
    if(pnam_training_rates_v1(2,.001,.5,2,3,0,1,0,0,rates.data(),rates.size()))return 1;
    for(size_t i=0;i<rates.size();++i)
        if(rates[i]!=.001*std::pow(.5,double(i/2)))return 2;
    if(pnam_training_rates_v1(4,.01,.02,1,0,0,1,10,3,rates.data(),rates.size()) ||
       rates[0]!=.01/5 || rates[4]!=.01 || rates[9]!=.01*.02)return 3;
    if(pnam_training_rates_v1(3,.01,.02,1,9,452,10,0,0,rates.data(),rates.size()) ||
       rates[0]!=.01*.02 || rates[9]!=rates[0])return 4;
    if(pnam_training_rates_v1(2,.001,.5,0,0,0,1,0,0,rates.data(),rates.size())!=PNAM_ERR_INVALID ||
       pnam_training_rates_v1(4,.01,.02,1,0,0,UINT64_MAX,2,0,rates.data(),rates.size())!=PNAM_ERR_INVALID)return 5;
    float w[]={1,2},m[]={0,-.2f},v[]={0,.3f},avg[]={0,1};
    if(pnam_training_validate_adam_v1(w,m,v,2) || pnam_training_average_v1(avg,w,2,.1) ||
       avg[0]!=.1f || avg[1]!=1.1f)return 6;
    v[0]=-1.f;
    if(pnam_training_validate_adam_v1(w,m,v,2)!=PNAM_ERR_INVALID)return 7;
    w[0]=std::numeric_limits<float>::quiet_NaN();
    if(pnam_training_validate_weights_v1(w,2)!=PNAM_ERR_INVALID ||
       pnam_training_average_v1(avg,w,2,.1)!=PNAM_ERR_INVALID)return 8;
    return 0;
}
