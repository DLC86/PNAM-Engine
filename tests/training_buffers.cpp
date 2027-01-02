// SPDX-License-Identifier: GPL-3.0-only
#include "engine.h"
#include <cmath>
#include <limits>
int main(){
    float a[]{1.f,2.f}, b[]{3.f,4.f,5.f};
    const float* w[]{a,b}; size_t n[]{2,3};
    auto* p=pnam_training_buffers_create_v1(w,n,2,2,4,0);
    if(!p)return 1;
    struct Close{PnamTrainingBuffers* p;~Close(){pnam_training_buffers_destroy_v1(p);}} close{p};
    float *m=nullptr,*v=nullptr,*m2=nullptr,*avg=nullptr;
    size_t* clock=nullptr; uint64_t start=0; int initialized=0;
    if(pnam_training_buffers_info_v1(p,&clock,&start,&initialized)||!clock||*clock||start!=3||initialized)return 2;
    if(pnam_training_buffers_slot_v1(p,0,0,&m)||pnam_training_buffers_slot_v1(p,0,1,&v)||
       pnam_training_buffers_slot_v1(p,1,0,&m2)||!m||v!=m+2||m2!=v+2||m[0]||v[0]||m2[0])return 3;
    m[0]=42.f;v[1]=7.f;
    if(!pnam_training_buffers_slot_v1(p,0,2,&avg)||pnam_training_buffers_update_v1(p,2)||*clock)return 4;
    if(pnam_training_buffers_update_v1(p,3)||*clock!=1||pnam_training_buffers_slot_v1(p,0,2,&avg)||avg[0]!=1.f)return 5;
    a[0]=5.f;
    if(pnam_training_buffers_update_v1(p,4)||*clock!=2||avg[0]!=3.f||m[0]!=42.f||v[1]!=7.f||a[0]!=5.f)return 6;
    float* again=nullptr;
    if(pnam_training_buffers_slot_v1(p,0,2,&again)||again!=avg||pnam_training_buffers_restore_v1(p,1,2)==0)return 7;
    size_t overflow[]{std::numeric_limits<size_t>::max(),1};
    if(pnam_training_buffers_create_v1(w,overflow,2,0,4,0))return 8;
    auto* step=pnam_training_buffers_create_v1(w,n,2,1,4,1);
    if(!step)return 9;
    Close close_step{step};
    if(!pnam_training_buffers_restore_v1(step,3,2)||pnam_training_buffers_initialize_step_v1(step)||
       pnam_training_buffers_info_v1(step,&clock,&start,&initialized)||!initialized||*clock||
       pnam_training_buffers_slot_v1(step,0,2,&avg)||avg[0]!=a[0])return 10;
    *clock=6;avg[0]=9.f;
    if(pnam_training_buffers_initialize_step_v1(step)||pnam_training_buffers_update_v1(step,1)||*clock!=6||avg[0]!=9.f)return 11;
    return 0;
}
