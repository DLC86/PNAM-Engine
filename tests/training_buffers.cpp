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
    size_t groups[]{0,1},counts[]{1,1},spans[]{0,1,1,2};
    int64_t* inactive=nullptr; size_t inactive_count=0,view_count=0;
    double* typical=nullptr; size_t* seen=nullptr; const size_t* views=nullptr;
    int masked=0;
    if(!pnam_training_buffers_policy_state_v1(p,&inactive,&inactive_count,&typical,&seen,&views,&view_count,&masked))return 12;
    size_t invalid[]{1,3,1,2};
    if(!pnam_training_buffers_policy_configure_v1(p,groups,2,2,1,2,counts,invalid,2,1))return 13;
    if(pnam_training_buffers_policy_configure_v1(p,groups,2,2,1,2,counts,spans,2,1)||
       pnam_training_buffers_policy_state_v1(p,&inactive,&inactive_count,&typical,&seen,&views,&view_count,&masked)||
       inactive_count!=2||inactive[0]!=-1||inactive[1]!=-1||!typical||!seen||typical[0]||seen[1]||
       !masked||view_count!=2||views[0]!=1||views[1]!=0||views[2]!=1||
       views[3]!=1||views[4]!=2||views[5]!=1)return 14;
    inactive[1]=7; typical[0]=.5;seen[0]=5;
    if(!pnam_training_buffers_policy_configure_v1(p,groups,2,3,0,0,nullptr,nullptr,0,0)||
       inactive[1]!=7||typical[0]!=.5||seen[0]!=5)return 15;
    if(pnam_training_buffers_policy_configure_v1(step,groups,2,3,0,0,nullptr,nullptr,0,0)||
       pnam_training_buffers_policy_state_v1(step,&inactive,&inactive_count,&typical,&seen,&views,&view_count,&masked)||
       inactive||inactive_count||typical||seen||views||view_count||masked)return 16;
    return 0;
}
