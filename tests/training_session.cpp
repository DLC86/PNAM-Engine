// SPDX-License-Identifier: GPL-3.0-only
#include "engine.h"
#include <limits>

int main() {
    for(int modern=0;modern<=1;++modern) {
        auto* s=pnam_training_session_create_v1(4,17,19,modern);
        if(!s)return 1;
        struct Close {PnamTrainingSession* s;~Close(){pnam_training_session_destroy_v1(s);}} close{s};
        PnamTrainingSessionClocksV1 c{};
        if(pnam_training_session_begin_v1(s,4,5)||
           pnam_training_session_progress_v1(s,3,3,1,&c)||c.step!=19||c.schedule_step!=(modern?22:21)||c.committed_epoch!=4)return 2;
        if(pnam_training_session_finish_v1(s,&c)!=PNAM_ERR_INVALID||
           pnam_training_session_progress_v1(s,5,2,3,&c)!=PNAM_ERR_INVALID)return 3;
        if(pnam_training_session_progress_v1(s,5,2,0,&c)||pnam_training_session_finish_v1(s,&c)||
           c.epoch!=5||c.step!=21||c.schedule_step!=(modern?24:23)||c.committed_epoch!=4)return 4;
        const auto pending=c;
        // Next epoch may train, but its clock cannot replace the pending snapshot.
        if(pnam_training_session_begin_v1(s,5,1)||pnam_training_session_progress_v1(s,1,1,0,&c)||
           pnam_training_session_finish_v1(s,&c)!=PNAM_ERR_INVALID||
           pnam_training_session_commit_v1(s,5,c.step,c.schedule_step)!=PNAM_ERR_INVALID)return 5;
        if(pnam_training_session_commit_v1(s,pending.epoch,pending.step,pending.schedule_step)||
           pnam_training_session_finish_v1(s,&c)||c.epoch!=6||c.committed_epoch!=5||
           pnam_training_session_commit_v1(s,c.epoch,c.step,c.schedule_step))return 6;
    }
    auto* overflow=pnam_training_session_create_v1(0,UINT64_MAX,UINT64_MAX,1);
    if(!overflow)return 7;
    const int rc=pnam_training_session_begin_v1(overflow,0,1);pnam_training_session_destroy_v1(overflow);
    if(rc!=PNAM_ERR_INVALID)return 8;
    const PnamTrainingCandidateV1 c[]={{1,1.,.9},{2,1.03,.1},{3,.99,.8},{4,.99,.8}};
    size_t kept[4]{},n=0;
    if(pnam_training_selection_v1(c,3,0,.5,1,kept,&n)||n!=1||kept[0]!=2)return 9;
    if(pnam_training_selection_v1(c,3,2,.5,1,kept,&n)||n!=1||kept[0]!=1)return 10;
    if(pnam_training_selection_v1(c,3,1,.5,1,kept,&n)||n!=2||kept[0]!=1||kept[1]!=2)return 11;
    if(pnam_training_selection_v1(c,4,1,.5,0,kept,&n)||n!=1||kept[0]!=1)return 12;
    const PnamTrainingCandidateV1 missing{1,.1,std::numeric_limits<double>::quiet_NaN()};
    if(pnam_training_selection_v1(&missing,1,0,.5,0,kept,&n)||
       pnam_training_selection_v1(&missing,1,2,.5,0,kept,&n)!=PNAM_ERR_INVALID)return 13;
    return 0;
}
