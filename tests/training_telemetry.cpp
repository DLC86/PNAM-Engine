// SPDX-License-Identifier: GPL-3.0-only
#include "engine.h"
#include <cmath>
#include <limits>

int main() {
    const double nan=std::numeric_limits<double>::quiet_NaN(),validations[]={2.,4.,nan,-1};
    const PnamTrainingHistoryRowV1 rows[]={{1,1,.4,.5,.45,.3,.4},{2,2,.1,.3,.2,nan,nan},{4,3,.3,.3,.3,.2,.2}};
    auto* t=pnam_training_telemetry_create_v1(2,.4,validations,4,rows,3);
    if(!t)return 1;
    struct Close {PnamTrainingTelemetry* t;~Close(){pnam_training_telemetry_destroy_v1(t);}} close{t};
    PnamTrainingTimingV1 timing{};
    if(pnam_training_telemetry_timing_v1(t,10,2,&timing)||timing.batches!=2||std::abs(timing.rate-5)>1e-12||std::abs(timing.eta-8)>1e-12)return 2;
    if(pnam_training_telemetry_record_v1(t,3,.6)||pnam_training_telemetry_record_v1(t,2,nan)||
       pnam_training_telemetry_timing_v1(t,0,0,&timing)||timing.batches!=5||std::abs(timing.rate-5)>1e-12)return 3;
    if(pnam_training_telemetry_validation_v1(t,0.)||pnam_training_telemetry_validation_count_v1(t)!=3)return 4;
    double v[3]{};if(pnam_training_telemetry_validations_v1(t,v,3)||v[0]!=2||v[1]!=4||v[2]!=0)return 5;
    if(pnam_training_telemetry_append_v1(t,3,.2,.1,nan,nan)||pnam_training_telemetry_history_count_v1(t)!=3)return 6;
    int changed=0;
    if(pnam_training_telemetry_late_v1(t,0,2,.1,&changed)||!changed||
       pnam_training_telemetry_late_v1(t,1,3,.15,&changed)||!changed||
       pnam_training_telemetry_late_v1(t,0,2,.9,&changed)||changed)return 7;
    PnamTrainingHistoryRowV1 out[3]{};double best=nan;
    if(pnam_training_telemetry_history_v1(t,out,3,&best)||best!=.1||out[1].source_index!=2||out[2].source_index!=0||
       out[2].epoch!=3||out[2].train_lite!=.15||!std::isnan(out[2].train_full))return 8;
    for(int method=0;method<3;++method)for(uint64_t e=1;e<=17;++e){int due=0;
        if(pnam_training_telemetry_due_v1(5,e,17,method,&due)||bool(due)!=(method!=0||e==1||e==17||e%5==0))return 9;
    }
    if(pnam_training_telemetry_append_v1(t,4,.2,.2,nan,.1)!=PNAM_ERR_INVALID||pnam_training_telemetry_history_count_v1(t)!=3)return 10;
    return 0;
}
