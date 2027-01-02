// SPDX-License-Identifier: GPL-3.0-only
#pragma once
#include "engine.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <tuple>
#include <vector>

namespace pnam::training_session {
inline void require(bool ok,const char* why) {if(!ok)throw std::invalid_argument(why);}
inline uint64_t add(uint64_t a,uint64_t b) {
    require(b<=UINT64_MAX-a,"Training clock overflow");return a+b;
}
// Live and durable clocks are different while CPU validation overlaps training.
// A pending epoch's immutable snapshot is never replaced by subsequent updates.
struct Session {
    PnamTrainingSessionClocksV1 live{},pending{};
    bool modern,active=false,waiting=false;
    uint64_t expected=0,done=0;
    Session(uint64_t epoch,uint64_t step,uint64_t schedule,bool modern_):
        live{epoch,step,schedule,epoch},modern(modern_) {
        require(schedule>=step,"Schedule clock precedes Adam clock");
    }
    void begin(uint64_t epoch,uint64_t batches) {
        require(!active&&epoch==live.epoch,"Unexpected training epoch");
        // Preflight even the largest possible number of accepted updates.
        add(live.epoch,1);add(live.step,batches);add(live.schedule_step,batches);
        expected=batches;done=0;active=true;
    }
    void progress(uint64_t completed,uint64_t count,uint64_t rejected) {
        require(active&&count&&rejected<=count&&count<=expected-done&&completed==done+count,
                "Invalid training batch progress");
        const auto accepted=count-rejected;
        const auto step=add(live.step,accepted),schedule=add(live.schedule_step,modern?count:accepted);
        live.step=step;live.schedule_step=schedule;done=completed;
    }
    void finish() {
        require(active&&done==expected&&!waiting,"Training epoch not ready for validation");
        ++live.epoch;pending=live;active=false;waiting=true;
    }
    void commit(uint64_t epoch,uint64_t step,uint64_t schedule) {
        require(waiting&&epoch==pending.epoch&&step==pending.step&&schedule==pending.schedule_step,
                "Checkpoint does not match pending training epoch");
        live.committed_epoch=epoch;waiting=false;
    }
};
// Codes: 0 validation, 1 tolerance (Pareto frontier), 2 combined.
inline std::vector<size_t> selection(const PnamTrainingCandidateV1* items,size_t n,int method,double alpha,bool append) {
    require(method>=0&&method<=2&&std::isfinite(alpha)&&alpha>=0&&alpha<=1,"Invalid checkpoint selection method or alpha");
    require(items&&n,"No checkpoint candidates");
    for(size_t i=0;i<n;++i) {
        require(std::isfinite(items[i].validation)&&items[i].validation>=0&&items[i].epoch>0,
                "Invalid checkpoint validation ESR or epoch");
        require(method==0||(std::isfinite(items[i].train)&&items[i].train>=0),"Missing checkpoint train ESR");
    }
    auto score=[&](size_t i){const auto& a=items[i];return method==0?a.validation:method==1?a.train:alpha*a.validation+(1.-alpha)*a.train;};
    auto better=[&](size_t a,size_t b){return std::tuple{score(a),items[a].validation,items[a].epoch}<
                                               std::tuple{score(b),items[b].validation,items[b].epoch};};
    if(method==1&&append) {
        const auto& c=items[n-1];
        auto dominates=[](const auto& a,const auto& b){return a.validation<=b.validation&&a.train<=b.train;};
        std::vector<size_t> kept;
        for(size_t i=0;i+1<n;++i)if(dominates(items[i],c)) {
            for(size_t j=0;j+1<n;++j)kept.push_back(j);
            return kept;
        }
        double best=c.validation;
        for(size_t i=0;i+1<n;++i)if(!dominates(c,items[i])){kept.push_back(i);best=std::min(best,items[i].validation);}
        kept.push_back(n-1);
        kept.erase(std::remove_if(kept.begin(),kept.end(),[&](size_t i){return items[i].validation>best*1.05+1e-12;}),kept.end());
        return kept;
    }
    double best=items[0].validation;
    for(size_t i=1;i<n;++i)best=std::min(best,items[i].validation);
    size_t winner=n;
    for(size_t i=0;i<n;++i)if((method!=1||items[i].validation<=best*1.05+1e-12)&&(winner==n||better(i,winner)))winner=i;
    return {winner};
}
} // namespace pnam::training_session
