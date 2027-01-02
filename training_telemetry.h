// SPDX-License-Identifier: GPL-3.0-only
#pragma once
#include "training_session.h"
#include <numeric>

namespace pnam::training_telemetry {
using pnam::training_session::require;
using pnam::training_session::add;
inline bool due(uint64_t every,uint64_t epoch,uint64_t last,int method) {
    require(method>=0&&method<=2,"Invalid checkpoint selection method");
    return every<=1||method!=0||epoch==1||epoch>=last||epoch%every==0;
}
inline double missing() {return std::numeric_limits<double>::quiet_NaN();}
inline bool metric(double v) {return std::isfinite(v)&&v>=0;}
struct Telemetry {
    uint64_t previous_batches=0,batches=0;
    double previous_seconds=0.,seconds=0.,validation_total=0.;
    std::vector<double> validation;
    std::vector<PnamTrainingHistoryRowV1> history;
    Telemetry(uint64_t count,double elapsed,const double* validations,size_t nv,
              const PnamTrainingHistoryRowV1* rows,size_t nr) {
        require((!nv||validations)&&(!nr||rows),"Missing training telemetry restore buffers");
        if(count&&std::isfinite(elapsed)&&elapsed>0){previous_batches=count;previous_seconds=elapsed;}
        for(size_t i=0;i<nv;++i)if(std::isfinite(validations[i])&&validations[i]>=0)record_validation(validations[i]);
        for(size_t i=0;i<nr;++i)history.push_back(rows[i]);
    }
    void record(uint64_t count,double elapsed) {
        // Historical policy ignores nonpositive or nonfinite batch timings.
        if(!count||!std::isfinite(elapsed)||elapsed<=0)return;
        const auto next=add(batches,count);add(previous_batches,next);
        require(std::isfinite(previous_seconds+seconds+elapsed),"Training timing overflow");
        batches=next;seconds+=elapsed;
    }
    void record_validation(double elapsed) {
        require(std::isfinite(elapsed)&&elapsed>=0&&std::isfinite(validation_total+elapsed),"Invalid validation duration");
        validation.push_back(elapsed);validation_total+=elapsed;
    }
    PnamTrainingTimingV1 timing(uint64_t left,uint64_t passes) const {
        const auto count=previous_batches+batches;const double total=previous_seconds+seconds;
        const double per=count?total/double(count):missing();
        return {count,total,count&&per>0?1./per:missing(),count?double(left)*per+
            double(passes)*(validation.empty()?0.:validation_total/double(validation.size())):missing()};
    }
    void append(uint64_t epoch,double full,double lite,double tf,double tl) {
        require(epoch&&metric(full)&&metric(lite)&&((std::isnan(tf)&&std::isnan(tl))||(metric(tf)&&metric(tl))),"Invalid epoch ESR");
        // Replace a replayed epoch and discard any later (uncommitted) rows.
        // Preserve the order and original JSON source index of older rows.
        history.reserve(history.size()+1);
        history.erase(std::remove_if(history.begin(),history.end(),[&](const auto& r){return r.epoch>=epoch;}),history.end());
        history.push_back({epoch,0,full,lite,(full+lite)/2.,tf,tl});
    }
    bool late(int side,uint64_t epoch,double value) {
        require((side==0||side==1)&&metric(value),"Invalid selected Train ESR");
        for(auto& row:history)if(row.epoch==epoch) {
            double& v=side==0?row.train_full:row.train_lite;
            if(std::isnan(v)){v=value;return true;}
        }
        return false;
    }
    double best() const {
        double best=std::numeric_limits<double>::infinity();
        for(const auto& row:history)if(std::isfinite(row.train_full))best=std::min(best,row.train_full);
        return std::isfinite(best)?best:missing();
    }
};
} // namespace pnam::training_telemetry
