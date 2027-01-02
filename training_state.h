// SPDX-License-Identifier: GPL-3.0-only
#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace pnam::training_state {
// Frozen schedule IDs: constant, exponential by epoch/update, duration exp/cosine.
inline double round_even(double n) {
    const double low=std::floor(n), frac=n-low;
    return low+(frac>.5 || (frac==.5 && std::fmod(low,2.)!=0.) ? 1. : 0.);
}
inline double duration_factor(int kind,double final,double fraction) {
    fraction=std::clamp(fraction,0.,1.);
    return kind==3 ? std::pow(final,fraction) :
        final+(1.-final)*.5*(1.+std::cos(3.14159265358979323846*fraction));
}
inline void rates(int kind,double base,double factor,uint64_t stride,uint64_t epoch,
                  uint64_t first,uint64_t epochs,uint64_t steps,double warmup,
                  double* out,size_t count) {
    if(kind<0 || kind>4 || !std::isfinite(base) || base<0. || !out ||
       (count && first>std::numeric_limits<uint64_t>::max()-(count-1)))
        throw std::invalid_argument("Invalid learning rate schedule");
    if(kind==1 || kind==2) {
        if(!stride || !std::isfinite(factor) || factor<=0.)
            throw std::invalid_argument("Invalid exponential schedule");
    }
    uint64_t total=0,ramp=0;
    if(kind>=3) {
        if(!epochs || !std::isfinite(factor) || factor<=0. || factor>1. ||
           !std::isfinite(warmup) || warmup<0. || warmup>50.)
            throw std::invalid_argument("Invalid duration schedule");
        if(steps && epochs>std::numeric_limits<uint64_t>::max()/steps)
            throw std::invalid_argument("Learning rate duration overflow");
        total=epochs*steps;
        if(total>1 && warmup)
            ramp=std::min(total/2,uint64_t(std::clamp(round_even(double(total)*warmup/100.),20.,2000.)));
    }
    for(size_t i=0;i<count;++i) {
        double coeff=1.;
        if(kind==1 || kind==2) {
            const uint64_t index=kind==1?epoch:first+i;
            // Keep the historical Python true-division/floor semantics.
            coeff=std::pow(factor,std::floor(double(index)/double(stride)));
        } else if(kind>=3) {
            if(!steps)
                coeff=duration_factor(kind,factor,double(epoch)/double(std::max(uint64_t(1),epochs-1)));
            else if(total>1) {
                const auto index=std::min(total-1,first+i);
                coeff=index==total-1?factor:index<ramp?double(index+1)/double(ramp):
                    duration_factor(kind,factor,double(index-ramp)/double(std::max(uint64_t(1),total-1-ramp)));
            }
        }
        out[i]=base*coeff;
        if(!std::isfinite(out[i])) throw std::invalid_argument("Non-finite learning rate");
    }
}
inline void validate_weights(const float* w,size_t n) {
    if(!w || !n) throw std::invalid_argument("Missing checkpoint weights");
    for(size_t i=0;i<n;++i)
        if(!std::isfinite(w[i])) throw std::invalid_argument("Non-finite checkpoint weights");
}
inline void validate_adam(const float* w,const float* m,const float* v,size_t n) {
    if(!m || !v) throw std::invalid_argument("Missing Adam state");
    validate_weights(w,n);
    for(size_t i=0;i<n;++i)
        if(!std::isfinite(m[i]) || !std::isfinite(v[i]) || v[i]<0.f)
            throw std::invalid_argument("Invalid Adam moments");
}
inline void average(float* avg,const float* w,size_t n,double rate) {
    if(!avg || !std::isfinite(rate) || rate<0. || rate>1.)
        throw std::invalid_argument("Invalid weight average");
    validate_weights(w,n);
    validate_weights(avg,n);
    const float r=float(rate);
    // Three float32 operations; compile with the engine's no-contraction policy.
    for(size_t i=0;i<n;++i) {
        const float delta=w[i]-avg[i];
        const float update=r*delta;
        avg[i]+=update;
    }
    validate_weights(avg,n);
}
} // namespace pnam::training_state
