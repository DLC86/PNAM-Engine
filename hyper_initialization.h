// SPDX-License-Identifier: GPL-3.0-only
#pragma once
#include "static_initialization.h"
#include "torch_cpu_normal.h"
#include <algorithm>
#include <limits>
#include <stdexcept>
#include <vector>

namespace pnam::initialization {

// Same names and order as the canonical WaveNet named_parameters()/NAM exporter.
// Shape is emitted for selector resolution and the native checkpoint adapter.
struct A2Tensor { std::string name; int out, in, kernel; };
inline std::vector<A2Tensor> a2_tensors(int c) {
    std::vector<A2Tensor> t;
    const std::string prefix="_layer_arrays.0.";
    auto conv=[&](const std::string& n,int out,int in,int kernel,bool bias) {
        t.push_back({prefix+n+".weight",out,in,kernel});
        if(bias) t.push_back({prefix+n+".bias",out,0,in*kernel});
    };
    conv("_rechannel",c,1,1,false);
    for(size_t i=0;i<kernels.size();++i) {
        const auto layer="_layers."+std::to_string(i)+".";
        conv(layer+"_conv",c,c,kernels[i],true);
        conv(layer+"_input_mixer",c,1,1,false);
        conv(layer+"_layer1x1",c,c,1,true);
    }
    conv("_head_rechannel",1,c,16,true);
    return t;
}
inline std::string hyper_layout(int c) {
    std::string s="[";
    size_t off=0;
    for(const auto& t:a2_tensors(c)) {
        if(off) s+=",";
        s+="{\"name\":\""+t.name+"\",\"shape\":["+std::to_string(t.out);
        if(t.in) s+=","+std::to_string(t.in)+","+std::to_string(t.kernel);
        s+="],\"export_offset\":"+std::to_string(off)+"}";
        off+=size_t(t.out)*(t.in?t.in*t.kernel:1);
    }
    return s+"]";
}

inline size_t checked_add(size_t a,size_t b) {
    if(b>std::numeric_limits<size_t>::max()-a) throw std::invalid_argument("HyperA2 size overflow");
    return a+b;
}
inline size_t checked_mul(size_t a,size_t b) {
    if(a && b>std::numeric_limits<size_t>::max()/a) throw std::invalid_argument("HyperA2 size overflow");
    return a*b;
}
inline float uniform(std::mt19937& rng,int fan) {
    const float bound=float(1.0/std::sqrt(double(fan)));
    return std::fma(float(rng()&0xffffffu)*0x1p-24f,2.f*bound,-bound);
}

// Independently seeded Box-Muller, mapped explicitly instead of using
// implementation-defined normal_distribution. Only one factor of each rank
// component is seeded so U@V is exactly zero at initialization.
inline double normal(std::mt19937& rng) {
    const double u=(double(rng())+0.5)*0x1p-32;
    const double v=(double(rng())+0.5)*0x1p-32;
    return std::sqrt(-2.0*std::log(u))*std::cos(6.2831853071795864769*v);
}

// targets are triples (out_features,rest_features,rank), rank zero = full.
// Result order: base, hidden weight/bias/coefficients, zero final weight/bias,
// immutable anchor. Head scale is handled separately by the file adapter.
inline uint64_t hyper_a2(uint64_t seed,uint64_t skip,int c,int input,
    const int* hidden,size_t layers,const float* coeff,size_t coeff_count,
    const int* targets,size_t target_count,float* result,size_t result_count,bool torch_anchors=false) {
    if((c!=3 && c!=8)||input<=0||!result||!targets||!target_count||
        (layers&&!hidden)||(coeff_count&&!coeff)||coeff_count>5||target_count>118)
        throw std::invalid_argument("Invalid HyperA2 initialization arguments");
    size_t out=0;
    for(size_t i=0;i<target_count;++i) {
        const int a=targets[3*i],b=targets[3*i+1],r=targets[3*i+2];
        if(a<=0||b<=0||r<0||(r&&(a<=1||b<=1||r>std::min(a,b))))
            throw std::invalid_argument("Invalid HyperA2 target dimensions");
        out=checked_add(out,r?checked_mul(size_t(r),checked_add(size_t(a),size_t(b))):checked_mul(size_t(a),size_t(b)));
    }
    size_t draws=count(c), total=draws;
    int fan=input;
    for(size_t i=0;i<layers;++i) {
        if(hidden[i]<=0) throw std::invalid_argument("Invalid hidden width");
        auto n=checked_mul(size_t(hidden[i]),checked_add(size_t(fan),1));
        draws=checked_add(draws,n);
        total=checked_add(total,checked_add(n,coeff_count));
        fan=hidden[i];
    }
    total=checked_add(total,checked_mul(out,checked_add(size_t(fan),2)));
    if(total!=result_count || skip>std::numeric_limits<uint64_t>::max()-draws)
        throw std::invalid_argument("Invalid HyperA2 initialization buffer length");
    for(size_t i=0;i<coeff_count;++i)
        if(!std::isfinite(coeff[i])) throw std::invalid_argument("Nonfinite conditioner coefficient");
    std::mt19937 rng(static_cast<uint32_t>(seed));
    rng.discard(skip);
    size_t at=0;
    for(const auto& t:a2_tensors(c)) {
        const int fan_in=t.in?t.in*t.kernel:t.kernel;
        const size_t n=size_t(t.out)*(t.in?fan_in:1);
        for(size_t j=0;j<n;++j) result[at++]=uniform(rng,fan_in);
    }
    fan=input;
    for(size_t i=0;i<layers;++i) {
        size_t n=size_t(hidden[i])*(size_t(fan)+1);
        for(size_t j=0;j<n;++j) result[at++]=uniform(rng,fan);
        for(size_t j=0;j<coeff_count;++j) result[at++]=coeff[j];
        fan=hidden[i];
    }
    std::fill(result+at,result+total,0.f);
    auto* anchor=result+total-out;
    std::mt19937 local(0);
    TorchCpuNormal torch_local;
    size_t offset=0;
    for(size_t i=0;i<target_count;++i) {
        const int a=targets[3*i],b=targets[3*i+1],r=targets[3*i+2];
        if(r) {
            for(int j=0;j<r;++j) {
                if(torch_anchors) {
                    if(j%2==0) torch_local.fill(anchor+offset+j,size_t(a),size_t(r));
                    else torch_local.fill(anchor+offset+size_t(a)*r+size_t(j)*b,size_t(b),1);
                } else {
                    if(j%2==0) for(int k=0;k<a;++k) anchor[offset+size_t(k)*r+j]=float(.01*normal(local));
                    else for(int k=0;k<b;++k) anchor[offset+size_t(a)*r+size_t(j)*b+k]=float(.01*normal(local));
                }
            }
            offset+=size_t(r)*(size_t(a)+b);
        } else offset+=size_t(a)*b;
    }
    return skip+draws;
}

// FiLMA2 shares Full's base with Lite and uses one zero-initialized readout.
// Match the old constructor's RNG consumption: Full core, throwaway Lite core,
// readout (constructed then zeroed), followed by the neural hidden layer.
inline void film_a2(uint64_t seed,int input,bool neural,const float* coeff,
    size_t coeff_count,float* result,size_t result_count) {
    if(input<=0 || !result || coeff_count>5 || (coeff_count && (!neural || !coeff)))
        throw std::invalid_argument("Invalid FiLMA2 initialization arguments");
    const size_t width=2*kernels.size()*8;
    const int fan=neural?16:input;
    const size_t hidden=neural?checked_add(checked_mul(16,size_t(input)+1),coeff_count):0;
    const size_t readout=checked_mul(width,size_t(fan)+1);
    const size_t total=checked_add(checked_add(count(8),hidden),checked_add(readout,width));
    if(total!=result_count) throw std::invalid_argument("Invalid FiLMA2 initialization buffer length");
    for(size_t i=0;i<coeff_count;++i)
        if(!std::isfinite(coeff[i])) throw std::invalid_argument("Nonfinite conditioner coefficient");
    std::mt19937 rng(static_cast<uint32_t>(seed));
    size_t at=0;
    for(const auto& t:a2_tensors(8)) {
        const int fan_in=t.in?t.in*t.kernel:t.kernel;
        const size_t n=size_t(t.out)*(t.in?fan_in:1);
        for(size_t j=0;j<n;++j) result[at++]=uniform(rng,fan_in);
    }
    rng.discard(count(3));
    rng.discard(readout);
    if(neural) {
        for(size_t j=0;j<16*(size_t(input)+1);++j) result[at++]=uniform(rng,input);
        for(size_t j=0;j<coeff_count;++j) result[at++]=coeff[j];
    }
    std::fill(result+at,result+total,0.f);
}
} // namespace pnam::initialization
