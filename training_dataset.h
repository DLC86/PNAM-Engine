// SPDX-License-Identifier: GPL-3.0-only
#pragma once
#include "json.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace pnam::training_dataset {
using Json=nlohmann::json;
inline void require(bool ok,const char* why){if(!ok)throw std::invalid_argument(why);}
inline Json get(const Json& j,const char* k,Json fallback=Json()){return j.value(k,std::move(fallback));}
inline bool present(const Json& j,const char* k){return j.contains(k)&&!j.at(k).is_null();}
inline bool truth(const Json& j){
    if(j.is_null())return false;
    if(j.is_boolean())return j.get<bool>();
    if(j.is_number())return j.get<double>()!=0.;
    if(j.is_string())return !j.get_ref<const std::string&>().empty();
    return !j.empty();
}
inline double number(const Json& j){
    require(j.is_number()||j.is_boolean(),"Invalid numeric capture parameter");
    const double v=j.is_boolean()?double(j.get<bool>()):j.get<double>();
    require(std::isfinite(v),"Nonfinite capture parameter");return v;
}
inline int64_t integral(double v){
    require(std::isfinite(v)&&v>=-0x1p63&&v<0x1p63&&std::trunc(v)==v,"Invalid integral capture offset");
    return static_cast<int64_t>(v);
}
inline int64_t integer(const Json& j){
    require(j.is_number_integer(),"Capture sample marker must be an integer");
    if(j.is_number_unsigned())require(j.get<uint64_t>()<=uint64_t(INT64_MAX),"Capture offset overflow");
    return j.get<int64_t>();
}
inline double round_even(double d){
    const auto lo=std::floor(d),frac=d-lo;
    if(frac<.5)return lo;
    if(frac>.5)return lo+1.;
    return std::fmod(lo,2.)==0.?lo:lo+1.;
}
inline size_t marker(const Json& row,const std::string& key,int rate,size_t size,size_t fallback){
    const auto samples=key+"_samples",seconds=key+"_seconds";
    int64_t value=0;
    if(present(row,samples.c_str()))value=integer(row.at(samples));
    else if(present(row,seconds.c_str()))value=integral(round_even(rate*number(row.at(seconds))));
    else return fallback;
    // Python slice semantics: negative offsets count from the end and all
    // endpoints are clamped before the integer delay is applied.
    const auto n=static_cast<int64_t>(size);
    if(value<0)return value<-n?0:size_t(n+value);
    return std::min(size,size_t(value));
}
inline std::vector<float> controls(const Json& row,const Json& specs){
    require(specs.is_array(),"Invalid capture control layout");
    std::vector<float> result;
    for(const auto& spec:specs){
        const auto name=spec.at("name").get<std::string>();
        const auto& raw=row.at("params").at(name);
        if(get(spec,"type")=="switch"){
            const auto options=get(spec,"options",Json::array());
            auto names=get(spec,"enum_names",Json::array());
            const size_t n=truth(options)?options.size():names.size();
            require(n>0,"Invalid switch control layout");
            size_t selected=0;
            if(raw.is_string()){
                if(!truth(names)){
                    require(options.is_array(),"Invalid switch options");
                    std::vector<Json> sorted(options.begin(),options.end());
                    std::stable_sort(sorted.begin(),sorted.end(),[](const Json& a,const Json& b){
                        return number(a.at("value"))<number(b.at("value"));});
                    names=Json::array();
                    for(const auto& option:sorted)names.push_back(option.at("name"));
                }
                const auto it=std::find(names.begin(),names.end(),raw);
                require(it!=names.end(),"Invalid switch position");
                selected=size_t(it-names.begin());
            }else{
                const auto v=number(raw);
                require(v>=0&&v<double(n)&&std::trunc(v)==v,"Invalid switch index");
                selected=size_t(v);
            }
            require(selected<n,"Invalid switch index");
            for(size_t i=0;i<n;++i)result.push_back(i==selected?1.f:0.f);
        }else{
            const double lo=number(spec.at("min")),hi=number(spec.at("max"));
            require(hi!=lo,"Invalid knob range");
            const double unit=(number(raw)-lo)/(hi-lo);
            const auto v=static_cast<float>(get(spec,"normalization")=="min_max_unit"?unit:2.*unit-1.);
            require(std::isfinite(v),"Invalid normalized control");result.push_back(v);
        }
    }
    return result;
}
struct Capture {
    std::vector<float> x,y,params;
    Capture(const float* input,const float* target,size_t n,int rate,size_t context,
            const Json& row,const Json& specs){
        require(input&&target&&rate>0&&n<=size_t(INT64_MAX),"Invalid capture samples");
        const auto first=marker(row,"start",rate,n,0),last=marker(row,"stop",rate,n,n);
        require(last>=first,"Capture is too short or contains nonfinite samples");
        auto d=get(row,"delay",0);
        const auto raw_delay=truth(d)?number(d):0.;
        require(std::trunc(raw_delay)==raw_delay,"Fast CPU requires captures with fractional alignment already applied");
        const auto delay=integral(raw_delay);
        const uint64_t magnitude=delay<0?uint64_t(-(delay+1))+1:uint64_t(delay);
        require(magnitude<=last-first,"Capture is too short or contains nonfinite samples");
        const size_t count=last-first-size_t(magnitude);
        require(count>context,"Capture is too short or contains nonfinite samples");
        const float* src_x=input+first+(delay<0?size_t(magnitude):0);
        const float* src_y=target+first+(delay>0?size_t(magnitude):0);
        const bool unclipped=truth(get(row,"require_unclipped_raw_output",false));
        const float xgain=static_cast<float>(std::pow(10.,number(get(row,"input_gain",0))/20.));
        const float ygain=static_cast<float>(number(get(row,"y_scale",1.)));
        require(std::isfinite(xgain)&&std::isfinite(ygain),"Invalid capture gain");
        params=controls(row,specs);x.resize(count);y.resize(count);
        for(size_t i=0;i<count;++i){
            require(std::isfinite(src_x[i])&&std::isfinite(src_y[i]),"Capture is too short or contains nonfinite samples");
            require(!unclipped||std::abs(src_y[i])<1.f,"Output clipped before calibration compensation");
            x[i]=src_x[i]*xgain;y[i]=src_y[i]*ygain;
            require(std::isfinite(x[i])&&std::isfinite(y[i]),"Nonfinite compensated capture samples");
        }
    }
};
// Match NumPy's contiguous float64 pairwise reduction, with a binary32
// square for static RMS/validation and binary64 square for loss energies.
// Eight independent accumulators at <=128 values, recursive aligned halves.
template<class Read> inline double pairwise(size_t start,size_t n,const Read& read){
    if(n<8){
        double r=-0.;for(size_t i=0;i<n;++i)r+=read(start+i);return r;
    }
    if(n<=128){
        std::array<double,8> r{};
        for(size_t j=0;j<8;++j)r[j]=read(start+j);
        size_t i=8;for(;i<=n-8;i+=8)for(size_t j=0;j<8;++j)r[j]+=read(start+i+j);
        double sum=((r[0]+r[1])+(r[2]+r[3]))+((r[4]+r[5])+(r[6]+r[7]));
        for(;i<n;++i)sum+=read(start+i);
        return sum;
    }
    const size_t half=(n/2)&~size_t(7);
    return pairwise(start,half,read)+pairwise(start+half,n-half,read);
}
inline double power(const float* data,size_t n,bool square32){
    require(data&&n,"Empty audio power input");
    if(square32){
        // NumPy's default buffered float32 -> float64 reduction casts up
        // to 8192 values at once, then accumulates the pairwise block sums.
        double sum=0.;
        for(size_t offset=0;offset<n;){
            const auto count=std::min(size_t(8192),n-offset);
            sum+=pairwise(offset,count,[&](size_t i){return double(data[i]*data[i]);});
            offset+=count;
        }
        return sum;
    }
    return pairwise(0,n,[&](size_t i){const double x=data[i];return x*x;});
}
inline double normalization(const float* target,size_t count,const double* saved){
    const double rms=std::sqrt(power(target,count,true)/double(count));
    require(std::isfinite(rms)&&rms>0.,"The static training capture is silent or nonfinite");
    const double scale=std::pow(10.,-18./20.)/rms;
    if(saved){
        require(std::isfinite(*saved)&&*saved>0.&&std::abs(scale-*saved)<=2e-6*std::abs(*saved),
                "Saved static output normalization differs from capture");
        return *saved;
    }
    return scale;
}
inline void scale(float* target,size_t n,double factor){
    const auto f=static_cast<float>(factor);
    require(target&&std::isfinite(f),"Invalid capture normalization");
    for(size_t i=0;i<n;++i){
        target[i]*=f;
        require(std::isfinite(target[i]),"Nonfinite normalized capture");
    }
}
inline void window_counts(size_t length,size_t context,size_t frames,size_t& train,size_t& validation){
    require(frames>0,"Invalid training window length");
    const size_t target=length>context?length-context:0;
    train=target/frames;validation=train+(target%frames!=0);
}
}
