// SPDX-License-Identifier: GPL-3.0-only
#pragma once
#include "json.hpp"
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

namespace pnam::export_weight_compaction {
using Json=nlohmann::json;
static_assert(sizeof(float)==4&&std::numeric_limits<float>::is_iec559);
static_assert(sizeof(double)==8&&std::numeric_limits<double>::is_iec559);

// Exact comparisons between binary32 values/rounding boundaries and a
// decimal integer times a power of ten. Eight 32-bit limbs are sufficient
// for every binary32 exponent (including subnormals) and nine digits.
// No platform-specific int128, locale-dependent formatting or libm rounding
// decisions. Floating-point log/pow only estimate the initial candidates.
struct UInt {
    std::array<uint32_t,8> limbs{};
    UInt()=default;
    explicit UInt(uint32_t value){limbs[0]=value;}
    void multiply(uint32_t value){
        uint64_t carry=0;
        for(auto& limb:limbs){
            const auto v=uint64_t(limb)*value+carry;
            limb=uint32_t(v);carry=v>>32;
        }
        if(carry)throw std::overflow_error("Float32 decimal comparison overflow");
    }
    void shift(unsigned n){
        if(!n)return;
        if(n>=256)throw std::overflow_error("Float32 decimal shift overflow");
        const unsigned whole=n/32,bits=n%32;
        std::array<uint32_t,8> out{};
        for(unsigned i=0;i<8;++i){
            if(!limbs[i])continue;
            if(i+whole>=8)throw std::overflow_error("Float32 decimal shift overflow");
            const auto v=uint64_t(limbs[i])<<bits;
            out[i+whole]|=uint32_t(v);
            if(v>>32){
                if(i+whole+1>=8)throw std::overflow_error("Float32 decimal shift overflow");
                out[i+whole+1]|=uint32_t(v>>32);
            }
        }
        limbs=out;
    }
    int compare(const UInt& other)const{
        for(size_t i=limbs.size();i>0;--i)
            if(limbs[i-1]!=other.limbs[i-1])return limbs[i-1]<other.limbs[i-1]?-1:1;
        return 0;
    }
};
inline const std::array<UInt,56>& powers5(){
    static const auto powers=[]{
        std::array<UInt,56> p{};p[0]=UInt(1);
        for(size_t i=1;i<p.size();++i){p[i]=p[i-1];p[i].multiply(5);}
        return p;
    }();
    return powers;
}
// Compare decimal q*10^d against binary mantissa*2^e.
inline int compare(uint32_t q,int d,uint32_t mantissa,int e){
    UInt lhs(q),rhs(mantissa);
    if(d>=0){lhs=powers5().at(size_t(d));lhs.multiply(q);}
    else {rhs=powers5().at(size_t(-d));rhs.multiply(mantissa);}
    if(d>e)lhs.shift(unsigned(d-e));
    else if(e>d)rhs.shift(unsigned(e-d));
    return lhs.compare(rhs);
}
inline const std::array<double,96>& powers10(){
    static const auto powers=[]{
        std::array<double,96> p{};
        for(int i=-55;i<=40;++i)p[size_t(i+55)]=std::pow(10.,i);
        return p;
    }();
    return powers;
}
inline double shortest(float input){
    if(!std::isfinite(input))throw std::invalid_argument("Non-finite float32 weight");
    if(input==0.f)return static_cast<double>(input);
    const bool negative=std::signbit(input);
    const float f=std::abs(input);
    uint32_t bits=0;std::memcpy(&bits,&f,sizeof(bits));
    const auto exponent=(bits>>23)&255u, fraction=bits&0x7fffffu;
    const auto m=exponent?(fraction|0x800000u):fraction;
    const int e=exponent?int(exponent)-150:-149;
    // At a normal power of two the lower ULP is half the upper one,
    // except at the smallest normal where spacing is still subnormal.
    const uint32_t lower=4*m-((exponent>1&&fraction==0)?1u:2u);
    const uint32_t upper=4*m+2;
    const bool inclusive=(m&1u)==0;
    int k=int(std::floor(std::log10(double(f))));
    while(compare(1,k,m,e)>0)--k;
    while(compare(1,k+1,m,e)<=0)++k;
    for(int digits=1;digits<=9;++digits){
        const int d=k-digits+1;
        auto q=uint32_t(std::floor(double(f)/powers10().at(size_t(d+55))));
        // Correct the floor using exact arithmetic even near a decimal
        // power, so the approximation cannot change the chosen digits.
        while(compare(q,d,m,e)>0)--q;
        while(compare(q+1,d,m,e)<=0)++q;
        const auto inside=[&](uint32_t candidate){
            const int lo=compare(candidate,d,lower,e-2),hi=compare(candidate,d,upper,e-2);
            return (lo>0||(inclusive&&lo==0))&&(hi<0||(inclusive&&hi==0));
        };
        const bool a=inside(q),b=inside(q+1);
        if(!a&&!b)continue;
        if(!a)++q;
        else if(b){
            // Closest decimal, with an even last digit on an exact tie.
            const int mid=compare(2*q+1,d,2*m,e);
            if(mid<0||(mid==0&&(q&1u)))++q;
        }
        const auto text=std::to_string(q)+"e"+std::to_string(d);
        // No decimal separator: this is independent of the C locale.
        char* end=nullptr;
        const double result=std::strtod(text.c_str(),&end);
        if(end!=text.c_str()+text.size()||static_cast<float>(result)!=f)
            throw std::runtime_error("Float32 decimal round-trip failed");
        return negative?-result:result;
    }
    throw std::runtime_error("Cannot compact float32 weight");
}
inline void compact(Json& value){
    if(value.is_object()){
        const bool model=value.contains("architecture")&&value.contains("config")&&value.contains("weights");
        for(auto& item:value.items()){
            // Preserve all metadata, including arbitrary user metadata
            // that happens to contain model-like objects.
            if(item.key()=="metadata")continue;
            if(model&&item.key()=="weights"&&item.value().is_array()){
                for(auto& weight:item.value()){
                    if(!weight.is_number_float())continue;
                    const double d=weight.get<double>();
                    // Guard the float cast for binary64 values outside
                    // the finite binary32 range. They remain unchanged.
                    if(!std::isfinite(d)||std::abs(d)>double(std::numeric_limits<float>::max()))continue;
                    const auto f=static_cast<float>(d);
                    if(double(f)==d)weight=shortest(f);
                }
            }else compact(item.value());
        }
    }else if(value.is_array()){
        for(auto& item:value)compact(item);
    }
}
}
