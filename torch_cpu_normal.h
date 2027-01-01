// SPDX-License-Identifier: Zlib
// Portable, scalar-lane adaptation of the log256_ps and sincos256_ps routines
// in PyTorch v2.10.0 aten/src/ATen/native/cpu/avx_mathfun.h. Altered version:
// only the positive log and [0,2*pi] sin/cos domains used by normal_fill_16
// are retained; each AVX lane is evaluated independently without SIMD.
// RNG protocol follows v2.10.0 CPU DistributionTemplates.h and
// DistributionsHelper.h; no PyTorch runtime or headers are used.
/*
   AVX implementation of sin, cos, sincos, exp and log

   Based on "sse_mathfun.h", by Julien Pommier
   http://gruntthepeon.free.fr/ssemath/

   Copyright (C) 2012 Giovanni Garberoglio
   Interdisciplinary Laboratory for Computational Science (LISC)
   Fondazione Bruno Kessler and University of Trento
   via Sommarive, 18
   I-38123 Trento (Italy)

  This software is provided 'as-is', without any express or implied
  warranty.  In no event will the authors be held liable for any damages
  arising from the use of this software.

  Permission is granted to anyone to use this software for any purpose,
  including commercial applications, and to alter it and redistribute it
  freely, subject to the following restrictions:

  1. The origin of this software must not be misrepresented; you must not
     claim that you wrote the original software. If you use this software
     in a product, an acknowledgment in the product documentation would be
     appreciated but is not required.
  2. Altered source versions must be plainly marked as such, and must not be
     misrepresented as being the original software.
  3. This notice may not be removed or altered from any source distribution.

  (this is the zlib license)
*/
#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <random>

namespace pnam::initialization {

// Force individual float32 rounding for non-fused operations. Explicit
// fma matches the GCC AVX2/FMA build of the reference (no implicit
// contractions, including on ARM).
inline float lane_mul(float a,float b) { volatile float c=a*b; return c; }
inline float lane_add(float a,float b) { volatile float c=a+b; return c; }
inline float lane_sub(float a,float b) { volatile float c=a-b; return c; }
inline uint32_t float_bits(float x) { uint32_t v; std::memcpy(&v,&x,4); return v; }
inline float bits_float(uint32_t x) { float v; std::memcpy(&v,&x,4); return v; }

inline float anchor_log(float x) {
    // All inputs are in (0,1], never denormal or invalid.
    uint32_t bits=float_bits(x);
    float e=float(int(bits>>23)-127)+1.f;
    x=bits_float((bits&~0x7f800000u)|0x3f000000u);
    const bool small=x<0.707106781186547524f;
    const float tmp=small?x:0.f;
    x=lane_sub(x,1.f);
    e=lane_sub(e,small?1.f:0.f);
    x=lane_add(x,tmp);
    const float z=lane_mul(x,x);
    float y=7.0376836292E-2f;
    for(float p : {-1.1514610310E-1f,1.1676998740E-1f,-1.2420140846E-1f,
                   1.4249322787E-1f,-1.6668057665E-1f,2.0000714765E-1f,
                   -2.4999993993E-1f,3.3333331174E-1f})
        y=std::fma(y,x,p);
    y=std::fma(lane_mul(y,x),z,lane_mul(e,-2.12194440e-4f));
    y=std::fma(-z,.5f,y);
    x=lane_add(x,y);
    return std::fma(e,.693359375f,x);
}

inline void anchor_sincos(float x,float& s,float& c) {
    const uint32_t sign=float_bits(x)&0x80000000u;
    x=bits_float(float_bits(x)&0x7fffffffu);
    const int j=(int(lane_mul(x,1.27323954473516f))+1)&~1;
    const float yj=float(j);
    x=std::fma(yj,-0.78515625f,x);
    x=std::fma(yj,-2.4187564849853515625e-4f,x);
    x=std::fma(yj,-3.77489497744594108e-8f,x);
    const float z=lane_mul(x,x);
    float y=2.443315711809948E-005f;
    y=std::fma(y,z,-1.388731625493765E-003f);
    y=std::fma(y,z,4.166664568298827E-002f);
    y=lane_add(std::fma(lane_mul(y,z),z,-lane_mul(z,.5f)),1.f);
    float y2=-1.9515295891E-4f;
    y2=std::fma(y2,z,8.3321608736E-3f);
    y2=std::fma(y2,z,-1.6666654611E-1f);
    y2=std::fma(lane_mul(y2,z),x,x);
    const bool select_sin=(j&2)==0;
    const float ysin2=select_sin?y2:0.f;
    const float ysin1=select_sin?0.f:y;
    const float sv=lane_add(ysin1,ysin2);
    const float cv=lane_add(lane_sub(y,ysin1),lane_sub(y2,ysin2));
    s=bits_float(float_bits(sv)^sign^(uint32_t(j&4)<<29));
    c=bits_float(float_bits(cv)^(uint32_t((~(j-2))&4)<<29));
}

class TorchCpuNormal {
    std::mt19937 rng{0};
    bool cached=false;
    double next=0.;
    float unit32() { return float(rng()&0xffffffu)*0x1p-24f; }
    double unit64() {
        const uint64_t hi=rng();
        const uint64_t lo=rng();
        return double(((hi<<32)|lo)&0x1fffffffffffffull)*0x1p-53;
    }
    float scalar() {
        if(cached) {
            cached=false;
            return float(next*.01);
        }
        const double u1=unit64(),u2=unit64();
        constexpr double two_pi=6.2831853071795864769;
        const double r=std::sqrt(-2.0*std::log1p(-u2));
        const double theta=two_pi*u1;
        next=r*std::sin(theta);
        cached=true;
        return float((r*std::cos(theta))*.01);
    }
    static void block16(float* p) {
        for(int i=0;i<8;++i) {
            const float radius=std::sqrt(lane_mul(-2.f,anchor_log(lane_sub(1.f,p[i]))));
            const float theta=lane_mul(6.2831853071795864769f,p[i+8]);
            float s,c;
            anchor_sincos(theta,s,c);
            p[i]=std::fma(lane_mul(radius,c),.01f,0.f);
            p[i+8]=std::fma(lane_mul(radius,s),.01f,0.f);
        }
    }
public:
    // The generator (including its cached double sample) lives across every
    // normal_ call. A contiguous float tensor >=16 uses the independent
    // float32 block path, consuming n+16 uniforms for a partial final block.
    void fill(float* p,size_t n,size_t stride) {
        if(stride!=1 || n<16) {
            for(size_t i=0;i<n;++i) p[i*stride]=scalar();
            return;
        }
        for(size_t i=0;i<n;++i) p[i]=unit32();
        for(size_t i=0;i<=n-16;i+=16) block16(p+i);
        if(n%16) {
            auto* tail=p+n-16;
            for(int i=0;i<16;++i) tail[i]=unit32();
            block16(tail);
        }
    }
};
} // namespace pnam::initialization
