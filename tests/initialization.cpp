// SPDX-License-Identifier: GPL-3.0-only
#include "engine.h"
#include <array>
#include <algorithm>
#include <cstring>
#include <cmath>
#include <cstdio>
#include <vector>

int main() {
    std::vector<float> lite(1870), full(12145), lite2(1870+15), full2(12145+15);
    std::array<size_t,3> ls{}, fs{}, ls2{}, fs2{};
    if (pnam_a2_initialize_packed_v1(938,0,lite.data(),lite.size(),full.data(),full.size(),ls.data(),fs.data()) ||
        pnam_a2_initialize_packed_v1(938,16,lite2.data(),lite2.size(),full2.data(),full2.size(),ls2.data(),fs2.data()))
        return 1;
    if (ls != std::array<size_t,3>{1809,1818,1821} ||
        fs != std::array<size_t,3>{11944,12008,12016} || ls != ls2 || fs != fs2) return 2;
    for (size_t i=0; i<lite2.size(); ++i)
        if (!std::isfinite(lite2[i]) || lite2[i] != (i<lite.size()?lite[i]:0.f)) return 3;
    for (size_t i=0; i<full2.size(); ++i)
        if (!std::isfinite(full2[i]) || full2[i] != (i<full.size()?full[i]:0.f)) return 4;
    auto first = lite.front();
    if (pnam_a2_initialize_packed_v1(939,0,lite.data(),lite.size(),full.data(),full.size(),ls.data(),fs.data()) ||
        lite.front()==first) return 5;
    if (pnam_a2_initialize_packed_v1(938,1,lite.data(),lite.size(),full.data(),full.size(),ls.data(),fs.data()) != PNAM_ERR_INVALID ||
        pnam_a2_initialize_packed_v1(938,0,lite.data(),lite.size()-1,full.data(),full.size(),ls.data(),fs.data()) != PNAM_ERR_INVALID)
        return 6;
    if (!pnam_a2_initial_config_v1(3,PNAM_ACT_LEAKY_RELU) ||
        !pnam_a2_initial_config_v1(8,PNAM_ACT_FAST_TANH) ||
        pnam_a2_initial_config_v1(16,PNAM_ACT_LEAKY_RELU) ||
        pnam_a2_initial_config_v1(3,99)) return 7;
    const int hidden[]={4};
    const float coeff[]={1.f,.37816456f};
    const int targets[]={3,1,0,3,2,2};
    const size_t count=1870+16+2+13*6;
    std::vector<float> h(count), repeat(count), f(12145+16+2+13*6);
    uint64_t cursor=0, next=0;
    if(pnam_a2_initialize_hyper_v1(938,0,3,3,hidden,1,coeff,2,targets,2,h.data(),h.size(),&cursor) ||
       cursor!=1886 ||
       pnam_a2_initialize_hyper_v1(938,0,3,3,hidden,1,coeff,2,targets,2,repeat.data(),repeat.size(),&next) ||
       h!=repeat || cursor!=next) return 8;
    if(pnam_a2_initialize_hyper_v1(938,cursor,8,3,hidden,1,coeff,2,targets,2,f.data(),f.size(),&next) ||
       next!=cursor+12145+16) return 9;
    if(h[1886]!=coeff[0] || h[1887]!=coeff[1]) return 10;
    for(size_t i=1888;i<h.size()-13;++i) if(h[i]!=0.f) return 11;
    const auto* anchor=h.data()+h.size()-13;
    for(int i=0;i<3;++i) if(anchor[i]!=0.f || anchor[3+2*i+1]!=0.f ||
        !std::isfinite(anchor[3+2*i]) || anchor[3+2*i]==0.f) return 12;
    if(anchor[9]!=0.f || anchor[10]!=0.f || anchor[11]==0.f || anchor[12]==0.f) return 13;
    if(pnam_a2_initialize_hyper_v1(938,0,3,3,hidden,1,coeff,2,targets,2,h.data(),h.size()-1,&next)!=PNAM_ERR_INVALID ||
       !pnam_a2_hyper_layout_v1(3) || pnam_a2_hyper_layout_v1(16)) return 14;
    // Golden from PyTorch v2.10.0 avx_mathfun.h compiled with GCC
    // AVX2/FMA, using its CPU normal call/caching protocol. Mix scalar,
    // strided, contiguous, remainder and full targets.
    const int mixed[]={3,1,0,3,18,2,8,120,4,3,45,1,8,16,3,1,128,0,3,17,2};
    constexpr size_t anchor_count=845;
    std::vector<float> v1(1870+anchor_count*4),v2(v1.size()),v2_again(v1.size());
    uint64_t d1=0,d2=0,d3=0;
    if(pnam_a2_initialize_hyper_v1(938,0,3,2,nullptr,0,nullptr,0,mixed,7,v1.data(),v1.size(),&d1) ||
       pnam_a2_initialize_hyper_v2(938,0,3,2,nullptr,0,nullptr,0,mixed,7,v2.data(),v2.size(),&d2) ||
       pnam_a2_initialize_hyper_v2(939,0,3,2,nullptr,0,nullptr,0,mixed,7,v2_again.data(),v2_again.size(),&d3) ||
       d1!=d2 || d2!=d3 || !std::equal(v1.begin(),v1.end()-anchor_count,v2.begin()) ||
       !std::equal(v2.end()-anchor_count,v2.end(),v2_again.end()-anchor_count) ||
       std::equal(v1.end()-anchor_count,v1.end(),v2.end()-anchor_count)) return 15;
    uint64_t hash=14695981039346656037ull;
    for(auto i=v2.end()-anchor_count;i!=v2.end();++i) {
        uint32_t bits;
        std::memcpy(&bits,&*i,sizeof(bits));
        hash^=bits;
        hash*=1099511628211ull;
    }
    if(hash!=0x39e1ae8dcb9bbc7full) {
        std::fprintf(stderr,"Unexpected Torch CPU anchor hash: %016llx\n",
                     static_cast<unsigned long long>(hash));
        return 16;
    }
    // FiLMA2 Full base, shared hidden layer, zero readout and reserved anchor.
    constexpr size_t width=368;
    std::vector<float> film(12145+16*4+2+width*18), same(film.size()),
        linear(12145+width*5);
    if(pnam_a2_initialize_film_v1(938,3,1,coeff,2,film.data(),film.size()) ||
       pnam_a2_initialize_film_v1(938,3,1,coeff,2,same.data(),same.size()) ||
       pnam_a2_initialize_film_v1(938,3,0,nullptr,0,linear.data(),linear.size()) ||
       film!=same || !std::equal(linear.begin(),linear.begin()+12145,film.begin()) ||
       film[12145+64]!=coeff[0] || film[12145+65]!=coeff[1]) return 17;
    if(!std::all_of(film.begin()+12145+66,film.end(),[](float v){return v==0.f;}) ||
       !std::all_of(linear.begin()+12145,linear.end(),[](float v){return v==0.f;})) return 18;
    if(pnam_a2_initialize_film_v1(938,3,2,coeff,2,film.data(),film.size())!=PNAM_ERR_INVALID ||
       pnam_a2_initialize_film_v1(938,3,0,coeff,2,linear.data(),linear.size())!=PNAM_ERR_INVALID ||
       pnam_a2_initialize_film_v1(938,3,1,coeff,2,film.data(),film.size()-1)!=PNAM_ERR_INVALID) return 19;
    return 0;
}
