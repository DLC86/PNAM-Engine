// SPDX-License-Identifier: GPL-3.0-only
#include "engine.h"
#include <array>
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
    return 0;
}
