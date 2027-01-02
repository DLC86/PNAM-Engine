// SPDX-License-Identifier: GPL-3.0-only
#pragma once
#include "training_state.h"
#include <vector>
#include <algorithm>
#include <limits>
#include <stdexcept>

namespace pnam::training_buffers {
inline void require(bool ok,const char* why){if(!ok)throw std::invalid_argument(why);}
// A member's optimizer arena. Weights are borrowed (from the live model).
// Moment and average addresses remain stable until destruction.
struct Buffers {
    std::vector<const float*> weights;
    std::vector<size_t> sizes,offsets;
    std::vector<float> moments,averages;
    size_t total=0,count=0;
    uint64_t start;
    int mode;
    bool step_ema,initialized=false;

    Buffers(const float* const* w,const size_t* n,size_t tensors,int m,uint64_t epochs,bool step):
        start(m==1?1:epochs/2+1),mode(m),step_ema(step) {
        require(w&&n&&tensors&&mode>=0&&mode<=2&&(!step||m==1),"Invalid training buffer layout or averaging mode");
        for(size_t i=0;i<tensors;++i) {
            require(w[i]&&n[i]&&n[i]<=std::numeric_limits<size_t>::max()/2-total,"Invalid training tensor size");
            weights.push_back(w[i]); sizes.push_back(n[i]); offsets.push_back(total); total+=n[i];
        }
        require(total<=moments.max_size()/2,"Training buffer size overflow");
        moments.resize(2*total);
    }
    void allocate_average() {
        require(mode!=0,"Weight averaging is disabled");
        if(!initialized){averages.resize(total);initialized=true;}
    }
    void seed() {
        if(initialized)return;
        for(size_t i=0;i<sizes.size();++i)training_state::validate_weights(weights[i],sizes[i]);
        allocate_average();
        for(size_t i=0;i<sizes.size();++i)std::copy_n(weights[i],sizes[i],averages.data()+offsets[i]);
    }
    void restore(uint64_t saved,uint64_t limit) {
        require(!initialized&&!count&&saved<=limit&&saved<=std::numeric_limits<size_t>::max()&&(!saved||mode!=0),
                "Invalid weight averaging checkpoint clock");
        if(saved)allocate_average();
        count=static_cast<size_t>(saved);
    }
    void initialize_step(){if(step_ema)seed();}
    void update(uint64_t epoch) {
        if(step_ema||mode==0||epoch<start)return;
        require(count<std::numeric_limits<size_t>::max(),"Weight averaging clock overflow");
        if(!count){seed();count=1;return;}
        require(initialized,"Missing weight average");
        const auto next=count+1;
        double rate=mode==1?.1:1./double(next);
        for(size_t i=0;i<sizes.size();++i)training_state::average(averages.data()+offsets[i],weights[i],sizes[i],rate);
        count=next;
    }
    float* slot(size_t i,int kind) {
        require(i<sizes.size()&&kind>=0&&kind<=2,"Invalid training buffer slot");
        if(kind==2){require(initialized,"Weight average not initialized");return averages.data()+offsets[i];}
        return moments.data()+2*offsets[i]+(kind==1?sizes[i]:0);
    }
};
}
