// SPDX-License-Identifier: GPL-3.0-only
// NumPy/PCG-compatible algorithms; see RNG_NOTICE.md for upstream notices.
#pragma once
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace pnam::training_batch_plan {
inline void require(bool ok,const char* why){if(!ok)throw std::invalid_argument(why);}

// NumPy default_rng compatibility: SeedSequence entropy mixing and
// PCG XSL RR 128/64, including its buffered low/high 32-bit outputs.
// Explicit unsigned arithmetic avoids compiler-specific 128-bit types.
struct U128 { uint64_t hi,lo; };
inline U128 add(U128 a,U128 b){
    const auto lo=a.lo+b.lo;return {a.hi+b.hi+(lo<a.lo),lo};
}
inline uint64_t mul_high(uint64_t a,uint64_t b){
    const uint64_t a0=uint32_t(a),a1=a>>32,b0=uint32_t(b),b1=b>>32;
    const auto w=a0*b0, t=a1*b0+(w>>32);
    const auto u=a0*b1+uint32_t(t);
    return a1*b1+(t>>32)+(u>>32);
}
inline U128 mul(U128 a,U128 b){
    return {mul_high(a.lo,b.lo)+a.hi*b.lo+a.lo*b.hi,a.lo*b.lo};
}
inline uint32_t hash_word(uint32_t x,uint32_t& h){
    x^=h;h*=0x931e8875u;x*=h;return x^(x>>16);
}
inline uint32_t mix_word(uint32_t x,uint32_t y){
    const uint32_t r=0xca01f9ddu*x-0x4973f715u*y;return r^(r>>16);
}
inline std::array<uint64_t,4> seed_words(const uint32_t* words,size_t n){
    require(words&&n,"Missing training entropy");
    std::array<uint32_t,4> pool{};
    uint32_t h=0x43b0d7e5u;
    for(size_t i=0;i<pool.size();++i)pool[i]=hash_word(i<n?words[i]:0,h);
    for(size_t src=0;src<pool.size();++src)
        for(size_t dst=0;dst<pool.size();++dst)
            if(src!=dst)pool[dst]=mix_word(pool[dst],hash_word(pool[src],h));
    for(size_t i=pool.size();i<n;++i)
        for(auto& x:pool)x=mix_word(x,hash_word(words[i],h));
    h=0x8b51f9ddu;
    std::array<uint64_t,4> result{};
    for(size_t i=0;i<8;++i){
        uint32_t x=pool[i%4]^h;h*=0x58f38dedu;x*=h;x^=x>>16;
        result[i/2]|=uint64_t(x)<<(32*(i%2));
    }
    return result;
}
class Random {
    U128 state{},increment{};
    bool buffered=false;
    uint32_t upper=0;
    void advance(){state=add(mul(state,{0x2360ed051fc65da4ULL,0x4385df649fccf645ULL}),increment);}
public:
    Random(const uint32_t* words,size_t n){
        const auto s=seed_words(words,n);
        increment={s[2]<<1|(s[3]>>63),s[3]<<1|1};
        advance();state=add(state,{s[0],s[1]});advance();
    }
    uint64_t next64(){
        advance();
        const auto x=state.hi^state.lo;
        const auto r=unsigned(state.hi>>58);
        return (x>>r)|(x<<((64-r)&63));
    }
    uint32_t next32(){
        if(buffered){buffered=false;return upper;}
        const auto x=next64();upper=uint32_t(x>>32);buffered=true;return uint32_t(x);
    }
    size_t interval(size_t max){
        if(!max)return 0;
        uint64_t mask=max;
        for(unsigned shift=1;shift<64;shift*=2)mask|=mask>>shift;
        uint64_t value;
        do {value=(max<=UINT32_MAX?uint64_t(next32()):next64())&mask;}while(value>max);
        return static_cast<size_t>(value);
    }
    template<class T> void shuffle(std::vector<T>& items){
        for(size_t i=items.size();i>1;--i)std::swap(items[i-1],items[interval(i-1)]);
    }
    void shuffle(size_t* items,size_t n){
        for(size_t i=n;i>1;--i)std::swap(items[i-1],items[interval(i-1)]);
    }
};

using Batch=std::vector<size_t>;
struct GroupedBatch {size_t capture;Batch indices;};
inline void plan(const size_t* lengths,size_t captures,const uint8_t* synthetic,
                 size_t batch,bool drop_last,size_t combinations,Random& rng,
                 size_t capacity,size_t* permutation,size_t* indices,size_t* counts,size_t* total){
    require(total&&batch&&combinations&&combinations<=batch&&lengths&&synthetic&&captures,
            "Invalid seeded training batch arguments");
    *total=0;
    size_t windows=0;
    for(size_t i=0;i<captures;++i){
        require(lengths[i]<=capacity-windows,"Training plan exceeds capacity");windows+=lengths[i];
        require(synthetic[i]<=1,"Invalid synthetic capture flag");
    }
    require(!windows||(permutation&&indices&&counts),"Missing batch plan output");
    if(!windows)return;
    std::vector<GroupedBatch> original;
    size_t offset=0;
    for(size_t capture=0;capture<captures;++capture){
        const auto n=lengths[capture];
        std::iota(permutation+offset,permutation+offset+n,offset);
        rng.shuffle(permutation+offset,n);
        const auto end=drop_last?n/batch*batch:n;
        for(size_t j=0;j<end;){
            const auto count=std::min(batch,end-j);
            original.push_back({capture,Batch(permutation+offset+j,permutation+offset+j+count)});
            j+=count;
        }
        offset+=n;
    }
    rng.shuffle(original);
    std::vector<Batch> result;
    result.reserve(original.size());
    if(combinations==1){
        for(auto& b:original)result.push_back(std::move(b.indices));
    }else{
        std::vector<std::deque<Batch>> queues(captures);
        std::vector<size_t> order;
        std::vector<Batch> partial;
        for(auto& b:original){
            if(b.indices.size()==batch&&!synthetic[b.capture]){
                auto& q=queues[b.capture];
                if(q.empty())order.push_back(b.capture);
                q.push_back(std::move(b.indices));
            }else partial.push_back(std::move(b.indices));
        }
        while(!order.empty()){
            auto keys=order;
            rng.shuffle(keys);
            std::stable_sort(keys.begin(),keys.end(),[&](size_t a,size_t b){return queues[a].size()>queues[b].size();});
            keys.resize(std::min(keys.size(),combinations));
            std::vector<Batch> mixed(keys.size());
            // Rotate the chosen queues in their selection order. Preserve the
            // reference dictionary insertion order for the next RNG shuffle.
            size_t destination=0;
            for(auto key:keys){
                auto& q=queues[key];
                for(auto index:q.front()){
                    mixed[destination].push_back(index);
                    destination=(destination+1==keys.size()?0:destination+1);
                }
                q.pop_front();
                order.erase(std::find(order.begin(),order.end(),key));
                if(!q.empty())order.push_back(key);
            }
            for(auto& b:mixed)result.push_back(std::move(b));
        }
        for(auto& b:partial)result.push_back(std::move(b));
        rng.shuffle(result);
    }
    offset=0;
    for(size_t i=0;i<result.size();++i){
        counts[i]=result[i].size();
        std::copy(result[i].begin(),result[i].end(),indices+offset);
        offset+=counts[i];
    }
    *total=result.size();
}
}
