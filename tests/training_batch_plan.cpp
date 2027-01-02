// SPDX-License-Identifier: GPL-3.0-only
#include "engine.h"
#include "training_batch_plan.h"
#include <algorithm>
#include <array>
int main(){
    const uint32_t zero[]{0},seed[]{938},wide[]{4,0x80000000u};
    const uint64_t raw_zero[]{11749869230777074271ULL,4976686463289251617ULL,755828109848996024ULL,304881062738325533ULL};
    const uint64_t raw_wide[]{17443433341626001234ULL,567330655224825685ULL,3265498089795305291ULL,5551988627999311576ULL};
    pnam::training_batch_plan::Random a(zero,1),b(wide,2);
    for(size_t i=0;i<4;++i)if(a.next64()!=raw_zero[i]||b.next64()!=raw_wide[i])return 1;
    const size_t lengths[]{5,7,3,6};
    const uint8_t synthetic[]{0,0,1,0};
    std::array<size_t,21> permutation{},indices{},counts{};
    size_t total=0;
    if(pnam_training_batch_plan_seeded_v1(lengths,4,synthetic,3,0,3,seed,1,21,
        permutation.data(),indices.data(),counts.data(),&total)||total!=8)return 2;
    const size_t expected_perm[]{3,2,0,1,4,11,9,6,7,5,8,10,12,13,14,19,20,18,17,16,15};
    const size_t expected_counts[]{3,3,3,3,1,2,3,3};
    const size_t expected_indices[]{16,11,6,18,8,0,19,7,3,17,15,9,10,1,4,12,13,14,20,5,2};
    if(!std::equal(permutation.begin(),permutation.end(),expected_perm)||
       !std::equal(indices.begin(),indices.end(),expected_indices)||
       !std::equal(counts.begin(),counts.begin()+total,expected_counts))return 3;
    if(!pnam_training_batch_plan_seeded_v1(lengths,4,synthetic,3,0,3,seed,1,20,
        permutation.data(),indices.data(),counts.data(),&total))return 4;
    if(!pnam_training_batch_plan_seeded_v1(lengths,4,synthetic,3,0,4,seed,1,21,
        permutation.data(),indices.data(),counts.data(),&total))return 5;
    return 0;
}
