// SPDX-License-Identifier: GPL-3.0-only
#include "engine.h"
#include "export_weight_compaction.h"
#include <array>
#include <cstring>
#include <cmath>

int main(){
    using namespace pnam::export_weight_compaction;
    const std::array<uint32_t,14> bits{0u,0x80000000u,1u,2u,0x007fffffu,0x00800000u,
        0x3eaaaaabu,0x3f800001u,0x3f7fffffu,0x4b800001u,0x7f7fffffu,0x80000001u,
        0x3f000001u,0x3dcccccdu};
    const std::array<double,14> expected{0.,-0.,1e-45,3e-45,1.1754942e-38,1.1754944e-38,
        .33333334,1.0000001,.99999994,16777218.,3.4028235e38,-1e-45,.50000006,.1};
    Json weights=Json::array();
    for(size_t i=0;i<bits.size();++i){
        float f;std::memcpy(&f,&bits[i],sizeof(f));
        const auto d=shortest(f);
        if(d!=expected[i]||std::signbit(d)!=std::signbit(expected[i])||static_cast<float>(d)!=f)return 1;
        weights.push_back(double(f));
    }
    weights.push_back(9007199254740993ULL);weights.push_back(.11111111111111111);
    weights.push_back(1e300);weights.push_back(1e-300);
    const auto exact=double(float(.1));
    const Json inner={{"architecture","WaveNet"},{"config",{{"head_scale",exact}}},{"weights",weights}};
    const Json payload={{"architecture","Sequential"},{"config",{{"models",Json::array({inner})}}},
        {"metadata",{{"model",inner}}},{"weights",Json::array()}};
    const char* out=nullptr;
    auto raw=payload.dump();
    if(pnam_export_compact_v1(raw.c_str(),&out)||!out)return 2;
    const auto result=Json::parse(out);
    const auto& model=result.at("config").at("models").at(0);
    if(model.at("config")!=inner.at("config")||result.at("metadata")!=payload.at("metadata"))return 3;
    const auto& compacted=model.at("weights");
    for(size_t i=0;i<bits.size();++i){
        const auto val=compacted[i].get<double>();
        if(!compacted[i].is_number_float()||val!=expected[i]||std::signbit(val)!=std::signbit(expected[i]))return 4;
    }
    for(size_t i=bits.size();i<weights.size();++i)
        if(compacted[i]!=weights[i]||compacted[i].type()!=weights[i].type())return 5;
    const auto once=result.dump();
    if(pnam_export_compact_v1(once.c_str(),&out)||Json::parse(out)!=result)return 6;
    if(!pnam_export_compact_v1("{",&out))return 7;
    // Finalization must use the same helper, without an extra Python pass.
    Json branch={{"model",inner},{"max_value",1}};
    const Json packed={{"architecture","SlimmableContainer"},{"metadata",Json::object()},
        {"config",{{"submodels",Json::array({branch,branch})}}},{"weights",Json::array()}};
    const Json request={{"advanced_training",{{"a2_flavor","lite"}}},
        {"measured",Json::array({Json::object(),Json()})}};
    if(pnam_export_finalize_v1(packed.dump().c_str(),request.dump().c_str(),&out))return 8;
    if(Json::parse(out).at("weights")!=compacted)return 9;
    return 0;
}
