// SPDX-License-Identifier: GPL-3.0-only
#include "engine.h"
#include "json.hpp"
#include <string>
int main(){
    using Json=nlohmann::json;
    const auto payload=Json::parse(R"({"architecture":"ParametricSlimmableContainer",
        "metadata":{"training":{"epoch":3,"epoch_lite":2,"validation_esr_full":0.1,"validation_esr_lite":0.2,"validation_reference":"full","mrstft_weight":0.1},"gain":0.8},
        "config":{"submodels":[{"name":"lite","architecture":"WaveNetHyper","config":{},"weight_offset":0,"weight_count":2},
        {"name":"full","architecture":"WaveNetHyper","config":{},"weight_offset":2,"weight_count":2}]},
        "weights":[0.12345678901234567,-0.5,0.25,1.23456789012345]})");
    const auto request=Json::parse(R"({"advanced_training":{"a2_flavor":"lite"},"measured":[{"loudness":-20.0},null],"intermediate":true})");
    const char* out=nullptr;
    auto raw=payload.dump(),req=request.dump();
    if(pnam_export_finalize_v1(raw.c_str(),req.c_str(),&out)||!out)return 1;
    const auto result=Json::parse(out);
    const auto& md=result.at("metadata");const auto& training=md.at("training");
    if(result.at("architecture")!="WaveNetHyper"||result.at("weights")!=Json::array({payload["weights"][0],payload["weights"][1]})||
       md["loudness"]!=-20.||md.contains("gain")||!md.contains("date")||
       training["a2_flavor"]!="lite"||training.contains("validation_reference")||
       training.contains("validation_esr_full")||training["validation_esr_lite"]!=0.2||
       !training["intermediate"].get<bool>()||!training["advanced_training"]["fit_mrstft"].get<bool>())return 2;
    auto invalid=payload;invalid["config"]["submodels"][0]["weight_count"]=99;
    if(!pnam_export_finalize_v1(invalid.dump().c_str(),req.c_str(),&out))return 3;
    auto invalid_measure=request;invalid_measure["measured"][0]["gain"]="invalid";
    if(!pnam_export_finalize_v1(raw.c_str(),invalid_measure.dump().c_str(),&out))return 4;
    return 0;
}
