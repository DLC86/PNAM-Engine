// SPDX-License-Identifier: GPL-3.0-only
#pragma once
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <string>

namespace pnam::initialization {

// Static A2 v1: canonical packed 3/8-channel model. These dimensions match
// config_model_packed.json and the cpugrad A2 graph, not arbitrary WaveNets.
inline constexpr std::array<int, 23> kernels{
    6,6,6,6,6,6,6, 6,6,6,6,6,6,6, 15,15, 6,6,6,6,6,6,6};
inline constexpr std::size_t count(int c) { return 179*c*c + 86*c + 1; }

// Keep a fixed MT19937 mapping, rather than implementation-defined
// uniform_real_distribution. PackedConv1d first initializes the combined
// convolution, then independently initializes its Lite and Full blocks.
// The discarded draws are part of the legacy seeded initialization order.
inline void packed_a2(std::uint64_t seed, float* lite, float* full, int taps,
                      std::size_t* inactive_lite, std::size_t* inactive_full) {
    std::mt19937 rng(static_cast<std::uint32_t>(seed));
    std::array<float*, 2> weights{lite, full};
    std::array<std::size_t*, 2> inactive{inactive_lite, inactive_full};
    std::array<std::size_t, 2> offset{};

    auto conv = [&](int in_l, int in_f, int out_l, int out_f,
                    int kernel, bool bias, bool shared_input, bool disconnected=false) {
        const int combined_in = shared_input ? in_l : in_l+in_f;
        const int combined_out = out_l+out_f;
        rng.discard(static_cast<unsigned long long>(combined_in*combined_out*kernel
                    + (bias ? combined_out : 0)));
        for (int i=0; i<2; ++i) {
            const int in = i==0 ? in_l : in_f;
            const int out = i==0 ? out_l : out_f;
            const int fan_in = in*kernel;
            const float bound = static_cast<float>(1.0/std::sqrt(double(fan_in)));
            auto& at = offset[i];
            auto draw = [&]() {
                const float unit = float(rng() & 0x00ffffffu) * 0x1p-24f;
                return std::fma(unit, 2.0f*bound, -bound);
            };
            if (disconnected) inactive[i][0] = at;
            for (int k=0; k<out*fan_in; ++k) weights[i][at++] = draw();
            if (disconnected) inactive[i][1] = at;
            if (bias) for (int k=0; k<out; ++k) weights[i][at++] = draw();
            if (disconnected) inactive[i][2] = at;
        }
    };
    conv(1,1,3,8,1,false,true); // input rechannel
    for (std::size_t i=0; i<kernels.size(); ++i) {
        conv(3,8,3,8,kernels[i],true,false);
        conv(1,1,3,8,1,false,true); // condition mixer
        conv(3,8,3,8,1,true,false,i+1==kernels.size());
    }
    conv(3,8,1,1,16,true,false); // head rechannel
    for (int i=0; i<2; ++i)
        for (int j=1; j<taps; ++j) weights[i][offset[i]++] = 0.0f;
}

// Canonical NAM export config, emitted independently of any Python model.
inline std::string export_config(int c, bool fast) {
    std::string s = R"({"layers":[{"input_size":1,"condition_size":1,"head":{"out_channels":1,"kernel_size":16,"bias":true},"channels":)";
    s += std::to_string(c);
    s += R"(,"kernel_sizes":[)";
    for (std::size_t i=0; i<kernels.size(); ++i) {
        if (i) s += ',';
        s += std::to_string(kernels[i]);
    }
    s += R"(],"dilations":[1,3,7,17,41,101,239,1,3,7,17,41,101,239,1,13,1,3,7,17,41,101,239],"activation":[)";
    for (std::size_t i=0; i<kernels.size(); ++i) {
        if (i) s += ',';
        s += fast ? R"({"type":"Fasttanh"})" : R"({"type":"LeakyReLU","negative_slope":0.01})";
    }
    s += R"(],"bottleneck":)" + std::to_string(c);
    s += R"(,"head1x1":{"active":false,"out_channels":1,"groups":1},"layer1x1":{"active":true,"groups":1},"groups_input":1,"groups_input_mixin":1)";
    for (const char* key : {"conv_pre_film","conv_post_film","input_mixin_pre_film",
            "input_mixin_post_film","activation_pre_film","activation_post_film",
            "layer1x1_post_film","head1x1_post_film"}) {
        s += ",\"";
        s += key;
        s += R"(":{"active":false,"shift":true,"groups":1})";
    }
    s += R"(,"gating_mode":[)";
    for (std::size_t i=0; i<kernels.size(); ++i) {
        if (i) s += ',';
        s += "\"none\"";
    }
    s += R"(],"secondary_activation":[)";
    for (std::size_t i=0; i<kernels.size(); ++i) {
        if (i) s += ',';
        s += "null";
    }
    s += R"(],"slimmable":null}],"head":null,"head_scale":0.01})";
    return s;
}

} // namespace pnam::initialization
