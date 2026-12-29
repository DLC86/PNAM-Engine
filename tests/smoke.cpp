// SPDX-License-Identifier: GPL-3.0-only
#include "engine.h"
#include <cmath>
#include <cstdio>
#include <vector>
int main() {
    constexpr int frames = 32;
    for (int channels : {3, 8}) {
        auto* model = a2_create(channels, frames, 0.01f);
        if (!model) { std::fprintf(stderr, "%s\n", pnam_last_error()); return 1; }
        const std::size_t count = a2_count(model);
        const std::size_t expected = channels == 3 ? 1870 : 12145;
        if (count != expected) { std::fprintf(stderr, "weight count %zu != %zu\n", count, expected); a2_destroy(model); return 2; }
        std::vector<float> weights(count, 0.f), input(frames + PNAM_RECEPTIVE_FIELD, 0.1f), output(frames, -1.f);
        if (a2_forward(model, weights.data(), input.data(), output.data()) != PNAM_OK) {
            std::fprintf(stderr, "%s\n", pnam_last_error()); a2_destroy(model); return 3;
        }
        for (auto v : output) if (!std::isfinite(v) || v != 0.f) { a2_destroy(model); return 4; }
        a2_destroy(model);
    }
    return 0;
}
