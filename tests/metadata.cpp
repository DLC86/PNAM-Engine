// SPDX-License-Identifier: GPL-3.0-only
#include "engine.h"
#include <array>
#include <cmath>
#include <cstdio>
#include <limits>
#include <vector>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "failed: %s (%s)\n", #x, pnam_last_error()); return 1; } } while (0)
int main() {
    // Impulse-train, 7x128 samples, a frozen scipy.signal.sosfilt golden.
    std::vector<float> signal(896);
    for (size_t i = 0; i < signal.size(); ++i)
        signal[i] = float(int(i % 23) - 11) / 64.f;
    double db = 0., gain = 0.;
    CHECK(pnam_metadata_loudness(signal.data(), signal.size(), signal.size(), &db) == PNAM_OK);
    CHECK(std::abs(db - -13.879038581215902) < 1e-10);
    std::array<double, 11> levels;
    levels[0] = -std::numeric_limits<double>::infinity();
    for (size_t i = 1; i < levels.size(); ++i) levels[i] = 20. * std::log10(double(i) / 10.);
    CHECK(pnam_metadata_gain(levels.data(), &gain) == PNAM_OK);
    CHECK(std::abs(gain) < 1e-12);
    levels.fill(-std::numeric_limits<double>::infinity());
    CHECK(pnam_metadata_gain(levels.data(), &gain) == PNAM_OK && gain == 0.);
    signal[0] = std::numeric_limits<float>::quiet_NaN();
    CHECK(pnam_metadata_loudness(signal.data(), signal.size(), signal.size(), &db) == PNAM_ERR_INVALID);
    signal[0] = 0.f;
    // Native A2 measurement, including FIR tail and the silent-response rule.
    for (int channels : {3, 8}) {
        for (int taps : {0, 3}) {
            const size_t n = 179u * channels * channels + 86u * channels + 1u + (taps ? taps - 1 : 0);
            std::vector<float> weights(n);
            CHECK(pnam_a2_metadata(weights.data(), n, channels, .01f, PNAM_ACT_LEAKY_RELU,
                                   taps, signal.data(), signal.size(), &db, &gain) == PNAM_OK);
            CHECK(std::isinf(db) && db < 0 && gain == 0.);
            CHECK(pnam_a2_metadata(weights.data(), n-1, channels, .01f, PNAM_ACT_LEAKY_RELU,
                                   taps, signal.data(), signal.size(), &db, &gain) == PNAM_ERR_INVALID);
        }
    }
    return 0;
}
