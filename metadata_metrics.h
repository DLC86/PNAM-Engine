// SPDX-License-Identifier: GPL-3.0-only
// NAM/ParaNAM export metadata: port of nam/models/base.py (Steven Atkinson
// and NAM contributors), preserving the 48 kHz seven-burst measurement.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>

namespace pnam_metadata {
constexpr std::size_t bursts = 7;
constexpr std::size_t sweep_points = 11;
constexpr std::size_t edge_trim = 1440;

// scipy.signal.sosfilt equivalent (double, DF-II transposed, zero state).
inline double loudness(const float* output, std::size_t count, std::size_t stimulus) {
    if (!output || !count || stimulus < bursts)
        throw std::invalid_argument("invalid metadata stimulus/output");
    constexpr double sos[2][5] = {
        {1.53512485958697, -2.69169618940638, 1.19839281085285,
         -1.69065929318241, 0.73248077421585},
        {1.0, -2.0, 1.0, -1.99004745483398, 0.99007225036621}
    };
    double state[2][2] = {};
    const auto length = stimulus / bursts;
    const auto trim = std::min(edge_trim, length / 4);
    // Translate stimulus coordinates into response coordinates, aligning
    // the last sample. Clamp at zero, including shorter responses.
    const auto translate = [=](std::size_t pos) {
        if (count >= stimulus) return count - stimulus + pos;
        const auto missing = stimulus - count;
        return pos > missing ? pos - missing : std::size_t(0);
    };
    std::array<double, bursts> sum{};
    std::array<std::size_t, bursts> start{}, stop{};
    for (std::size_t b = 0; b < bursts; ++b) {
        start[b] = translate(b * length + trim);
        stop[b] = translate((b + 1) * length - trim);
    }
    std::size_t b = 0;
    for (std::size_t i = 0; i < count; ++i) {
        double x = output[i];
        if (!std::isfinite(x)) throw std::invalid_argument("nonfinite metadata response");
        for (std::size_t stage = 0; stage < 2; ++stage) {
            const auto* c = sos[stage];
            const double y = c[0] * x + state[stage][0];
            state[stage][0] = c[1] * x - c[3] * y + state[stage][1];
            state[stage][1] = c[2] * x - c[4] * y;
            x = y;
        }
        while (b < bursts && i >= stop[b]) ++b;
        if (b < bursts && i >= start[b]) sum[b] += x * x;
    }
    double level = 0.;
    for (b = 0; b < bursts; ++b) {
        if (stop[b] <= start[b] || sum[b] <= 0.)
            return -std::numeric_limits<double>::infinity();
        level += -0.691 + 10. * std::log10(sum[b] / double(stop[b] - start[b]));
    }
    return level / double(bursts) + 3.;
}

inline double gain(const double* levels) {
    if (!levels) throw std::invalid_argument("null metadata gain sweep");
    double total = 0., last = 0.;
    for (std::size_t i = 0; i < sweep_points; ++i) {
        const double db = levels[i];
        if (std::isnan(db) || db == std::numeric_limits<double>::infinity())
            throw std::invalid_argument("nonfinite metadata gain sweep");
        last = db == -std::numeric_limits<double>::infinity() ? 0. : std::pow(10., db / 20.);
        total += last;
    }
    const double range = 0.5 * (last * double(sweep_points));
    if (!std::isfinite(range) || range <= 0.) return 0.;
    return std::clamp((total - range) / range, 0., 1.);
}
} // namespace pnam_metadata
