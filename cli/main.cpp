// SPDX-License-Identifier: GPL-3.0-only
// First headless PNAM-Engine entry point. Uses the existing public C ABI.
#include "engine.h"

#include <cmath>
#include <cstdio>
#include <exception>
#include <limits>
#include <memory>
#include <string_view>
#include <vector>

namespace {
void usage(FILE* out) {
    std::fputs("Usage: pnam <command>\n"
               "  info       Report compiled engine capabilities (JSON)\n"
               "  probe-cpu  Run a native Lite/Full A2 forward/backward smoke check\n"
               "  --version  Print the engine version\n"
               "  --help     Show this help\n", out);
}

void json_string(const char* value) {
    std::putchar('"');
    for (const unsigned char* p = reinterpret_cast<const unsigned char*>(value); *p; ++p) {
        if (*p == '"' || *p == '\\') {
            std::putchar('\\');
            std::putchar(*p);
        } else if (*p < 0x20) {
            std::printf("\\u%04x", static_cast<unsigned>(*p));
        } else {
            std::putchar(*p);
        }
    }
    std::putchar('"');
}

int info() {
    std::fputs("{\"schema_version\":1,\"engine_version\":", stdout);
    json_string(pnam_cpugrad_version());
    std::printf(",\"capabilities\":%u,\"gpu_compiled\":%s}\n",
                static_cast<unsigned>(pnam_capabilities()),
                pnam_cpugrad_has_gpu() ? "true" : "false");
    return 0;
}

int engine_error(const char* operation) {
    std::fprintf(stderr, "%s: %s\n", operation, pnam_last_error());
    return 1;
}

int probe_cpu() {
    constexpr int frames = 32;
    using Kernel = std::unique_ptr<PnamA2Kernel, decltype(&a2_destroy)>;
    for (const int channels : {3, 8}) {
        Kernel kernel(a2_create(channels, frames, 0.01f), &a2_destroy);
        if (!kernel)
            return engine_error("a2_create");
        const auto count = a2_count(kernel.get());
        const auto expected = channels == 3 ? 1870u : 12145u;
        if (count != expected) {
            std::fprintf(stderr, "Unexpected A2 weight count for C=%d\n", channels);
            return 1;
        }
        const float unset = std::numeric_limits<float>::quiet_NaN();
        std::vector<float> weights(count, 0.0f);
        std::vector<float> input(frames + PNAM_RECEPTIVE_FIELD, 0.1f);
        std::vector<float> output(frames, unset);
        std::vector<float> error(frames, 1.0f);
        std::vector<float> gradient(count, unset);
        if (a2_forward(kernel.get(), weights.data(), input.data(), output.data()) != PNAM_OK)
            return engine_error("a2_forward");
        for (const float v : output) {
            if (!std::isfinite(v) || v != 0.0f) {
                std::fprintf(stderr, "Unexpected output for zero weights (C=%d)\n", channels);
                return 1;
            }
        }
        if (a2_backward(kernel.get(), error.data(), gradient.data()) != PNAM_OK)
            return engine_error("a2_backward");
        for (const float v : gradient) {
            if (!std::isfinite(v)) {
                std::fprintf(stderr, "Nonfinite or unwritten gradient (C=%d)\n", channels);
                return 1;
            }
        }
    }
    std::puts("{\"schema_version\":1,\"device\":\"cpu\",\"lite\":true,\"full\":true,\"ok\":true}");
    return 0;
}
} // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 2) {
            usage(stderr);
            return 2;
        }
        const std::string_view command(argv[1]);
        if (command == "--help" || command == "-h") {
            usage(stdout);
            return 0;
        }
        if (command == "--version") {
            std::puts(pnam_cpugrad_version());
            return 0;
        }
        if (command == "info")
            return info();
        if (command == "probe-cpu")
            return probe_cpu();
        std::fprintf(stderr, "Unknown command: %s\n", argv[1]);
        usage(stderr);
        return 2;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "PNAM: %s\n", e.what());
        return 1;
    }
}
