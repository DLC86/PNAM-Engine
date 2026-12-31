// SPDX-License-Identifier: GPL-3.0-only
// ParaNAM cpugrad/gpugrad backend. See engine.h for the ABI contract.
//
// Attribution: the A2 graph now comes from the MIT cpugrad PNAM model.
// GPU shared-weight layout / split MR-STFT step adapted from Bolt's
// core/gpu_a2.h (GPL-3.0, by the Bolt authors). The native trainer also
// follows the nam-cpu-trainer paths (GPL-3.0, Mike Oliphant).
// The CPU conditioner math follows Bolt's
// core/hypernet.h and ParaNAM's fast_cpu_model.py. The MR-STFT, loss
// coefficient and Adam semantics follow ParaNAM's fast_cpu_loss.py /
// native/fast_cpu. cpugrad/gpugrad themselves are MIT (Mike Oliphant) and
// are used as headers, not copied.
//
// Build flavours (CMake defines):
//   PNAM_CPUGRAD_NO_GPU    no Vulkan SDK: GPU entry points report that
//                          clearly instead of pretending to run.
//   PNAM_CPUGRAD_NO_GRAPH  no cpugrad headers: only the host-side pieces
//                          (conditioners, losses, MR-STFT, Adam) build.
//                          Used for syntax/host testing; never shipped.
#include "engine.h"
#include "learned_activation.h"
#include "DirectTrainableFir.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <functional>
#include <future>
#include <iterator>
#include <tuple>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstring>
#include <cstdlib>
#include <list>
#include <map>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <random>
#include <stdexcept>
#include <span>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>
#ifndef PNAM_CPUGRAD_NO_GRAPH
#include <Eigen/Dense>
#endif

#if defined(_WIN32)
#define PNAM_HIDDEN
#else
#define PNAM_HIDDEN __attribute__((visibility("hidden")))
#endif

namespace {

thread_local std::string g_error;

int fail(const std::string& message, int status = PNAM_ERR) {
    g_error = message;
    return status;
}
int invalid(const std::string& message) { return fail(message, PNAM_ERR_INVALID); }

template <typename F>
int guard(F&& body) noexcept {
    try {
        g_error.clear();
        return body();
    } catch (const std::invalid_argument& e) {
        return invalid(e.what());
    } catch (const std::exception& e) {
        return fail(e.what());
    } catch (...) {
        return fail("unknown native failure");
    }
}

bool isFinite(float v) { return std::isfinite(v); }
bool isFinite(double v) { return std::isfinite(v); }

void require(bool ok, const char* message) {
    if (!ok) throw std::invalid_argument(message);
}

// ---- Waveform/level output gradient for one window ------------------------
// Adds coeffs[6] * (waveform + level) gradient into dOut (frames), given
// pred/target. The MR-STFT term (coeffs[3]) is handled separately.
void waveform_gradient(const float* pred, const float* target, size_t frames,
                       const float* coeffs, float* dOut) {
    const double whole = coeffs[6];
    const float c0 = float(coeffs[0] * whole);
    const float c1 = float(coeffs[1] * whole);
    const float pre = coeffs[2];
    for (size_t i = 0; i < frames; i++) {
        const float e = pred[i] - target[i];
        float g = c0 * e;
        if (c1 != 0.f) {
            // h[i] = e[i] - pre*e[i-1]; dOut += c1 * (h[i] - pre*h[i+1])
            float h = e - (i ? pre * (pred[i - 1] - target[i - 1]) : 0.f);
            // Pre-emphasis has frames-1 samples: h[0] is not in the loss.
            float term = i ? h : 0.f;
            if (i + 1 < frames) {
                const float eNext = pred[i + 1] - target[i + 1];
                term -= pre * (eNext - pre * e);
            }
            g += c1 * term;
        }
        dOut[i] += g;
    }
    if (coeffs[4] != 0.f) {
        // RMS level: huber-clipped dB error, as fast_cpu_loss.waveform_gradient.
        double predPower = 0;
        for (size_t i = 0; i < frames; i++) predPower += double(pred[i]) * pred[i];
        predPower = predPower / double(frames) + 1e-14;
        const double targetPower = std::pow(10.0, double(coeffs[5]) / 10.0);
        const double errorDb = 10.0 * (std::log10(predPower) - std::log10(targetPower));
        const double huber = std::clamp(errorDb / 3.0, -1.0, 1.0);
        const double factor = double(coeffs[4]) * whole * huber / predPower;
        for (size_t i = 0; i < frames; i++) dOut[i] += float(factor * pred[i]);
    }
}

bool coeffs_valid(const float* coeffs, int batch) {
    for (int i = 0; i < batch * PNAM_COEFFS; i++)
        if (!isFinite(coeffs[i])) return false;
    return true;
}

// Homogeneous in the fields gpugrad's waveform/MR-STFT dispatches take as
// scalars ([5] target level may differ: the level term is host-computed).
bool coeffs_homogeneous(const float* coeffs, int batch) {
    for (int w = 1; w < batch; w++)
        for (int f : {0, 1, 2, 3, 4, 6})
            if (coeffs[w * PNAM_COEFFS + f] != coeffs[f]) return false;
    return true;
}

size_t scheduled_count(const uint32_t* positions,size_t capacity) {
    size_t count=0;
    while(count<capacity && positions[count]!=UINT32_MAX)++count;
    require(count>0,"empty native scheduled batch");
    for(size_t i=count;i<capacity;++i)require(positions[i]==UINT32_MAX,"invalid native short batch padding");
    return count;
}
void native_batch_coefficients(const float* base,float* coeffs,size_t count,size_t capacity,
        size_t frames,int dynamicLoss,double floorDbfs,double levelWeight,
        const float* targets,const uint32_t* positions) {
    for(size_t i=0;i<count;++i){
        auto* co=coeffs+i*PNAM_COEFFS;
        std::copy_n(base,PNAM_COEFFS,co);
        co[0]*=float(double(capacity)/count);co[1]*=float(double(capacity)/count);
    }
    if(!dynamicLoss)return;
    require(targets && positions,"dynamic loss requires capture target");
    const double threshold=std::pow(10.,floorDbfs/10.)*frames;
    std::vector<double> power(count,0.);
    size_t eligible=0;
    for(size_t i=0;i<count;++i){
        const auto* y=targets+positions[i];
        for(size_t j=0;j<frames;++j)power[i]+=double(y[j])*y[j];
        if(power[i]+(dynamicLoss==PNAM_LOSS_DUAL_FILE_ESR_LEVEL?1e-14*frames:0.)>=threshold)++eligible;
    }
    const double divisor=double(std::max(size_t(1),eligible));
    for(size_t i=0;i<count;++i){
        auto* co=coeffs+i*PNAM_COEFFS;
        if(dynamicLoss==PNAM_LOSS_SEGMENT_ESR)
            co[0]=power[i]>=threshold?float(2./(power[i]+1e-12)/divisor):0.f;
        else{
            co[4]=power[i]+1e-14*frames>=threshold?float(levelWeight*20./(3.*std::log(10.)*frames*divisor)):0.f;
            co[5]=float(10.*std::log10(power[i]/frames+2e-14));
        }
    }
}

size_t count_nonfinite(const float* v, size_t n) {
    size_t bad = 0;
    for (size_t i = 0; i < n; i++) bad += !isFinite(v[i]);
    return bad;
}

}  // namespace

extern "C" {

PNAM_PUBLIC const char* pnam_cpugrad_version(void) {
#if defined(PNAM_CPUGRAD_NO_GRAPH)
    return "paranam-cpugrad 1 (host-only build, no cpugrad graph)";
#elif defined(PNAM_CPUGRAD_NO_GPU)
    return "paranam-cpugrad 1 (CPU graph, no gpugrad/Vulkan)";
#elif defined(PARANAM_CPUGRAD_PIN)
    return "paranam-cpugrad 1 (cpugrad CPU graph + gpugrad GPU, "
           "cpugrad/pnam@" PARANAM_CPUGRAD_PIN ")";
#else
    return "paranam-cpugrad 1 (cpugrad CPU graph + gpugrad GPU)";
#endif
}

PNAM_PUBLIC int pnam_cpugrad_has_gpu(void) {
#if defined(PNAM_CPUGRAD_NO_GPU) || defined(PNAM_CPUGRAD_NO_GRAPH)
    return 0;
#else
    return 1;
#endif
}

PNAM_PUBLIC const char* pnam_last_error(void) { return g_error.c_str(); }

PNAM_PUBLIC uint32_t pnam_capabilities(void) {
    uint32_t caps = 8 | 16;  // conditioner + trainable IR (host pieces)
#ifndef PNAM_CPUGRAD_NO_GRAPH
    caps |= 1;
#endif
#ifndef PNAM_CPUGRAD_NO_GPU
    caps |= 2 | 4 | 32 | 64 | 128;  // GPU MR-STFT and fixed-order packed/FP16 training
#endif
    return caps;
}

PNAM_PUBLIC double pnam_grad_norm_sq(const float* g, size_t n, size_t* nonfinite_count) {
    double total = 0;
    size_t bad = 0;
    for (size_t i = 0; i < n; i++) {
        bad += !isFinite(g[i]);
        total += double(g[i]) * g[i];
    }
    if (nonfinite_count) *nonfinite_count = bad;
    return total;
}

PNAM_PUBLIC double pnam_clip_scale(double norm_sq, double clip_val) {
    if (!(clip_val > 0) || !isFinite(norm_sq)) return 1.0;
    return std::min(1.0, clip_val / (std::sqrt(norm_sq) + 1e-6));
}

// Adam/AdamW, same float operations as native/fast_cpu/adam.cpp (which
// mirrors optimize() in fast_cpu_training.py bit for bit). No FMA
// contraction: CMake must compile this file's adam loop with
// -ffp-contract=off / /fp:precise, as it does for adam.cpp.
PNAM_PUBLIC void adam_update(float* w, const float* g, float* m, float* v, size_t n,
                             double scale, int wide, int mode, float decay, float shrink,
                             float step_size, float bias2) {
    for (size_t i = 0; i < n; i++) {
        float wi = w[i];
        if (mode == 2) wi = wi * shrink;
        float mi = m[i] * 0.9f, vi = v[i] * 0.999f;
        if (wide) {
            double gi = double(g[i]) * scale;
            if (mode == 1) gi = gi + double(decay * wi);
            mi = float(double(mi) + 0.1 * gi);
            vi = float(double(vi) + (0.001 * gi) * gi);
        } else {
            float gi = g[i] * float(scale);
            if (mode == 1) gi = gi + decay * wi;
            mi = mi + 0.1f * gi;
            vi = vi + (0.001f * gi) * gi;
        }
        m[i] = mi;
        v[i] = vi;
        w[i] = wi - (step_size * mi) / (std::sqrt(vi / bias2) + 1e-8f);
    }
}


PNAM_PUBLIC int pnam_adam_grouped(float* const* weights, const float* const* grads,
        float* const* moments, float* const* variances, const size_t* sizes,
        const double* rates, size_t groups, size_t step, double decay,
        double clip, int use_clip, int wide_when_clipped, int adamw, int validate) {
    return guard([&]() -> int {
        require(weights && grads && moments && variances && sizes && rates && groups && step &&
                isFinite(decay) && (!use_clip || isFinite(clip)), "invalid grouped Adam arguments");
        double norm = 0.;
        size_t bad = 0;
        for (size_t i = 0; i < groups; ++i) {
            require(weights[i] && grads[i] && moments[i] && variances[i] && sizes[i] && isFinite(rates[i]),
                    "invalid grouped Adam operand");
            if (use_clip || validate) {
                size_t groupBad = 0;
                norm += pnam_grad_norm_sq(grads[i],sizes[i],&groupBad);
                bad += groupBad;
            }
        }
        if (validate && bad) return fail("non-finite gradient", PNAM_ERR_NONFINITE);
        // Match the existing host update: clipping is applied before
        // coupled weight decay, while AdamW shrinks weights independently.
        const double scale = use_clip ? std::min(1.,clip/(std::sqrt(norm)+1e-6)) : 1.;
        const float bias2 = float(1.-std::pow(.999,double(step)));
        const double bias1 = 1.-std::pow(.9,double(step));
        const int mode = adamw ? 2 : decay != 0. ? 1 : 0;
        for (size_t i = 0; i < groups; ++i)
            adam_update(weights[i], grads[i], moments[i], variances[i], sizes[i],
                scale, wide_when_clipped && scale < 1., mode, float(decay),
                float(1.-rates[i]*decay), float(rates[i]/bias1), bias2);
        return PNAM_OK;
    });
}

// Fast conventional CPU Adam: one call for all parameter groups, a global
// double norm and vectorized float32 updates (the scalar/NumPy path remains).
PNAM_PUBLIC int pnam_adam_eigen(float* const* weights, const float* const* grads,
        float* const* moments, float* const* variances, const size_t* sizes,
        const double* rates, size_t groups, size_t step, double decay, double clip) {
#ifndef PNAM_CPUGRAD_NO_GRAPH
    return guard([&] {
        require(weights && grads && moments && variances && sizes && rates && groups && step, "invalid native Adam arguments");
        using Vec = Eigen::Map<Eigen::VectorXf>;
        using CVec = Eigen::Map<const Eigen::VectorXf>;
        double norm = 0.;
        for (size_t i = 0; i < groups; ++i) {
            require(weights[i] && grads[i] && moments[i] && variances[i] && sizes[i], "invalid native Adam group");
            norm += CVec(grads[i], Eigen::Index(sizes[i])).cast<double>().squaredNorm();
        }
        if (!std::isfinite(norm)) return PNAM_ERR_NONFINITE;
        const float factor = float(clip > 0. ? std::min(1., clip/(std::sqrt(norm)+1e-6)) : 1.);
        const float bias2 = float(1.-std::pow(.999, double(step)));
        const double bias1 = 1.-std::pow(.9, double(step));
        Eigen::VectorXf value;
        for (size_t i = 0; i < groups; ++i) {
            const Eigen::Index n = Eigen::Index(sizes[i]);
            Vec w(weights[i], n), m(moments[i], n), v(variances[i], n);
            value = CVec(grads[i], n) * factor;
            if (decay != 0.) value += float(decay) * w;
            m = .9f*m + .1f*value;
            v = (.999f*v.array() + .001f*value.array().square()).matrix();
            w.array() -= float(rates[i]/bias1)*m.array()/((v.array()/bias2).sqrt()+1e-8f);
        }
        return PNAM_OK;
    });
#else
    (void)weights; (void)grads; (void)moments; (void)variances; (void)sizes; (void)rates; (void)groups; (void)step; (void)decay; (void)clip;
    return fail("Eigen host path unavailable");
#endif
}

PNAM_PUBLIC int pnam_waveform_coefficients(const float* targets, int batch, int frames,
                                           const PnamLossSettings* settings,
                                           const double* energies,
                                           const uint8_t* synthetic, float* coeffs) {
    return guard([&]() -> int {
        require(targets && settings && coeffs && batch > 0 && frames > 0,
                "pnam_waveform_coefficients: invalid argument");
        require(settings->mode >= PNAM_LOSS_MSE && settings->mode <= PNAM_LOSS_DUAL_FILE_ESR_LEVEL,
                "pnam_waveform_coefficients: unknown waveform loss mode");
        const bool dual = settings->mode >= PNAM_LOSS_DUAL_FILE_ESR;
        require(!dual || energies, "dual-file ESR coefficients need per-window energies");
        std::fill_n(coeffs, size_t(batch) * PNAM_COEFFS, 0.f);
        for (int w = 0; w < batch; w++) coeffs[w * PNAM_COEFFS + 6] = 1.f;

        auto isSynthetic = [&](int w) { return synthetic && synthetic[w]; };
        if (settings->mode == PNAM_LOSS_SEGMENT_ESR) {
            std::vector<double> power(batch);
            int eligible = 0;
            const double floorPower = double(frames) * std::pow(10.0, settings->segment_esr_min_rms_db / 10.0);
            for (int w = 0; w < batch; w++) {
                double p = 0;
                const float* t = targets + size_t(w) * frames;
                for (int i = 0; i < frames; i++) p += double(t[i]) * t[i];
                power[w] = p;
                eligible += !isSynthetic(w) && p >= floorPower;
            }
            require(eligible > 0, "segment ESR: no window above the RMS floor");
            for (int w = 0; w < batch; w++) {
                float& c0 = coeffs[w * PNAM_COEFFS];
                if (isSynthetic(w)) c0 = float(2.0 / (double(batch) * frames));
                else if (power[w] >= floorPower)
                    c0 = float(2.0 / (power[w] + 1e-12) / eligible);
            }
            return PNAM_OK;
        }
        // Level eligibility spans the batch, as in waveform_coefficients.
        int levelEligible = 0;
        std::vector<double> meanPower(batch, 0);
        if (settings->mode == PNAM_LOSS_DUAL_FILE_ESR_LEVEL) {
            const double floorMean = std::pow(10.0, settings->rms_level_min_rms_dbfs / 10.0);
            for (int w = 0; w < batch; w++) {
                double p = 0;
                const float* t = targets + size_t(w) * frames;
                for (int i = 0; i < frames; i++) p += double(t[i]) * t[i];
                meanPower[w] = p / frames;
                levelEligible += !isSynthetic(w) && meanPower[w] >= floorMean;
            }
        }
        for (int w = 0; w < batch; w++) {
            float* c = coeffs + w * PNAM_COEFFS;
            if (isSynthetic(w) || settings->mode == PNAM_LOSS_MSE) {
                const double scale = (isSynthetic(w) && settings->mode != PNAM_LOSS_MSE)
                                         ? 1.0 : settings->waveform_scale;
                c[0] = float(2.0 * scale / (double(batch) * frames));
                continue;
            }
            const double scale = settings->waveform_scale * settings->dual_waveform_scale;
            const double raw = energies[2 * w], emph = energies[2 * w + 1];
            require(raw > 0 && emph > 0 && isFinite(raw) && isFinite(emph),
                    "dual-file ESR energies must be positive and finite");
            c[0] = float(2.0 * settings->dual_raw_weight * scale / (raw * double(batch) * frames));
            c[1] = float(2.0 * scale / (emph * double(batch) * (frames - 1)));
            c[2] = float(settings->dual_pre_emphasis);
            if (settings->mode == PNAM_LOSS_DUAL_FILE_ESR_LEVEL && levelEligible > 0) {
                const double floorMean = std::pow(10.0, settings->rms_level_min_rms_dbfs / 10.0);
                c[5] = float(10.0 * std::log10(meanPower[w] + 1e-14));
                if (meanPower[w] >= floorMean)
                    c[4] = float(settings->rms_level_weight * 20.0 /
                                 (3.0 * std::log(10.0) * frames * levelEligible));
            }
        }
        return PNAM_OK;
    });
}

PNAM_PUBLIC int pnam_capture_loss_scales(const float* target, int frames,
                                         int rms_normalization, double rms_exponent,
                                         int snr_weighted, double noise_power,
                                         int synthetic, int synthetic_mute_reference_rms,
                                         double* out) {
    return guard([&]() -> int {
        require(target && out && frames > 0, "pnam_capture_loss_scales: invalid argument");
        double total = 0;
        for (int i = 0; i < frames; i++) total += double(target[i]) * target[i];
        total /= frames;
        const double reference = std::pow(10.0, -18.0 / 10.0);
        if (synthetic && synthetic_mute_reference_rms) total = reference;
        require(isFinite(total), "capture loss scales: non-finite target power");
        double rms = 1.0;
        if (rms_normalization)
            rms = std::pow(reference / std::max(total, std::pow(10.0, -58.0 / 10.0)),
                           rms_exponent / 2.0);
        double reliability = 1.0;
        if (snr_weighted && !synthetic && noise_power >= 0) {
            require(isFinite(noise_power), "capture loss scales: invalid noise power");
            reliability = total > 0 ? std::max(0.0, 1.0 - noise_power / total)
                                    : (noise_power > 0 ? 0.0 : 1.0);
        }
        out[0] = rms * std::max(0.1, reliability);
        out[1] = std::max(0.2, std::sqrt(reliability));
        return PNAM_OK;
    });
}

}  // extern "C"

// ---------------------------------------------------------------------------
// Conditioners: MLP + HyperA2 delta targets / FiLM gamma-beta modulation.
// Retain the scalar deterministic path. The optional native host path uses
// the same FP32 Eigen operations as Bolt for the hypernetwork.
// ---------------------------------------------------------------------------
namespace {

// Wire-compatible conditioner activation codes: nonnegative values are the
// historical LeakyReLU slope; -1..-8 fixed, -9..-14 learned activations. 
inline bool validConditionerActivation(float code) {
    return std::isfinite(code) && (code >= 0 || (code >= -14 && std::floor(code) == code));
}
inline std::pair<float,float> conditionerActivation(float x, float code) {
    if (code >= 0) return {x > 0 ? x : code*x, x > 0 ? 1.f : code};
    const auto sigmoid = [](float t) { const float e = std::exp(-std::abs(t)); return t >= 0 ? 1.f/(1.f+e) : e/(1.f+e); };
    const auto softplus = [](float t) { return std::max(t,0.f)+std::log1p(std::exp(-std::abs(t))); };
    switch (int(code)) {
    case -1: { float s=sigmoid(x); return {x*s,s+x*s*(1-s)}; }
    case -2: return {softplus(x),sigmoid(x)};
    case -3: { float t=std::tanh(.7978845608028654f*(x+.044715f*x*x*x)); return {.5f*x*(1+t),.5f*(1+t+x*(1-t*t)*.7978845608028654f*(1+3*.044715f*x*x))}; }
    case -4: { float t=std::tanh(x); return {t,1-t*t}; }
    case -5: {
        constexpr float a=2.45550750702956f,b=.893229853513558f,c=.821226666969744f,e=2.44506634652299f,f=.814642734961073f;
        const float ax=std::abs(x),x2=x*x,p=a+a*ax+(b+c*ax)*x2,g=ax+f*x2,d=e+(e+x2)*g;
        const float dn=a+2*a*ax+3*b*x2+4*c*x2*ax,xdd=2*x2*g+(e+x2)*(ax+2*f*x2);
        return {x*p/d,(dn*d-p*xdd)/(d*d)};
    }
    case -6: { float t=std::tanh(softplus(x)); return {x*t,t+x*(1-t*t)*sigmoid(x)}; }
    case -7: return x>0 ? std::pair<float,float>{x,1.f} : std::pair<float,float>{std::expm1(x),std::exp(x)};
    case -8: return {std::sin(x),std::cos(x)};
    default: return {0.f,0.f}; // invalid codes rejected at creation
    }
}

struct Mlp {
#ifndef PNAM_CPUGRAD_NO_GRAPH
    using Mat = Eigen::Map<Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>;
    using CMat = Eigen::Map<const Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>;
    using Vec = Eigen::Map<Eigen::VectorXf>;
    using CVec = Eigen::Map<const Eigen::VectorXf>;
#endif
    bool eigen = false;
    std::vector<int> widths;  // empty = no conditioner (static branch)
    float slope = 0.f;
    size_t paramOffset = 0;   // first W inside the flat parameter vector

    size_t paramCount() const {
        size_t n = 0;
        for (size_t l = 0; l + 1 < widths.size(); l++)
            n += size_t(widths[l + 1]) * widths[l] + widths[l + 1]
                + (l+2<widths.size()?pnam_learned::count(slope):0);
        return n;
    }
    int inputCount() const { return widths.empty() ? 0 : widths.front(); }
    int outputCount() const { return widths.empty() ? 0 : widths.back(); }

    // inputs[l] caches layer l's input (post-activation of l-1) for backward.
    void forward(const float* params, const float* controls,
                 std::vector<std::vector<float>>& inputs, float* out) const {
        const size_t layers = widths.size() - 1;
        inputs.assign(3*layers, {});
        std::vector<float> x(controls, controls + widths[0]);
        size_t pos = paramOffset;
        for (size_t l = 0; l < layers; l++) {
            inputs[l] = x;
            const int in = widths[l], outN = widths[l + 1];
            const float* w = params + pos;
            const float* b = w + size_t(outN) * in;
            pos += size_t(outN) * in + outN;
            std::vector<float> y(outN);
            #ifndef PNAM_CPUGRAD_NO_GRAPH
            if (eigen) {
                Vec output(y.data(), outN);
                output.noalias() = CMat(w, outN, in) * CVec(x.data(), in);
                output += CVec(b, outN);
            } else
            #endif
            for (int o = 0; o < outN; o++) {
                double acc = b[o];
                const float* row = w + size_t(o) * in;
                for (int i = 0; i < in; i++) acc += double(row[i]) * x[i];
                y[o] = float(acc);
            }
            if (l + 1 < layers) {
                if (const int n=pnam_learned::count(slope); n) {
                    auto& deriv=inputs[layers+l];
                    auto& dp=inputs[2*layers+l];
                    deriv.resize(outN); dp.resize(size_t(outN)*n);
                    for(int i=0;i<outN;++i) {
                        auto r=pnam_learned::evaluate(y[i],slope,params+pos);
                        y[i]=r.value; deriv[i]=r.dx;
                        std::copy_n(r.dp,n,dp.data()+size_t(i)*n);
                    }
                    pos+=n;
                } else if (slope >= 0) {
                    for (float& v : y) v = v > 0 ? v : slope * v;
                } else {
                    auto& deriv = inputs[layers+l];
                    deriv.resize(outN);
                    for (int i=0;i<outN;++i) {
                        auto [value,gradient]=conditionerActivation(y[i],slope);
                        y[i]=value; deriv[i]=gradient;
                    }
                }
            }
            x = std::move(y);
        }
        std::copy(x.begin(), x.end(), out);
    }

    // Accumulates into gradParams (already zeroed by the caller).
    void backward(const float* params, const std::vector<std::vector<float>>& inputs,
                  const float* gradOut, float* gradParams) const {
        const size_t layers = widths.size() - 1;
        std::vector<float> g(gradOut, gradOut + widths.back());
        // Parameter offsets per layer, walked backwards.
        std::vector<size_t> offsets(layers);
        size_t pos = paramOffset;
        for (size_t l = 0; l < layers; l++) {
            offsets[l] = pos;
            pos += size_t(widths[l + 1]) * widths[l] + widths[l + 1]
                + (l+1<layers?pnam_learned::count(slope):0);
        }
        for (size_t li = layers; li-- > 0;) {
            const int in = widths[li], outN = widths[li + 1];
            const float* w = params + offsets[li];
            float* dw = gradParams + offsets[li];
            float* db = dw + size_t(outN) * in;
            const std::vector<float>& x = inputs[li];
            #ifndef PNAM_CPUGRAD_NO_GRAPH
            if (eigen) {
                Mat(dw, outN, in).noalias() += CVec(g.data(), outN) * CVec(x.data(), in).transpose();
                Vec(db, outN) += CVec(g.data(), outN);
            } else
            #endif
            for (int o = 0; o < outN; o++) {
                db[o] += g[o];
                float* row = dw + size_t(o) * in;
                for (int i = 0; i < in; i++) row[i] += g[o] * x[i];
            }
            if (li == 0) break;
            std::vector<float> prev(in, 0.f);
            #ifndef PNAM_CPUGRAD_NO_GRAPH
            if (eigen) { Vec back(prev.data(), in); back.noalias() = CMat(w, outN, in).transpose() * CVec(g.data(), outN); }
            else
            #endif
            for (int o = 0; o < outN; o++) {
                const float* row = w + size_t(o) * in;
                for (int i = 0; i < in; i++) prev[i] += row[i] * g[o];
            }
            // x is the previous layer's output: same sign as its input when
            // slope > 0; with slope 0, x == 0 exactly where it was clamped.
            if (const int n=pnam_learned::count(slope); n) {
                float* dp=gradParams+offsets[li]-n;
                const auto& d=inputs[2*layers+li-1];
                for(int i=0;i<in;++i) for(int j=0;j<n;++j)
                    dp[j]+=prev[i]*d[size_t(i)*n+j];
            }
            for (int i = 0; i < in; i++)
                prev[i] *= slope >= 0 ? (x[i] > 0 ? 1.f : slope) : inputs[layers + li - 1][i];
            g = std::move(prev);
        }
    }
};

void check_widths(const int* widths, int numWidths, bool allowStatic) {
    require(numWidths >= (allowStatic ? 0 : 2), "conditioner needs at least input/output widths");
    require(numWidths == 0 || widths, "conditioner widths missing");
    for (int i = 0; i < numWidths; i++)
        require(widths[i] > 0 && widths[i] <= 1 << 20, "conditioner width out of range");
}

}  // namespace

struct PNAM_HIDDEN PnamHyper {
    int count = 0;
    Mlp mlp;
    std::vector<float> anchor;
    std::vector<PnamHyperTarget> targets;
    // Per-row forward cache.
    struct Row {
        std::vector<std::vector<float>> inputs;
        std::vector<float> delta, anchored;
    };
    std::vector<Row> rows;
    const float* lastParams = nullptr;

    size_t paramCount() const { return size_t(count) + mlp.paramCount(); }

    void forwardRow(const float* params, const float* controls, Row& row, float* weights) {
        std::copy_n(params, count, weights);
        if (mlp.widths.empty()) return;
        row.delta.assign(mlp.outputCount(), 0.f);
        mlp.forward(params, controls, row.inputs, row.delta.data());
        row.anchored.resize(row.delta.size());
        for (size_t i = 0; i < row.delta.size(); i++)
            row.anchored[i] = row.delta[i] + anchor[i];
        size_t pos = 0;
        for (const auto& t : targets) {
            if (t.mode == 0) {
                for (int i = 0; i < t.count; i++) weights[t.offset + i] += row.delta[pos + i];
                pos += t.count;
            } else {
                const float* u = row.anchored.data() + pos;
                const float* v = u + size_t(t.out) * t.rank;
                #ifndef PNAM_CPUGRAD_NO_GRAPH
                if (mlp.eigen) {
                    Mlp::Mat(weights + t.offset, t.out, t.rest).noalias() +=
                        Mlp::CMat(u, t.out, t.rank) * Mlp::CMat(v, t.rank, t.rest);
                } else
                #endif
                for (int o = 0; o < t.out; o++)
                    for (int r = 0; r < t.rest; r++) {
                        double acc = 0;
                        for (int k = 0; k < t.rank; k++)
                            acc += double(u[size_t(o) * t.rank + k]) * v[size_t(k) * t.rest + r];
                        weights[t.offset + size_t(o) * t.rest + r] += float(acc);
                    }
                pos += size_t(t.rank) * (t.out + t.rest);
            }
        }
    }

    void backwardRow(const float* params, const Row& row, const float* gradWeights,
                     float* gradParams) {
        for (int i = 0; i < count; i++) gradParams[i] += gradWeights[i];
        if (mlp.widths.empty()) return;
        std::vector<float> d(row.delta.size(), 0.f);
        size_t pos = 0;
        for (const auto& t : targets) {
            const float* g = gradWeights + t.offset;
            if (t.mode == 0) {
                for (int i = 0; i < t.count; i++) d[pos + i] = g[i];
                pos += t.count;
            } else {
                const float* u = row.anchored.data() + pos;
                const float* v = u + size_t(t.out) * t.rank;
                float* du = d.data() + pos;
                float* dv = du + size_t(t.out) * t.rank;
                #ifndef PNAM_CPUGRAD_NO_GRAPH
                if (mlp.eigen) {
                    const Mlp::CMat G(g, t.out, t.rest);
                    Mlp::Mat(du, t.out, t.rank).noalias() = G * Mlp::CMat(v, t.rank, t.rest).transpose();
                    Mlp::Mat(dv, t.rank, t.rest).noalias() = Mlp::CMat(u, t.out, t.rank).transpose() * G;
                } else
                #endif
                {
                for (int o = 0; o < t.out; o++)
                    for (int k = 0; k < t.rank; k++) {
                        double acc = 0;
                        for (int r = 0; r < t.rest; r++)
                            acc += double(g[size_t(o) * t.rest + r]) * v[size_t(k) * t.rest + r];
                        du[size_t(o) * t.rank + k] = float(acc);
                    }
                for (int k = 0; k < t.rank; k++)
                    for (int r = 0; r < t.rest; r++) {
                        double acc = 0;
                        for (int o = 0; o < t.out; o++)
                            acc += double(u[size_t(o) * t.rank + k]) * g[size_t(o) * t.rest + r];
                        dv[size_t(k) * t.rest + r] = float(acc);
                    }
                }
                pos += size_t(t.rank) * (t.out + t.rest);
            }
        }
        mlp.backward(params, row.inputs, d.data(), gradParams);
    }
};

struct PNAM_HIDDEN PnamFilm {
    int fullCount = 0, liteCount = 0;
    std::vector<int> liteIndex;
    Mlp mlp;
    std::vector<int> gammaIndex, gammaSlot, betaIndex, betaSlot;
    struct Row {
        std::vector<std::vector<float>> inputs;
        std::vector<float> coeff;
    };
    std::vector<Row> rows;
    const float* lastParams = nullptr;

    size_t paramCount() const { return size_t(fullCount) + mlp.paramCount(); }

    void forwardRow(const float* params, const float* controls, Row& row,
                    float* lite, float* full) {
        row.coeff.assign(mlp.outputCount(), 0.f);
        mlp.forward(params, controls, row.inputs, row.coeff.data());
        std::vector<float> w(params, params + fullCount);
        for (size_t i = 0; i < gammaIndex.size(); i++)
            w[gammaIndex[i]] *= 1.f + row.coeff[gammaSlot[i]];
        for (size_t i = 0; i < betaIndex.size(); i++)
            w[betaIndex[i]] += row.coeff[betaSlot[i]];
        if (full) std::copy(w.begin(), w.end(), full);
        if (lite)
            for (int i = 0; i < liteCount; i++) lite[i] = w[liteIndex[i]];
    }

    void backwardRow(const float* params, const Row& row, const float* gradLite,
                     const float* gradFull, float* gradParams) {
        std::vector<float> g(fullCount, 0.f);
        if (gradFull) std::copy_n(gradFull, fullCount, g.begin());
        if (gradLite)
            for (int i = 0; i < liteCount; i++) g[liteIndex[i]] += gradLite[i];
        std::vector<float> coeffGrad(row.coeff.size(), 0.f);
        std::vector<float> baseGrad = g;
        for (size_t i = 0; i < gammaIndex.size(); i++) {
            coeffGrad[gammaSlot[i]] += g[gammaIndex[i]] * params[gammaIndex[i]];
            baseGrad[gammaIndex[i]] *= 1.f + row.coeff[gammaSlot[i]];
        }
        for (size_t i = 0; i < betaIndex.size(); i++)
            coeffGrad[betaSlot[i]] += g[betaIndex[i]];
        for (int i = 0; i < fullCount; i++) gradParams[i] += baseGrad[i];
        mlp.backward(params, row.inputs, coeffGrad.data(), gradParams);
    }
};

extern "C" {

PNAM_PUBLIC PnamHyper* pnam_hyper_create(int count, const int* widths, int num_widths,
                                         float slope, const float* anchor,
                                         const PnamHyperTarget* targets, int num_targets) {
    try {
        g_error.clear();
        require(count > 0, "hyper: count must be positive");
        check_widths(widths, num_widths, true);
        require(validConditionerActivation(slope), "hyper: invalid conditioner activation code");
        auto h = std::make_unique<PnamHyper>();
        h->count = count;
        if (num_widths > 0) h->mlp.widths.assign(widths, widths + num_widths);
        h->mlp.slope = slope;
        h->mlp.paramOffset = size_t(count);
        if (num_widths == 0) {
            require(num_targets == 0, "hyper: static branch takes no targets");
            return h.release();
        }
        require(anchor, "hyper: anchor missing");
        h->anchor.assign(anchor, anchor + h->mlp.outputCount());
        require(num_targets > 0 && targets, "hyper: targets missing");
        h->targets.assign(targets, targets + num_targets);
        std::vector<char> covered(count, 0);
        size_t pos = 0;
        for (const auto& t : h->targets) {
            require(t.mode == 0 || t.mode == 1, "hyper: target mode must be 0 (full) or 1 (low-rank)");
            require(t.offset >= 0 && t.count > 0 && t.offset + t.count <= count,
                    "hyper: target outside the weight vector");
            for (int i = 0; i < t.count; i++) {
                require(!covered[t.offset + i], "hyper: targets overlap");
                covered[t.offset + i] = 1;
            }
            if (t.mode == 0) {
                pos += t.count;
            } else {
                require(t.out > 0 && t.rank > 0 && t.rest > 0 && t.out * t.rest == t.count,
                        "hyper: low-rank target shape mismatch");
                pos += size_t(t.rank) * (t.out + t.rest);
            }
        }
        require(pos == size_t(h->mlp.outputCount()),
                "hyper: targets do not cover the conditioner output");
        return h.release();
    } catch (const std::exception& e) {
        g_error = e.what();
        return nullptr;
    }
}
PNAM_PUBLIC int pnam_hyper_enable_eigen(PnamHyper* h) {
#ifndef PNAM_CPUGRAD_NO_GRAPH
    return guard([&] { require(h, "invalid HyperA2 host session"); h->mlp.eigen = true; return PNAM_OK; });
#else
    (void)h;
    return fail("Eigen host path unavailable");
#endif
}
PNAM_PUBLIC void pnam_hyper_destroy(PnamHyper* h) { delete h; }
PNAM_PUBLIC size_t pnam_hyper_param_count(PnamHyper* h) { return h ? h->paramCount() : 0; }
PNAM_PUBLIC size_t pnam_hyper_output_count(PnamHyper* h) {
    return h ? size_t(h->mlp.outputCount()) : 0;
}
PNAM_PUBLIC int pnam_hyper_forward_batch(PnamHyper* h, const float* params,
                                         const float* controls, int batch, float* weights) {
    return guard([&]() -> int {
        require(h && params && weights && batch > 0, "hyper forward: invalid argument");
        require(h->mlp.widths.empty() || controls, "hyper forward: controls missing");
        h->rows.assign(batch, {});
        h->lastParams = params;
        for (int w = 0; w < batch; w++)
            h->forwardRow(params, controls ? controls + size_t(w) * h->mlp.inputCount() : nullptr,
                          h->rows[w], weights + size_t(w) * h->count);
        return PNAM_OK;
    });
}
PNAM_PUBLIC int pnam_hyper_forward(PnamHyper* h, const float* params,
                                   const float* controls, float* weights) {
    return pnam_hyper_forward_batch(h, params, controls, 1, weights);
}
PNAM_PUBLIC int pnam_hyper_backward_batch(PnamHyper* h, const float* grad_weights, int batch,
                                          float* grad_params) {
    return guard([&]() -> int {
        require(h && grad_weights && grad_params && batch > 0, "hyper backward: invalid argument");
        require(int(h->rows.size()) == batch && h->lastParams,
                "hyper backward: no matching forward");
        std::fill_n(grad_params, h->paramCount(), 0.f);
        for (int w = 0; w < batch; w++)
            h->backwardRow(h->lastParams, h->rows[w], grad_weights + size_t(w) * h->count,
                           grad_params);
        return PNAM_OK;
    });
}
PNAM_PUBLIC int pnam_hyper_backward(PnamHyper* h, const float* grad_weights, float* grad_params) {
    return pnam_hyper_backward_batch(h, grad_weights, 1, grad_params);
}

PNAM_PUBLIC PnamFilm* pnam_film_create(int full_count, int lite_count, const int* lite_index,
                                       const int* widths, int num_widths, float slope,
                                       const int* gamma_index, const int* gamma_slot, int num_gamma,
                                       const int* beta_index, const int* beta_slot, int num_beta) {
    try {
        g_error.clear();
        require(full_count > 0 && lite_count >= 0 && lite_count <= full_count,
                "film: invalid counts");
        require(lite_count == 0 || lite_index, "film: lite index missing");
        check_widths(widths, num_widths, false);
        require(validConditionerActivation(slope), "film: invalid conditioner activation code");
        require(num_gamma >= 0 && num_beta >= 0, "film: negative modulation count");
        require((num_gamma == 0 || (gamma_index && gamma_slot)) &&
                (num_beta == 0 || (beta_index && beta_slot)), "film: modulation arrays missing");
        auto f = std::make_unique<PnamFilm>();
        f->fullCount = full_count;
        f->liteCount = lite_count;
        if (lite_count) f->liteIndex.assign(lite_index, lite_index + lite_count);
        for (int i : f->liteIndex)
            require(i >= 0 && i < full_count, "film: lite index out of range");
        f->mlp.widths.assign(widths, widths + num_widths);
        f->mlp.slope = slope;
        f->mlp.paramOffset = size_t(full_count);
        auto load = [&](const int* index, const int* slot, int n,
                        std::vector<int>& indexOut, std::vector<int>& slotOut) {
            if (n) {
                indexOut.assign(index, index + n);
                slotOut.assign(slot, slot + n);
            }
            for (int i = 0; i < n; i++) {
                require(indexOut[i] >= 0 && indexOut[i] < full_count, "film: weight index out of range");
                require(slotOut[i] >= 0 && slotOut[i] < f->mlp.outputCount(),
                        "film: coefficient slot out of range");
            }
        };
        load(gamma_index, gamma_slot, num_gamma, f->gammaIndex, f->gammaSlot);
        load(beta_index, beta_slot, num_beta, f->betaIndex, f->betaSlot);
        return f.release();
    } catch (const std::exception& e) {
        g_error = e.what();
        return nullptr;
    }
}
PNAM_PUBLIC void pnam_film_destroy(PnamFilm* f) { delete f; }
PNAM_PUBLIC size_t pnam_film_param_count(PnamFilm* f) { return f ? f->paramCount() : 0; }
PNAM_PUBLIC int pnam_film_forward_batch(PnamFilm* f, const float* params, const float* controls,
                                        int batch, float* lite_weights, float* full_weights) {
    return guard([&]() -> int {
        require(f && params && controls && batch > 0, "film forward: invalid argument");
        require(lite_weights || full_weights, "film forward: no output requested");
        f->rows.assign(batch, {});
        f->lastParams = params;
        for (int w = 0; w < batch; w++)
            f->forwardRow(params, controls + size_t(w) * f->mlp.inputCount(), f->rows[w],
                          lite_weights ? lite_weights + size_t(w) * f->liteCount : nullptr,
                          full_weights ? full_weights + size_t(w) * f->fullCount : nullptr);
        return PNAM_OK;
    });
}
PNAM_PUBLIC int pnam_film_forward(PnamFilm* f, const float* params, const float* controls,
                                  float* lite_weights, float* full_weights) {
    return pnam_film_forward_batch(f, params, controls, 1, lite_weights, full_weights);
}
PNAM_PUBLIC int pnam_film_backward_batch(PnamFilm* f, const float* grad_lite,
                                         const float* grad_full, int batch, float* grad_params) {
    return guard([&]() -> int {
        require(f && grad_params && batch > 0, "film backward: invalid argument");
        require(grad_lite || grad_full, "film backward: no gradient given");
        require(int(f->rows.size()) == batch && f->lastParams,
                "film backward: no matching forward");
        std::fill_n(grad_params, f->paramCount(), 0.f);
        for (int w = 0; w < batch; w++)
            f->backwardRow(f->lastParams, f->rows[w],
                           grad_lite ? grad_lite + size_t(w) * f->liteCount : nullptr,
                           grad_full ? grad_full + size_t(w) * f->fullCount : nullptr,
                           grad_params);
        return PNAM_OK;
    });
}
PNAM_PUBLIC int pnam_film_backward(PnamFilm* f, const float* grad_lite, const float* grad_full,
                                   float* grad_params) {
    return pnam_film_backward_batch(f, grad_lite, grad_full, 1, grad_params);
}

}  // extern "C"

// ---------------------------------------------------------------------------
// CPU MR-STFT with fast_cpu semantics (two-phase batch norms, soft floor,
// residual formulation, target-spectra cache). Own radix-2 FFT: double
// precision by default, float32 when `fast` (the PFFFT choice in fast_cpu).
// ---------------------------------------------------------------------------
namespace {

template <typename T>
void fft_inplace(std::vector<std::complex<T>>& a, bool inverse) {
    const size_t n = a.size();
    for (size_t i = 1, j = 0; i < n; i++) {
        size_t bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) std::swap(a[i], a[j]);
    }
    const double pi = 3.14159265358979323846;
    for (size_t len = 2; len <= n; len <<= 1) {
        const double angle = 2 * pi / double(len) * (inverse ? 1 : -1);
        const std::complex<double> wlen(std::cos(angle), std::sin(angle));
        for (size_t i = 0; i < n; i += len) {
            // Recur the twiddle in double even for the float32 FFT:
            // multiplying it in float drifts the phase over len/2 steps
            // (~40x the spectrum error of correctly rounded twiddles at
            // len=2048), and the MRSTFT derivative's 1/magnitude^2
            // factor amplifies that drift at the window edges.  The
            // data path stays in T; only the twiddle is rounded from
            // the double recurrence.
            std::complex<double> w(1, 0);
            for (size_t k = 0; k < len / 2; k++) {
                const std::complex<T> twiddle(T(w.real()), T(w.imag()));
                const std::complex<T> u = a[i + k];
                const std::complex<T> v = a[i + k + len / 2] * twiddle;
                a[i + k] = u + v;
                a[i + k + len / 2] = u - v;
                w *= wlen;
            }
        }
    }
    if (inverse)
        for (auto& v : a) v /= T(n);
}

// Real FFT of n samples -> bins 0..n/2 (re/im split), and its normalized
// inverse, in double or float precision.
struct RealFft {
    size_t n;
    bool fast;
    RealFft(size_t n_, bool fast_) : n(n_), fast(fast_) {}
    void forward(const float* time, float* re, float* im) const {
        if (fast) run<float>(const_cast<float*>(time), re, im, false);
        else run<double>(const_cast<float*>(time), re, im, false);
    }
    void inverse(const float* re, const float* im, float* time) const {
        if (fast) run<float>(time, const_cast<float*>(re), const_cast<float*>(im), true);
        else run<double>(time, const_cast<float*>(re), const_cast<float*>(im), true);
    }
    template <typename T>
    void run(float* time, float* re, float* im, bool inverse) const {
        std::vector<std::complex<T>> a(n);
        if (inverse) {
            for (size_t k = 0; k <= n / 2; k++) a[k] = {T(re[k]), T(im[k])};
            for (size_t k = 1; k < n / 2; k++) a[n - k] = std::conj(a[k]);
            fft_inplace(a, true);
            for (size_t i = 0; i < n; i++) time[i] = float(a[i].real());
        } else {
            for (size_t i = 0; i < n; i++) a[i] = {T(time[i]), T(0)};
            fft_inplace(a, false);
            for (size_t k = 0; k <= n / 2; k++) {
                re[k] = float(a[k].real());
                im[k] = float(a[k].imag());
            }
        }
    }
};

constexpr size_t kResolutions[3][3] = {{1024, 120, 600}, {2048, 240, 1200}, {512, 50, 240}};

struct SpectralResolution {
    size_t fft, hop, pad, count, bins;
    std::vector<float> window, scaled, padded, frame, re, im;
    std::vector<float> spectrumRe, spectrumIm, goal, centered;
    std::vector<float> goalRe, goalIm, residualDiff;
    RealFft engine;
    float floorPower = 0.f;
    bool residual = false;

    SpectralResolution(size_t samples, size_t n, size_t step, size_t length, bool fast)
        : fft(n), hop(step), pad(n / 2), count(samples / step + 1), bins(n / 2 + 1),
          window(n, 0.f), scaled(n), padded(samples + n), frame(n), re(bins), im(bins),
          spectrumRe(count * bins), spectrumIm(count * bins), goal(count * bins),
          centered(samples + n), engine(n, fast) {
        const double pi = 3.14159265358979323846;
        const size_t left = (n - length) / 2;
        for (size_t i = 0; i < length; i++)
            window[left + i] = float(.5 - .5 * std::cos(2 * pi * double(i) / double(length)));
        for (size_t i = 0; i < n; i++) scaled[i] = window[i] * float(n / 2);
    }
    void enableResidual() {
        goalRe.assign(goal.size(), 0.f);
        goalIm.assign(goal.size(), 0.f);
        residualDiff.assign(goal.size(), 0.f);
        residual = true;
    }
    void padSignal(const float* x, size_t samples) {
        std::copy_n(x, samples, padded.data() + pad);
        for (size_t i = 0; i < pad; i++) {
            padded[i] = x[pad - i];
            padded[pad + samples + i] = x[samples - 2 - i];
        }
    }
    void transform(size_t f) {
        const float* start = padded.data() + f * hop;
        for (size_t k = 0; k < fft; k++) frame[k] = start[k] * window[k];
        engine.forward(frame.data(), re.data(), im.data());
    }
    void prepareTarget(const float* target, size_t samples) {
        padSignal(target, samples);
        for (size_t f = 0; f < count; f++) {
            transform(f);
            for (size_t b = 0; b < bins; b++) {
                const size_t i = f * bins + b;
                if (residual) {
                    goalRe[i] = re[b];
                    goalIm[i] = im[b];
                    goal[i] = float(std::sqrt(std::max(double(re[b]) * re[b] + double(im[b]) * im[b], 1e-8)));
                } else {
                    goal[i] = std::max(std::sqrt(re[b] * re[b] + im[b] * im[b]), 1e-4f);
                }
            }
        }
    }
    void forward(const float* pred, const float* target, size_t samples, double* sums) {
        padSignal(pred, samples);
        if (residual) {
            for (size_t i = 0; i < samples; i++) padded[pad + i] -= target[i];
            for (size_t i = 0; i < pad; i++) {
                padded[i] = padded[2 * pad - i];
                padded[pad + samples + i] = padded[pad + samples - 2 - i];
            }
        }
        double error = 0, energy = 0;
        for (size_t f = 0; f < count; f++) {
            transform(f);
            for (size_t b = 0; b < bins; b++) {
                const size_t i = f * bins + b;
                float difference;
                if (residual) {
                    const double tr = goalRe[i], ti = goalIm[i], dr = re[b], di = im[b];
                    const double pr = tr + dr, pi = ti + di;
                    const double pe = pr * pr + pi * pi, te = tr * tr + ti * ti;
                    const double pm = std::sqrt(std::max(pe, 1e-8));
                    const double tm = std::sqrt(std::max(te, 1e-8));
                    difference = residualDiff[i] = float(
                        pe >= 1e-8 && te >= 1e-8
                            ? (2 * (tr * dr + ti * di) + dr * dr + di * di) / (pm + tm)
                            : pm - tm);
                    spectrumRe[i] = float(pr);
                    spectrumIm[i] = float(pi);
                } else {
                    spectrumRe[i] = re[b];
                    spectrumIm[i] = im[b];
                    const float magnitude = std::sqrt(std::max(re[b] * re[b] + im[b] * im[b], 1e-8f));
                    difference = magnitude - goal[i];
                }
                error += double(difference) * difference;
                energy += double(goal[i]) * goal[i];
            }
        }
        sums[0] = error;
        sums[1] = energy;
    }
    // Log-magnitude L1 sum for this window (for loss reporting).
    double logMagSum() const {
        double total = 0;
        for (size_t i = 0; i < goal.size(); i++) {
            const double p = std::max(double(spectrumRe[i]) * spectrumRe[i] +
                                          double(spectrumIm[i]) * spectrumIm[i], 1e-8);
            const double t = std::max(double(goal[i]) * goal[i], 1e-8);
            total += std::abs(std::log(std::sqrt(t + floorPower)) -
                              std::log(std::sqrt(p + floorPower)));
        }
        return total;
    }
    void backward(double norm, double goalNorm, double size, float* grad, size_t samples) {
        std::fill(centered.begin(), centered.end(), 0.f);
        const float inverseSize = float(1.0 / size);
        const float convergence = norm ? float(1.0 / (norm * goalNorm)) : 0.f;
        for (size_t f = 0; f < count; f++) {
            for (size_t b = 0; b < bins; b++) {
                const size_t i = f * bins + b;
                const float energy = spectrumRe[i] * spectrumRe[i] + spectrumIm[i] * spectrumIm[i];
                const float magnitude = std::sqrt(std::max(energy, 1e-8f));
                const float difference = residual ? residualDiff[i] : magnitude - goal[i];
                float derivative = float((difference > 0) - (difference < 0)) / magnitude * inverseSize;
                if (floorPower > 0.f) {
                    const float power = magnitude * magnitude;
                    derivative *= power / (power + floorPower);
                }
                if (norm) derivative += difference * convergence;
                derivative = energy < 1e-8f ? 0.f : derivative / magnitude;
                const float pair = (b == 0 || b == bins - 1) ? 2.f : 1.f;
                re[b] = spectrumRe[i] * derivative * pair;
                im[b] = spectrumIm[i] * derivative * pair;
            }
            engine.inverse(re.data(), im.data(), frame.data());
            float* out = centered.data() + f * hop;
            for (size_t k = 0; k < fft; k++) out[k] += frame[k] * scaled[k];
        }
        for (size_t i = 0; i < samples; i++) grad[i] += centered[pad + i];
        for (size_t j = 0; j < pad; j++) {
            grad[1 + j] += centered[pad - 1 - j];
            grad[samples - pad - 1 + j] += centered[samples + 2 * pad - 1 - j];
        }
    }
};

struct SpectralCacheImpl {
    struct Entry {
        std::vector<float> samples;
        std::vector<std::vector<float>> goals, real, imag;
        bool fast = false, residual = false;
        size_t bytes() const {
            size_t n = samples.size() * sizeof(float);
            for (const auto* v : {&goals, &real, &imag})
                for (const auto& g : *v) n += g.size() * sizeof(float);
            return n;
        }
    };
    using EntryPtr = std::shared_ptr<const Entry>;
    size_t budget, used = 0, hits = 0, misses = 0;
    std::mutex mutex;
    std::list<std::pair<uint64_t, EntryPtr>> lru;
    std::unordered_map<uint64_t, std::list<std::pair<uint64_t, EntryPtr>>::iterator> lookup;
    explicit SpectralCacheImpl(size_t budget_) : budget(budget_) {}
    static uint64_t key(const float* target, size_t n, bool fast, bool residual) {
        uint64_t h = 14695981039346656037ull ^ (uint64_t(fast) | (uint64_t(residual) << 1) |
                                                (uint64_t(n) << 8));
        for (size_t i = 0; i < n; i++) {
            uint32_t bits;
            std::memcpy(&bits, target + i, sizeof(bits));
            h = (h ^ bits) * 1099511628211ull;
        }
        return h;
    }
    EntryPtr find(uint64_t hash, const float* samples, size_t n, bool fast, bool residual) {
        std::lock_guard<std::mutex> lock(mutex);
        auto it = lookup.find(hash);
        if (it != lookup.end()) {
            const auto& e = it->second->second;
            if (e->fast == fast && e->residual == residual && e->samples.size() == n &&
                !std::memcmp(e->samples.data(), samples, n * sizeof(float))) {
                hits++;
                lru.splice(lru.begin(), lru, it->second);
                return e;
            }
        }
        misses++;
        return {};
    }
    void insert(uint64_t hash, EntryPtr e) {
        std::lock_guard<std::mutex> lock(mutex);
        const size_t bytes = e->bytes();
        if (bytes > budget) return;
        auto found = lookup.find(hash);
        if (found != lookup.end()) {
            used -= found->second->second->bytes();
            lru.erase(found->second);
            lookup.erase(found);
        }
        while (!lru.empty() && used > budget - bytes) {
            used -= lru.back().second->bytes();
            lookup.erase(lru.back().first);
            lru.pop_back();
        }
        lru.emplace_front(hash, std::move(e));
        lookup[hash] = lru.begin();
        used += bytes;
    }
};

}  // namespace

struct PNAM_HIDDEN PnamSpectral {
    size_t samples = 0;
    std::vector<std::unique_ptr<SpectralResolution>> resolutions;
    std::vector<float> lastTarget;
    bool fast = false, residual = false;
    std::shared_ptr<SpectralCacheImpl> cache;
};
struct PNAM_HIDDEN PnamSpectralCache {
    std::shared_ptr<SpectralCacheImpl> impl;
};

extern "C" {

PNAM_PUBLIC PnamSpectral* mrstft_create_floor(int samples, int fast, float floorDbfs) {
    try {
        g_error.clear();
        require(samples > 1024, "mrstft: samples must exceed 1024");
        require(isFinite(floorDbfs) && floorDbfs >= -300.f && floorDbfs <= 0.f,
                "mrstft: floor must be in [-300, 0] dBFS");
        auto s = std::make_unique<PnamSpectral>();
        s->samples = size_t(samples);
        s->fast = fast != 0;
        for (const auto& r : kResolutions) {
            auto resolution = std::make_unique<SpectralResolution>(s->samples, r[0], r[1], r[2], s->fast);
            if (floorDbfs > -300.f) {
                const double magnitude = double(r[2]) * .25 * std::pow(10., double(floorDbfs) / 20.);
                resolution->floorPower = float(magnitude * magnitude);
            }
            s->resolutions.push_back(std::move(resolution));
        }
        return s.release();
    } catch (const std::exception& e) {
        g_error = e.what();
        return nullptr;
    }
}
PNAM_PUBLIC PnamSpectral* mrstft_create(int samples, int fast) {
    return mrstft_create_floor(samples, fast, -300.f);
}
PNAM_PUBLIC void mrstft_destroy(PnamSpectral* s) { delete s; }
PNAM_PUBLIC int mrstft_enable_residual(PnamSpectral* s) {
    return guard([&]() -> int {
        require(s, "mrstft_enable_residual: null state");
        for (auto& r : s->resolutions) r->enableResidual();
        s->residual = true;
        s->lastTarget.clear();
        return PNAM_OK;
    });
}
PNAM_PUBLIC PnamSpectralCache* mrstft_cache_create(size_t budget) {
    try {
        auto c = std::make_unique<PnamSpectralCache>();
        c->impl = std::make_shared<SpectralCacheImpl>(budget);
        return c.release();
    } catch (...) {
        return nullptr;
    }
}
PNAM_PUBLIC void mrstft_cache_destroy(PnamSpectralCache* cache) { delete cache; }
PNAM_PUBLIC void mrstft_set_cache(PnamSpectral* s, PnamSpectralCache* cache) {
    if (s) s->cache = cache ? cache->impl : nullptr;
}
PNAM_PUBLIC void mrstft_cache_stats(PnamSpectralCache* cache, size_t* out) {
    if (!cache || !out) return;
    auto& c = *cache->impl;
    std::lock_guard<std::mutex> lock(c.mutex);
    out[0] = c.hits;
    out[1] = c.misses;
    out[2] = c.used;
    out[3] = c.lru.size();
}
PNAM_PUBLIC int mrstft_forward(PnamSpectral* s, const float* pred, const float* target, double* sums) {
    return guard([&]() -> int {
        require(s && pred && target && sums, "mrstft_forward: invalid argument");
        const bool same = s->lastTarget.size() == s->samples &&
                          !std::memcmp(s->lastTarget.data(), target, s->samples * sizeof(float));
        if (!same) {
            const uint64_t hash = s->cache
                ? SpectralCacheImpl::key(target, s->samples, s->fast, s->residual) : 0;
            auto hit = s->cache ? s->cache->find(hash, target, s->samples, s->fast, s->residual)
                                : SpectralCacheImpl::EntryPtr{};
            if (hit) {
                for (size_t r = 0; r < s->resolutions.size(); r++) {
                    auto& resolution = *s->resolutions[r];
                    std::copy(hit->goals[r].begin(), hit->goals[r].end(), resolution.goal.begin());
                    if (s->residual) {
                        std::copy(hit->real[r].begin(), hit->real[r].end(), resolution.goalRe.begin());
                        std::copy(hit->imag[r].begin(), hit->imag[r].end(), resolution.goalIm.begin());
                    }
                }
            } else {
                for (auto& r : s->resolutions) r->prepareTarget(target, s->samples);
                if (s->cache) {
                    try {
                        auto e = std::make_shared<SpectralCacheImpl::Entry>();
                        e->fast = s->fast;
                        e->residual = s->residual;
                        e->samples.assign(target, target + s->samples);
                        for (auto& r : s->resolutions) {
                            e->goals.push_back(r->goal);
                            if (s->residual) {
                                e->real.push_back(r->goalRe);
                                e->imag.push_back(r->goalIm);
                            }
                        }
                        s->cache->insert(hash, std::move(e));
                    } catch (const std::bad_alloc&) {
                    }
                }
            }
            s->lastTarget.assign(target, target + s->samples);
        }
        for (size_t r = 0; r < s->resolutions.size(); r++)
            s->resolutions[r]->forward(pred, target, s->samples, sums + 2 * r);
        return PNAM_OK;
    });
}
PNAM_PUBLIC int mrstft_backward(PnamSpectral* s, const double* norms, const double* sizes, float* grad) {
    return guard([&]() -> int {
        require(s && norms && sizes && grad, "mrstft_backward: invalid argument");
        for (size_t r = 0; r < s->resolutions.size(); r++)
            s->resolutions[r]->backward(norms[2 * r], norms[2 * r + 1], sizes[r], grad, s->samples);
        return PNAM_OK;
    });
}
PNAM_PUBLIC int mrstft_count(PnamSpectral* s, int resolution) {
    if (!s || resolution < 0 || resolution >= int(s->resolutions.size())) return 0;
    const auto& r = *s->resolutions[resolution];
    return int(r.count * r.bins);
}

}  // extern "C"

// ---------------------------------------------------------------------------
// A2 on the shared MIT cpugrad graph backend (CPU here, GPU below).
// Weights remain in .nam order excluding head_scale.
// ---------------------------------------------------------------------------
#ifndef PNAM_CPUGRAD_NO_GRAPH
#include "GraphCpu.h"
#include "WorkerPool.h"
#include "GraphModel.h"
#include "PnamA2.h"
#ifndef PNAM_CPUGRAD_NO_GPU
#include "GpuGraph.h"
#include "GpuMrStft.h"
#include "GpuConditioner.h"
#include "LossSpec.h"
#endif

namespace {

// The model topology and graph construction live in cpugrad (MIT).
cpugrad::ActivationType activationType(int activation) {
    require(activation == PNAM_ACT_LEAKY_RELU || activation == PNAM_ACT_FAST_TANH,
            "activation must be PNAM_ACT_LEAKY_RELU or PNAM_ACT_FAST_TANH");
    return activation == PNAM_ACT_FAST_TANH ? cpugrad::ActivationType::FastTanh
                                            : cpugrad::ActivationType::LeakyReLU;
}

// One CPU A2 kernel: graph model + arena + gradient blocks, with the
// optional trainable-IR FIR wrapped around it.
struct CpuKernel : cpugrad::TrainingContextT<float> {
    struct Block { float* weights; float* gradient; size_t length; };
    std::unique_ptr<cpugrad::BackpropModelT<float, 1, 1>> model;
    cpugrad::BatchBufferArenaT<float> arena;
    std::vector<Block> blocks;
    std::vector<float> serialized;
    NeuralAudio::ChannelBufferDynamic<float, 1> x, y, dy;
    int channels = 0, frames = 0, irTail = 0;
    bool deterministic = false, ready = false;
    std::vector<float> raw, tail, dRaw, dTail;

    template <int C>
    static std::unique_ptr<CpuKernel> make(int frames_, float scale, int activation,
                                           int irTaps, bool deterministic_) {
        auto k = std::make_unique<CpuKernel>();
        auto net = std::make_unique<cpugrad::pnam::A2Model<C, cpugrad::CpuBackendT<float>>>(activationType(activation));
        net->SetHeadScale(scale);
        k->channels = C;
        k->frames = frames_;
        k->irTail = irTaps ? irTaps - 1 : 0;
        k->deterministic = deterministic_;
        k->serialized.assign(net->GetNumWeights(), 0.f);
        k->model = std::move(net);
        k->model->SetTrainingContext(k.get());
        const size_t rawFrames = size_t(frames_) + k->irTail;
        if (k->model->GetReceptiveField() != PNAM_RECEPTIVE_FIELD)
            throw std::runtime_error("unexpected A2 receptive field");
        k->arena.GetBuffer<1>(k->x, rawFrames + PNAM_RECEPTIVE_FIELD);
        k->arena.GetBuffer<1>(k->y, rawFrames);
        k->arena.GetBuffer<1>(k->dy, rawFrames);
        k->raw.assign(rawFrames, 0.f);
        k->dRaw.assign(rawFrames, 0.f);
        k->tail.assign(k->irTail, 0.f);
        k->dTail.assign(k->irTail, 0.f);
        return k;
    }

    cpugrad::BatchBufferArenaT<float>& GetBufferArena() override { return arena; }
    void AddWeightGradient(float* w, float* dw, size_t count, float) override {
        blocks.push_back({w, dw, count});
    }
    size_t count() const { return serialized.size() + irTail; }
    size_t inputLength() const { return size_t(frames) + PNAM_RECEPTIVE_FIELD + irTail; }

    void forward(const float* weights, const float* input, float* output) {
        ready = false;
        std::copy_n(weights, serialized.size(), serialized.begin());
        auto it = serialized.begin();
        model->SetWeights(it);
        if (irTail) std::copy_n(weights + serialized.size(), irTail, tail.begin());
        std::copy_n(input, x.GetNumCols(), x.GetData());
        y.SetZero();
        model->Forward(x, y);
        if (irTail) {
            std::copy_n(y.GetData(), y.GetNumCols(), raw.begin());
            if (output) cpugrad::DirectFirForward(raw.data(), tail.data(), irTail, frames, output);
        } else if (output) {
            std::copy_n(y.GetData(), y.GetNumCols(), output);
        }
        ready = true;
    }
    // error: frames. result: count().
    void backward(const float* error, float* result) {
        require(ready, "a2_backward requires a matching a2_forward");
        ready = false;
        for (auto& block : blocks) std::fill_n(block.gradient, block.length, 0.f);
        if (irTail) {
            std::fill(dTail.begin(), dTail.end(), 0.f);
            cpugrad::DirectFirBackward(raw.data(), tail.data(), irTail, frames, error, dRaw.data(), dTail.data());
            std::copy(dRaw.begin(), dRaw.end(), dy.GetData());
        } else {
            std::copy_n(error, dy.GetNumCols(), dy.GetData());
        }
        model->Backward(x, dy, x);  // no audio input gradient is computed
        // Serialize through the model's own weight order (tap/channel layout).
        for (auto& block : blocks) std::copy_n(block.gradient, block.length, block.weights);
        auto it = serialized.begin();
        model->GetWeights(it);
        std::copy(serialized.begin(), serialized.end(), result);
        if (irTail) std::copy(dTail.begin(), dTail.end(), result + serialized.size());
    }
};

}  // namespace
#endif  // PNAM_CPUGRAD_NO_GRAPH

struct PNAM_HIDDEN PnamA2Kernel {
#ifndef PNAM_CPUGRAD_NO_GRAPH
    std::unique_ptr<CpuKernel> impl;
#endif
    int channels = 0, frames = 0, irTail = 0;
    size_t count = 0;
};

struct PNAM_HIDDEN PnamCpuPool {
#ifndef PNAM_CPUGRAD_NO_GRAPH
    // Keep cpugrad's MIT worker pool, with OS scheduling as in the
    // equivalent Python ThreadPoolExecutor (no extra affinity policy).
    struct Worker {
        struct Entry {
            int channels, frames, activation;
            float scale;
            std::unique_ptr<PnamA2Kernel, decltype(&a2_destroy)> kernel;
        };
        std::vector<Entry> kernels;
        void PinThread() {}
        PnamA2Kernel* mseKernel(int channels, int frames, float scale, int activation) {
            for (auto& entry : kernels)
                if (entry.channels == channels && entry.frames == frames &&
                    entry.scale == scale && entry.activation == activation) return entry.kernel.get();
            std::unique_ptr<PnamA2Kernel, decltype(&a2_destroy)> kernel(
                pnam_a2_create_ex(channels, frames, scale, activation, 0, 0), a2_destroy);
            if (!kernel) return nullptr;
            kernels.push_back({channels, frames, activation, scale, std::move(kernel)});
            return kernels.back().kernel.get();
        }
    };
    std::vector<std::unique_ptr<Worker>> workers;
    std::unique_ptr<cpugrad::WorkerPoolT<Worker>> pool;
#endif
};

extern "C" {

PNAM_PUBLIC PnamA2Kernel* pnam_a2_create_ex(int channels, int frames, float scale,
                                            int activation, int ir_taps, int deterministic) {
    try {
        g_error.clear();
        require(frames >= 1 && isFinite(scale), "a2_create: invalid frames/scale");
        require(ir_taps == 0 || (ir_taps >= 2 && ir_taps <= 8192),
                "a2_create: trainable IR taps must be 0 or 2..8192");
        auto k = std::make_unique<PnamA2Kernel>();
        k->channels = channels;
        k->frames = frames;
        k->irTail = ir_taps ? ir_taps - 1 : 0;
#ifndef PNAM_CPUGRAD_NO_GRAPH
        switch (channels) {
            case 3: k->impl = CpuKernel::make<3>(frames, scale, activation, ir_taps, deterministic != 0); break;
            case 8: k->impl = CpuKernel::make<8>(frames, scale, activation, ir_taps, deterministic != 0); break;
            case 16: k->impl = CpuKernel::make<16>(frames, scale, activation, ir_taps, deterministic != 0); break;
            default: throw std::invalid_argument("a2_create: channels must be 3, 8 or 16");
        }
        k->count = k->impl->count();
#else
        (void)activation;
        (void)deterministic;
        throw std::runtime_error("built without the cpugrad graph (PNAM_CPUGRAD_NO_GRAPH)");
#endif
        return k.release();
    } catch (const std::exception& e) {
        g_error = e.what();
        return nullptr;
    }
}
PNAM_PUBLIC PnamA2Kernel* a2_create_activation(int channels, int frames, float scale, int fastTanh) {
    return pnam_a2_create_ex(channels, frames, scale,
                             fastTanh ? PNAM_ACT_FAST_TANH : PNAM_ACT_LEAKY_RELU, 0, 0);
}
PNAM_PUBLIC PnamA2Kernel* a2_create(int channels, int frames, float scale) {
    return a2_create_activation(channels, frames, scale, 0);
}
PNAM_PUBLIC void a2_destroy(PnamA2Kernel* k) { delete k; }
PNAM_PUBLIC size_t a2_count(PnamA2Kernel* k) { return k ? k->count : 0; }
PNAM_PUBLIC int a2_forward(PnamA2Kernel* k, const float* weights, const float* input, float* output) {
    return guard([&]() -> int {
        require(k && weights && input, "a2_forward: invalid argument");
        (void)output;
#ifndef PNAM_CPUGRAD_NO_GRAPH
        k->impl->forward(weights, input, output);
        return PNAM_OK;
#else
        return fail("built without the cpugrad graph (PNAM_CPUGRAD_NO_GRAPH)");
#endif
    });
}
PNAM_PUBLIC int a2_backward(PnamA2Kernel* k, const float* error, float* result) {
    return guard([&]() -> int {
        require(k && error && result, "a2_backward: invalid argument");
#ifndef PNAM_CPUGRAD_NO_GRAPH
        k->impl->backward(error, result);
        return PNAM_OK;
#else
        return fail("built without the cpugrad graph (PNAM_CPUGRAD_NO_GRAPH)");
#endif
    });
}
PNAM_PUBLIC PnamCpuPool* pnam_cpu_pool_create(size_t workers) {
#if !defined(PNAM_CPUGRAD_NO_GRAPH)
    try {
        g_error.clear();
        require(workers > 0 && workers <= 256, "invalid CPU worker count");
        auto p = std::make_unique<PnamCpuPool>();
        for (size_t i = 0; i < workers; ++i)
            p->workers.push_back(std::make_unique<PnamCpuPool::Worker>());
        p->pool = std::make_unique<cpugrad::WorkerPoolT<PnamCpuPool::Worker>>(p->workers);
        return p.release();
    } catch (const std::exception& ex) { g_error = ex.what(); return nullptr; }
#else
    (void)workers; fail("built without the cpugrad graph"); return nullptr;
#endif
}
PNAM_PUBLIC void pnam_cpu_pool_destroy(PnamCpuPool* p) { delete p; }

PNAM_PUBLIC int pnam_cpu_pool_run(PnamCpuPool* p, PnamA2Kernel* const* kernels,
        const float* const* weights, const float* const* inputs, float* const* outputs,
        size_t count, int backward) {
#if !defined(PNAM_CPUGRAD_NO_GRAPH)
    return guard([&]() -> int {
        require(p && kernels && inputs && outputs && count && count <= 4096 &&
                (backward || weights), "invalid CPU task batch");
        // Each task must own its own forward state; otherwise two workers
        // could mutate the same graph concurrently.
        for (size_t i = 0; i < count; ++i) {
            require(kernels[i] && inputs[i] && outputs[i] && (backward || weights[i]),
                    "invalid CPU task operands");
            for (size_t j = 0; j < i; ++j)
                require(kernels[i] != kernels[j], "CPU task graph appears twice");
        }
        std::atomic<size_t> next{0};
        std::vector<int> status(count, PNAM_OK);
        p->pool->Run([&](PnamCpuPool::Worker&, size_t) {
            for (;;) {
                const size_t i = next.fetch_add(1, std::memory_order_relaxed);
                if (i >= count) break;
                status[i] = backward ? a2_backward(kernels[i], inputs[i], outputs[i])
                                     : a2_forward(kernels[i], weights[i], inputs[i], outputs[i]);
            }
        });
        for (int rc : status)
            if (rc != PNAM_OK) return fail("native CPU window task failed", rc);
        return PNAM_OK;
    });
#else
    (void)p; (void)kernels; (void)weights; (void)inputs; (void)outputs; (void)count; (void)backward;
    return fail("built without the cpugrad graph");
#endif
}
PNAM_PUBLIC int a2_mse(PnamA2Kernel* k, const float* weights, const float* input,
                       const float* target, float factor, float* gradient) {
    return guard([&]() -> int {
        require(k && weights && input && target && gradient && isFinite(factor),
                "a2_mse: invalid argument");
#ifndef PNAM_CPUGRAD_NO_GRAPH
        std::vector<float> pred(k->frames), error(k->frames);
        k->impl->forward(weights, input, pred.data());
        for (int i = 0; i < k->frames; i++) error[i] = (pred[i] - target[i]) * factor;
        k->impl->backward(error.data(), gradient);
        return PNAM_OK;
#else
        return fail("built without the cpugrad graph (PNAM_CPUGRAD_NO_GRAPH)");
#endif
    });
}


PNAM_PUBLIC int pnam_cpu_pool_mse(PnamCpuPool* p, const int* channels, const int* frames,
        const float* scales, int activation, const float* const* weights,
        const float* const* inputs, const float* const* targets, float* const* outputs,
        size_t count, double multiplier) {
#ifndef PNAM_CPUGRAD_NO_GRAPH
    return guard([&]() -> int {
        require(p && channels && frames && scales && weights && inputs && targets &&
                outputs && count && isFinite(multiplier), "invalid CPU MSE task batch");
        for (size_t i = 0; i < count; ++i)
            require(frames[i] > 0 && weights[i] && inputs[i] && targets[i] && outputs[i],
                    "invalid CPU MSE task operands");
        std::atomic<size_t> next{0};
        std::vector<int> status(count, PNAM_OK);
        p->pool->Run([&](PnamCpuPool::Worker& worker, size_t) {
            for (;;) {
                const size_t i = next.fetch_add(1, std::memory_order_relaxed);
                if (i >= count) break;
                try {
                    auto* k = worker.mseKernel(channels[i], frames[i], scales[i], activation);
                    status[i] = k ? a2_mse(k, weights[i], inputs[i], targets[i],
                                           float(2. * multiplier / frames[i]), outputs[i]) : PNAM_ERR;
                } catch (...) { status[i] = PNAM_ERR; }
            }
        });
        for (int rc : status)
            if (rc != PNAM_OK) return fail("native CPU MSE task failed", rc);
        return PNAM_OK;
    });
#else
    (void)p; (void)channels; (void)frames; (void)scales; (void)activation;
    (void)weights; (void)inputs; (void)targets; (void)outputs; (void)count; (void)multiplier;
    return fail("built without the cpugrad graph");
#endif
}

PNAM_PUBLIC int pnam_cpu_pool_loss(PnamCpuPool* p, const float* predictions,
        const float* targets, const float* coefficients, size_t count, size_t frames,
        PnamSpectral* const* spectral, int spectral_convergence, float* gradients) {
#ifndef PNAM_CPUGRAD_NO_GRAPH
    return guard([&]() -> int {
        require(p && predictions && targets && coefficients && count && frames && gradients &&
                count <= size_t(std::numeric_limits<int>::max()) &&
                coeffs_valid(coefficients, int(count)), "invalid CPU loss batch");
        bool useSpectral = false;
        for (size_t i = 0; i < count; ++i) {
            if (coefficients[i*PNAM_COEFFS+3] != 0.f) {
                require(spectral && spectral[i] && frames > 1024, "CPU loss requires MRSTFT state");
                useSpectral = true;
            }
        }
        std::vector<std::array<double,6>> sums(useSpectral ? count : 0);
        std::vector<int> status(count, PNAM_OK);
        std::atomic<size_t> next{0};
        p->pool->Run([&](PnamCpuPool::Worker&, size_t) {
            for (;;) {
                const size_t i = next.fetch_add(1, std::memory_order_relaxed);
                if (i >= count) break;
                const float* coeff = coefficients+i*PNAM_COEFFS;
                float* gradient = gradients+i*frames;
                std::fill_n(gradient, frames, 0.f);
                waveform_gradient(predictions+i*frames, targets+i*frames, frames, coeff, gradient);
                if (coeff[3] != 0.f)
                    status[i] = mrstft_forward(spectral[i], predictions+i*frames,
                                               targets+i*frames, sums[i].data());
            }
        });
        for (int rc : status)
            if (rc != PNAM_OK) return fail("native CPU MRSTFT forward failed", rc);
        if (!useSpectral) return PNAM_OK;
        // The global norms are reduced in the original window order, not
        // worker completion order, exactly like the Python reference.
        double norms[6] = {}, sizes[3] = {};
        PnamSpectral* any = nullptr;
        for (size_t i = 0; i < count; ++i) {
            if (coefficients[i*PNAM_COEFFS+3] == 0.f) continue;
            any = spectral[i];
            for (int j = 0; j < 6; ++j) norms[j] += sums[i][j];
        }
        for (int j = 0; j < 6; ++j) norms[j] = std::sqrt(norms[j]);
        if (!spectral_convergence) norms[0] = norms[2] = norms[4] = 0.;
        for (int j = 0; j < 3; ++j) sizes[j] = double(count)*mrstft_count(any,j);
        next.store(0, std::memory_order_relaxed);
        p->pool->Run([&](PnamCpuPool::Worker&, size_t) {
            for (;;) {
                const size_t i = next.fetch_add(1, std::memory_order_relaxed);
                if (i >= count) break;
                const float* coeff = coefficients+i*PNAM_COEFFS;
                if (coeff[3] == 0.f) continue;
                try {
                    std::vector<float> work(frames,0.f);
                    status[i] = mrstft_backward(spectral[i], norms, sizes, work.data());
                    const float scale = float(coeff[3]*coeff[6]/3.);
                    float* gradient = gradients+i*frames;
                    for (size_t j = 0; j < frames; ++j) gradient[j] += scale*work[j];
                } catch (...) { status[i] = PNAM_ERR; }
            }
        });
        for (int rc : status)
            if (rc != PNAM_OK) return fail("native CPU MRSTFT backward failed", rc);
        return PNAM_OK;
    });
#else
    (void)p; (void)predictions; (void)targets; (void)coefficients; (void)count; (void)frames;
    (void)spectral; (void)spectral_convergence; (void)gradients;
    return fail("built without the cpugrad graph");
#endif
}

PNAM_PUBLIC int pnam_a2_step_batch(PnamA2Kernel* k, const float* weights, int shared,
                                   const float* inputs, const float* targets,
                                   const float* coeffs, int batch,
                                   float mrstft_floor_dbfs, int mrstft_residual,
                                   int mrstft_spectral_convergence,
                                   int check_nonfinite,
                                   float* gradient_summed, float* gradient_per_window,
                                   double* stats) {
    return guard([&]() -> int {
        require(k && weights && inputs && targets && coeffs && batch > 0,
                "pnam_a2_step_batch: invalid argument");
        require(gradient_summed || gradient_per_window,
                "pnam_a2_step_batch: no gradient output requested");
        require(coeffs_valid(coeffs, batch), "pnam_a2_step_batch: non-finite coefficient");
        for (int w = 0; w < batch; w++)
            require(coeffs[w * PNAM_COEFFS + 3] == 0.f || k->frames > 1024,
                    "MR-STFT requires frames > 1024");
#ifndef PNAM_CPUGRAD_NO_GRAPH
        const size_t count = k->count;
        const size_t inLen = k->impl->inputLength();
        std::vector<float> summed(count, 0.f), perWindow(size_t(batch) * count, 0.f);
        std::vector<std::vector<float>> preds(batch, std::vector<float>(k->frames));
        std::vector<std::vector<float>> dOut(batch, std::vector<float>(k->frames, 0.f));
        double mseSum = 0;
        // Forward + waveform/level gradient per window. The kernel is
        // reused sequentially (fixed order = deterministic); callers that
        // want threads use one kernel per thread with a2_forward/backward.
        std::vector<std::unique_ptr<PnamSpectral>> spectral(batch);
        std::vector<std::array<double, 6>> sums(batch);
        bool anySpectral = false;
        for (int w = 0; w < batch; w++) {
            const float* wts = shared ? weights : weights + size_t(w) * count;
            const float* in = inputs + size_t(w) * inLen;
            const float* tgt = targets + size_t(w) * k->frames;
            k->impl->forward(wts, in, preds[w].data());
            for (int i = 0; i < k->frames; i++) {
                const double e = double(preds[w][i]) - tgt[i];
                mseSum += e * e;
            }
            waveform_gradient(preds[w].data(), tgt, k->frames,
                              coeffs + w * PNAM_COEFFS, dOut[w].data());
            if (coeffs[w * PNAM_COEFFS + 3] != 0.f) {
                anySpectral = true;
                spectral[w].reset(mrstft_create_floor(k->frames, 0, mrstft_floor_dbfs));
                require(spectral[w] != nullptr, "pnam_a2_step_batch: MR-STFT allocation failed");
                if (mrstft_residual) mrstft_enable_residual(spectral[w].get());
                require(mrstft_forward(spectral[w].get(), preds[w].data(), tgt, sums[w].data()) == 0,
                        "pnam_a2_step_batch: MR-STFT forward failed");
            }
            // Backward needs this window's forward state, but the spectral
            // gradient needs batch norms: stash nothing, re-forward below.
        }
        double mrstftLoss = 0;
        if (anySpectral) {
            double totals[6] = {};
            for (int w = 0; w < batch; w++)
                if (spectral[w])
                    for (int i = 0; i < 6; i++) totals[i] += sums[w][i];
            double norms[6], sizes[3];
            for (int i = 0; i < 6; i++) norms[i] = std::sqrt(totals[i]);
            if (!mrstft_spectral_convergence)
                norms[0] = norms[2] = norms[4] = 0;  // log-magnitude only
            // Element counts from any live spectral state.
            PnamSpectral* any = nullptr;
            for (auto& s : spectral) if (s) { any = s.get(); break; }
            for (int r = 0; r < 3; r++) sizes[r] = double(batch) * mrstft_count(any, r);
            for (int w = 0; w < batch; w++) {
                if (!spectral[w]) continue;
                std::vector<float> grad(k->frames, 0.f);
                require(mrstft_backward(spectral[w].get(), norms, sizes, grad.data()) == 0,
                        "pnam_a2_step_batch: MR-STFT backward failed");
                const float scale = float(coeffs[w * PNAM_COEFFS + 3] *
                                          coeffs[w * PNAM_COEFFS + 6] / 3.0);
                for (int i = 0; i < k->frames; i++) dOut[w][i] += scale * grad[i];
                double sc = 0, logMag = 0;
                for (int r = 0; r < 3; r++) {
                    sc += mrstft_spectral_convergence && norms[2 * r + 1] > 0
                              ? norms[2 * r] / norms[2 * r + 1] : 0;
                    logMag += spectral[w]->resolutions[r]->logMagSum() / sizes[r] * batch;
                }
                mrstftLoss += (sc + logMag) / 3.0 / batch;
            }
        }
        for (int w = 0; w < batch; w++) {
            const float* wts = shared ? weights : weights + size_t(w) * count;
            const float* in = inputs + size_t(w) * inLen;
            k->impl->forward(wts, in, nullptr);
            float* grad = perWindow.data() + size_t(w) * count;
            k->impl->backward(dOut[w].data(), grad);
            for (size_t i = 0; i < count; i++) summed[i] += grad[i];
        }
        if (gradient_summed) std::copy(summed.begin(), summed.end(), gradient_summed);
        if (gradient_per_window) std::copy(perWindow.begin(), perWindow.end(), gradient_per_window);
        size_t bad = 0;
        const double normSq = pnam_grad_norm_sq(summed.data(), count, &bad);
        if (stats) {
            stats[0] = mseSum / (double(batch) * k->frames);
            stats[1] = mrstftLoss;
            stats[2] = normSq;
            stats[3] = double(bad);
        }
        if (check_nonfinite && bad)
            return fail("non-finite gradient (" + std::to_string(bad) + " values)",
                        PNAM_ERR_NONFINITE);
        return PNAM_OK;
#else
        (void)shared; (void)mrstft_floor_dbfs; (void)mrstft_residual;
        (void)mrstft_spectral_convergence;
        (void)check_nonfinite; (void)gradient_summed; (void)gradient_per_window; (void)stats;
        return fail("built without the cpugrad graph (PNAM_CPUGRAD_NO_GRAPH)");
#endif
    });
}

}  // extern "C"

// ---------------------------------------------------------------------------
// GPU engine on gpugrad. Bypass GpuMiniBatchTrainer (it rejects spectral
// convergence): the A2 graph, waveform dispatches and GpuMrStftLoss with
// EnableConvergence are driven directly, as in Bolt's core/gpu_a2.h.
//
// Fast path (shared weights, homogeneous coefficients, no level/IR): one
// submission. Level loss and trainable IR add host phases around the same
// kernels. Per-window weights/coefficients run on a batch-1 sub-engine with
// gpugrad's split MR-STFT norms (RecordNorms/RecordRest), so spectral
// convergence still spans the whole batch.
// ---------------------------------------------------------------------------
namespace {

// Level-loss gradient only (added to dOut), one window.
void level_gradient(const float* pred, size_t frames, const float* coeffs, float* dOut) {
    if (coeffs[4] == 0.f) return;
    double predPower = 0;
    for (size_t i = 0; i < frames; i++) predPower += double(pred[i]) * pred[i];
    predPower = predPower / double(frames) + 1e-14;
    const double targetPower = std::pow(10.0, double(coeffs[5]) / 10.0);
    const double errorDb = 10.0 * (std::log10(predPower) - std::log10(targetPower));
    const double huber = std::clamp(errorDb / 3.0, -1.0, 1.0);
    const double factor = double(coeffs[4]) * coeffs[6] * huber / predPower;
    for (size_t i = 0; i < frames; i++) dOut[i] += float(factor * pred[i]);
}

// stats[0..1] from host predictions; stats[2..3] from the summed gradient.
void fill_stats(const float* preds, const float* targets, int batch, int frames,
                float floorDbfs, int residual, int spectralConvergence,
                const float* gradient, size_t count, double* stats) {
    double mse = 0;
    for (size_t i = 0; i < size_t(batch) * frames; i++) {
        const double e = double(preds[i]) - targets[i];
        mse += e * e;
    }
    stats[0] = mse / (double(batch) * frames);
    stats[1] = 0;
    if (frames > 1024) {
        std::vector<std::unique_ptr<PnamSpectral>> spectral(batch);
        std::vector<std::array<double, 6>> sums(batch);
        for (int w = 0; w < batch; w++) {
            spectral[w].reset(mrstft_create_floor(frames, 0, floorDbfs));
            if (residual) mrstft_enable_residual(spectral[w].get());
            mrstft_forward(spectral[w].get(), preds + size_t(w) * frames,
                           targets + size_t(w) * frames, sums[w].data());
        }
        double totals[6] = {};
        for (auto& s : sums)
            for (int i = 0; i < 6; i++) totals[i] += s[i];
        double loss = 0;
        for (int r = 0; r < 3; r++) {
            const double norm = std::sqrt(totals[2 * r]);
            const double goalNorm = std::sqrt(totals[2 * r + 1]);
            double logMag = 0;
            for (int w = 0; w < batch; w++)
                logMag += spectral[w]->resolutions[r]->logMagSum();
            const double size = double(batch) * mrstft_count(spectral[0].get(), r);
            loss += (spectralConvergence && goalNorm > 0 ? norm / goalNorm : 0)
                    + logMag / size;
        }
        stats[1] = loss / 3.0;
    }
    size_t bad = 0;
    stats[2] = pnam_grad_norm_sq(gradient, count, &bad);
    stats[3] = double(bad);
}

}  // namespace

#ifndef PNAM_CPUGRAD_NO_GPU
namespace {

struct GpuStepTiming {
    using Clock = std::chrono::steady_clock;
    static double ms(Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double, std::milli>(b-a).count(); }
    double count = 0, write = 0, record = 0, submit = 0, gpu = 0, read = 0, reused = 0;
    void get(double* out, bool reset) {
        const double values[] = {count, write, record, submit, gpu, read, reused};
        std::copy_n(values, 7, out);
        if (reset) *this = {};
    }
};
struct GpuSideBase {
    virtual void setRecordingLimit(size_t limit) = 0;
    virtual size_t recordingCount() const = 0;
    virtual void stepTimes(double* out, bool reset) = 0;
    virtual ~GpuSideBase() = default;
    virtual size_t count() const = 0;       // incl. IR tail
    virtual int channels() const = 0;
    virtual void tuning(bool uniform, uint32_t maxSums) = 0;
    virtual void copyTuningTo(GpuSideBase& destination) const = 0;
    virtual void profile(bool enabled) = 0;
    virtual double weightGradUs() const = 0;
    virtual const char* kernelTime(size_t index, double* us, size_t* count) const = 0;
    virtual void clearKernelTimes() = 0;
    virtual void forward(const float* weights, const float* inputs, float* outputs) = 0;
    virtual void predict(const float* weights, const float* inputs, const uint32_t* starts, float* outputs) = 0;
    virtual void backward(const float* weights, const float* inputs, const float* error,
                          float* gradient) = 0;
    // Shared-weight fused step. coeffs: batch rows, homogeneous.
    virtual void step(const float* weights, const float* inputs, const float* targets,
                      const float* coeffs, float* gradient, float* outputsOrNull) = 0;
    virtual size_t setTrainingData(const float* data, size_t count,
                                   const uint32_t* targets = nullptr, size_t numTargets = 0,
                                   const uint16_t* halfData = nullptr) = 0;
    virtual void useTargetSpectra(bool enabled) = 0;
    virtual void configureResident(size_t sourceCount, const uint32_t* map) = 0;
    virtual void residentStep(gpugrad::GpuConditioner& conditioner, const float* inputs,
                              const float* targets, const float* coeffs, bool add, const uint32_t* offsets) = 0;
    virtual unsigned arithmeticModes() const = 0;
    virtual void setArithmetic(unsigned mode) = 0;
    virtual void setIrMode(bool enabled) = 0;
    virtual void setStepOptions(bool level, bool reuse) = 0;
    virtual bool enablePrefetch() = 0;
    virtual bool prefetch(int slot, const float* inputs, const float* targets) = 0;
    virtual void selectPrefetch(int slot) = 0;
    virtual void releasePrefetch(int slot) = 0;
    virtual void stepResident(const float* weights, const uint32_t* offsets,
                              const float* coeffs, float* gradient, size_t* recordingHint = nullptr) = 0;
    virtual void stepBeginResident(const float* weights, const uint32_t* offsets,
                                   const float* coeffs, int totalBatch, float* norms) = 0;
    virtual void stepBegin(const float* weights, const float* inputs, const float* targets,
                           const float* coeffs, int totalBatch, float* norms) = 0;
    virtual void stepFinish(const float* globalNorms, float* gradient) = 0;
};

template <int C>
struct GpuSide : GpuSideBase {
    using Model = cpugrad::pnam::A2Model<C, gpugrad::GpuBackend>;
    PnamGpuOptions options;
    int batch, frames, irTail;
    size_t rawFrames, inLen, weightCount;
    Model model;
    std::shared_ptr<gpugrad::GpuTrainingContext> contextOwner;
    gpugrad::GpuTrainingContext& context;
    size_t firstBlock = 0, endBlock = 0;
    unsigned recordingSlot = 0;
    gpugrad::GpuSpan<1> input, raw, output, dOutput, dRaw, dInput, scratch;
    std::unique_ptr<gpugrad::GpuMrStftLoss> mrStft;
    uint32_t offsetsTable = 0, levelTargets = 0, validationOffsetsTable = 0, referenceOffsetsTable = 0;
    uint32_t referenceShift = 0;
    bool referenceCompatible = false;
    const bool referenceShadersEnabled = [] {
        const char* v = std::getenv("PARANAM_CPUGRAD_REFERENCE_SHADERS");
        return !v || std::strcmp(v, "0") != 0;
    }();
    std::vector<uint32_t> referenceStarts;
    struct ResidentRecording { bool reference, fullSpectra; uint32_t shift; std::array<float, PNAM_COEFFS> coeffs; };
    std::vector<ResidentRecording> residentRecordings;
    size_t residentRecordingLimit = 16, nextResidentRecording = 0;
    GpuStepTiming timings;
    void setRecordingLimit(size_t limit) override { residentRecordingLimit = limit; residentRecordings.clear(); nextResidentRecording = 0; stepRecordingValid = false; }
    size_t recordingCount() const override { return residentRecordings.size(); }
    void stepTimes(double* out, bool reset) override { timings.get(out, reset); }
    bool validationRecordingValid = false;
    uint32_t spectraTable = 0;
    uint32_t targetShift = 0;
    bool usingResidentOffsets = false;
    size_t residentSamples = 0;
    bool residentHalf = false;
    std::vector<uint32_t> residentOffsets, streamedOffsets;
    std::vector<uint32_t> residentSpectra;
    std::unordered_map<uint32_t, uint32_t> targetSpectra;
    bool spectraCacheEnabled = false;
    bool residentSpectraComplete = false;
    bool deviceLevel = false;
    bool deviceFir = false;
    uint32_t residentWeightTable = 0, residentWeightValues = 0;
    size_t residentWeightCount = 0;
    uint32_t firTail = 0, firGradient = 0;
    struct UploadSources { const float* inputs = nullptr; const float* targets = nullptr; };
    std::array<UploadSources, 2> uploadSources{};
    int selectedUpload = -1;
    std::vector<size_t> weightMap;  // gradient-block order -> .nam order
    // Split-step state between begin/finish.
    std::array<float, PNAM_COEFFS> pendingCoeffs{};
    int pendingTotal = 0;
    bool pending = false;
    bool spectralReady = false;
    bool stepRecordingValid = false;
    bool packedValid = false;
    std::array<float, PNAM_COEFFS> stepRecordingCoeffs{};
    std::vector<float> pendingTail, pendingDTail, hostA, hostB;

    static size_t probeCount() {
        Model probe(cpugrad::ActivationType::LeakyReLU);
        return probe.GetNumWeights();
    }
    static size_t arenaFloats(int batch_, int frames_, int irTail_, size_t count_) {
        const size_t windowSamples = size_t(frames_) + irTail_ + PNAM_RECEPTIVE_FIELD;
        const size_t perWindow = ((3 * 23) + 8) * C * (windowSamples + 16) +
                                 4 * (windowSamples + 16);
        return perWindow * batch_ +
               gpugrad::MaxWeightGradientFloats(batch_, windowSamples, count_) +
               gpugrad::GpuMrStftLoss::ArenaFloats(batch_, frames_, true) +
               size_t(batch_) * (windowSamples + 4 * size_t(frames_) + 2 * irTail_) + 3 * count_ + 12145 + 8192;
    }

    GpuSide(gpugrad::GpuDevice& device, const PnamGpuOptions& options_, int batch_,
            float headScale, int activation, int irTaps,
            std::shared_ptr<gpugrad::GpuTrainingContext> shared = {}, unsigned slot = 0)
        : options(options_), batch(batch_), frames(options_.frames),
          irTail(irTaps ? irTaps - 1 : 0), rawFrames(size_t(frames) + irTail),
          inLen(rawFrames + PNAM_RECEPTIVE_FIELD), weightCount(probeCount()),
          model(activationType(activation)),
          contextOwner(shared ? std::move(shared) : std::make_shared<gpugrad::GpuTrainingContext>(
                  device, batch_, 2 * weightCount + 4096, arenaFloats(batch_, frames, irTail, weightCount))),
          context(*contextOwner), recordingSlot(slot) {
        model.SetHeadScale(headScale);
        const char* levelSetting = std::getenv("PARANAM_CPUGRAD_GPU_LEVEL");
        deviceLevel = levelSetting && std::strcmp(levelSetting, "1") == 0;
        // Determinism is a property of the reduction order, not the storage
        // precision or unnecessary barriers between independent dispatches.
        // Both conventional FP16/FP32 graphs have fixed reduction trees.
        context.SetHalfMemory(options.half != 0);
        if (const char* fullBarriers = std::getenv("CPUGRAD_GPU_FULL_BARRIERS"))
            context.SetFullBarriers(std::strcmp(fullBarriers, "1") == 0);
        firstBlock = context.GetGradientBlocks().size();
        model.SetTrainingContext(&context);
        endBlock = context.GetGradientBlocks().size();
        if (model.GetReceptiveField() != PNAM_RECEPTIVE_FIELD)
            throw std::runtime_error("unexpected A2 receptive field");
        if (weightCount != (C == 3 ? 1870u : 12145u))
            throw std::runtime_error("unexpected A2 weight count");
        auto& arena = context.GetBufferArena();
        arena.GetBuffer(input, inLen);
        arena.GetBuffer(raw, rawFrames);
        arena.GetBuffer(dOutput, frames);
        // Without an IR tail the acoustic head is already the loss output.
        // GpuSpan is a non-owning view; share storage instead of dispatching
        // full-window copies in both directions on every training step.
        if (irTail) {
            arena.GetBuffer(output, frames);
            arena.GetBuffer(dRaw, rawFrames);
        } else {
            output = raw;
            dRaw = dOutput;
        }
        arena.GetBuffer(dInput, inLen);
        arena.GetBuffer(scratch, frames);
        if (irTail) {
            firTail = arena.Allocate(irTail);
            firGradient = arena.Allocate(irTail);
        }
        offsetsTable = arena.Allocate(2 * batch);
        referenceOffsetsTable = arena.Allocate(batch);
        validationOffsetsTable = arena.Allocate(2 * batch);
        levelTargets = arena.Allocate(batch);
        spectraTable = arena.Allocate(batch);
        streamedOffsets.resize(2 * batch);
        for (int w = 0; w < batch; w++) {
            streamedOffsets[2 * w] = uint32_t(size_t(w) * (inLen + frames));
            streamedOffsets[2 * w + 1] = streamedOffsets[2 * w];
        }
        context.UploadNow(offsetsTable, streamedOffsets.data(), streamedOffsets.size());
        mrStft = std::make_unique<gpugrad::GpuMrStftLoss>(context, frames);
        mrStft->SetResidualFft(options.mrstft_residual != 0);
        if (options.mrstft_spectral_convergence || options.mrstft_residual) {
            mrStft->EnableConvergence();
            spectralReady = true;
        }
        context.CreateData(size_t(batch) * (inLen + frames));
        buildWeightMap();
        hostA.assign(size_t(batch) * std::max(rawFrames, size_t(frames)), 0.f);
        hostB.assign(size_t(batch) * std::max(rawFrames, size_t(frames)), 0.f);
        pendingTail.assign(irTail, 0.f);
        pendingDTail.assign(irTail, 0.f);
    }

    size_t count() const override { return weightCount + irTail; }
    int channels() const override { return C; }
    bool selectedUniform=false;
    uint32_t selectedMaxSums=0;
    unsigned selectedArithmetic=0;
    void copyTuningTo(GpuSideBase& destination) const override {
        destination.tuning(selectedUniform,selectedMaxSums);
        if(selectedArithmetic)destination.setArithmetic(selectedArithmetic);
        destination.setStepOptions(deviceLevel,!options.disable_recording_reuse);
    }
    void tuning(bool uniform, uint32_t maxSums) override {
        selectedUniform=uniform;selectedMaxSums=maxSums;
        validationRecordingValid = false;
        stepRecordingValid = false; packedValid = false;
        context.SetUniformWeights(uniform);
        context.SetWeightGradMaxSums(maxSums);
    }
    void profile(bool enabled) override {
        validationRecordingValid = false;
        stepRecordingValid = false; packedValid = false;
        context.ResetKernelTimes();
        context.SetProfiling(enabled);
    }
    double weightGradUs() const override {
        const auto& times = context.GetKernelTimes();
        double us = 0;
        size_t count = 0;
        for (const auto& entry : times) {
            if (entry.first == "conv_weight_grad" || entry.first == "conv_weight_grad_h16") {
                us += entry.second.microseconds;
                count += entry.second.count;
            }
        }
        return count ? us / double(count) : -1.;
    }
    const char* kernelTime(size_t index, double* us, size_t* count) const override {
        const auto& times = context.GetKernelTimes();
        if (index >= times.size()) return nullptr;
        auto it = times.begin();
        std::advance(it, index);
        *us = it->second.microseconds;
        *count = it->second.count;
        return it->first.c_str();
    }
    void clearKernelTimes() override { context.ResetKernelTimes(); }

    auto blocks() { return std::span(context.GetGradientBlocks()).subspan(firstBlock, endBlock - firstBlock); }
    void buildWeightMap() {
        std::vector<float> indices(weightCount);
        std::iota(indices.begin(), indices.end(), 0.f);
        auto it = indices.begin();
        model.SetWeights(it);
        for (const auto& block : blocks())
            for (size_t i = 0; i < block.weights.count; i++)
                weightMap.push_back(size_t(block.weights.host[i]));
        require(weightMap.size() == weightCount, "GPU gradient blocks do not match the weights");
    }
    void setWeights(const float* weights) {
        size_t next = 0;
        for (const auto& block : blocks())
            for (size_t i = 0; i < block.weights.count; i++)
                block.weights.host[i] = weights[weightMap[next++]];
        context.ParametersChanged();
        if (irTail) std::copy_n(weights + weightCount, irTail, pendingTail.begin());
    }
    void readGradient(float* gradient) {
        size_t next = 0;
        for (const auto& block : blocks())
            for (size_t i = 0; i < block.dWeights.count; i++)
                gradient[weightMap[next++]] = block.dWeights.host[i];
        if (deviceFir)
            context.GetHostWords(firGradient, gradient + weightCount, irTail);
        else if (irTail)
            std::copy(pendingDTail.begin(), pendingDTail.end(), gradient + weightCount);
    }
    size_t streamedSamples() const { return size_t(batch) * (inLen + frames); }
    // Reserve the first streamedSamples() words for scratch. Audio cached for
    // the whole job starts after scratch and survives streamed or ESR batches.
    void packData(float* data, const float* inputs, const float* targets) const {
        for (int w = 0; w < batch; w++) {
            float* window = data + size_t(w) * (inLen + frames);
            std::copy_n(inputs + size_t(w) * inLen, inLen, window);
            if (targets)
                std::copy_n(targets + size_t(w) * frames, frames, window + inLen);
            else
                std::fill_n(window + inLen, frames, 0.f);
        }
    }
    bool enablePrefetch() override {
        return context.EnableDataPrefetch(streamedSamples());
    }
    bool prefetch(int slot, const float* inputs, const float* targets) override {
        if (!context.PrefetchData(slot, [&](float* staging) { packData(staging, inputs, targets); }))
            return false;
        uploadSources.at(slot) = {inputs, targets};
        return true;
    }
    void selectPrefetch(int slot) override { selectedUpload = slot; }
    void releasePrefetch(int slot) override {
        context.DiscardPrefetchedData(slot);
        uploadSources.at(slot) = {};
        if (selectedUpload == slot) selectedUpload = -1;
    }
    void selectStreamedOffsets() {
        if (usingResidentOffsets) {
            stepRecordingValid = false;
            context.UploadNow(offsetsTable, streamedOffsets.data(), streamedOffsets.size());
            usingResidentOffsets = false;
        }
        targetShift = uint32_t(inLen);
    }
    void uploadData(const float* inputs, const float* targets) {
        selectStreamedOffsets();
        if (selectedUpload >= 0) {
            const auto& source = uploadSources.at(selectedUpload);
            if (source.inputs == inputs && source.targets == targets) {
                context.UsePrefetchedData(selectedUpload);
                uploadSources.at(selectedUpload) = {};
                selectedUpload = -1;
                return;
            }
        }
        std::vector<float> data(streamedSamples());
        packData(data.data(), inputs, targets);
        context.UploadData(0, data.data(), data.size());
    }
    size_t setTrainingData(const float* data, size_t count, const uint32_t* targets,
                           size_t numTargets, const uint16_t* halfData) override {
        validationRecordingValid = false;
        constexpr uint64_t addressLimit = 1ull << 31;
        require(data && count > 0 && streamedSamples() < addressLimit
                && uint64_t(count) + streamedSamples() * (halfData ? 2 : 1) < addressLimit,
                "invalid resident GPU training data");
        stepRecordingValid = false; packedValid = false;
        residentSamples = 0;
        residentHalf = halfData != nullptr;
        spectraCacheEnabled = false;
        residentSpectraComplete = false;
        targetSpectra.clear();
        const size_t spectraPerWindow = mrStft->GetSpectraFloatsPerWindow();
        const size_t words = halfData ? (count + 1) / 2 : count;
        const size_t start = streamedSamples() + words;
        const auto heap = context.GetDevice().GetInfo().MemoryBytes;
        // Match the upstream cached-target path when VRAM permits. Leave room
        // for the acoustic arena and driver; shrink only on allocation failure.
        const auto cacheBudget = heap / 4;
        size_t cacheCount = 0;
        if (targets && numTargets && frames > 1024) {
            cacheCount = std::min({numTargets, size_t(cacheBudget / sizeof(float)) / spectraPerWindow,
                                   size_t(addressLimit - start - 1) / spectraPerWindow});
        }
        for (;;) {
            try {
                context.CreateData(start + cacheCount * spectraPerWindow);
                break;
            } catch (const std::runtime_error&) {
                if (!cacheCount) throw;
                cacheCount /= 2;
            }
        }
        if (halfData) {
            std::vector<float> packed(words, 0.f);
            std::memcpy(packed.data(), halfData, count * sizeof(uint16_t));
            context.UploadData(streamedSamples(), packed.data(), words);
        } else {
            context.UploadData(streamedSamples(), data, count);
        }
        if (cacheCount) {
            // Launch a bounded group of CPU FFTs at a time, then retain
            // their complex spectra in the same GPU data buffer as the audio.
            constexpr size_t chunkSize = 32;
            std::vector<float> spectra(std::min(cacheCount, chunkSize) * spectraPerWindow);
            for (size_t first = 0; first < cacheCount; first += chunkSize) {
                std::vector<const float*> chunk;
                for (size_t i = first; i < std::min(cacheCount, first + chunkSize); ++i) {
                    require(uint64_t(targets[i]) + frames <= count, "invalid target spectra offset");
                    targetSpectra.emplace(targets[i], uint32_t(start + i * spectraPerWindow));
                    chunk.push_back(data + targets[i]);
                }
                mrStft->ComputeTargetSpectra(chunk, spectra.data());
                context.UploadData(start + first * spectraPerWindow, spectra.data(),
                                   chunk.size() * spectraPerWindow);
            }
        }
        residentSamples = count;
        return cacheCount;
    }
    void useTargetSpectra(bool enabled) override {
        spectraCacheEnabled = enabled && !targetSpectra.empty();
        residentSpectraComplete = false;
        stepRecordingValid = false; packedValid = false;
    }
    void setResidentOffsets(const uint32_t* offsets) {
        require(residentSamples > 0, "resident GPU training data was not uploaded");
        require(offsets, "invalid resident GPU window offsets");
        for (int w = 0; w < batch; w++) {
            require(uint64_t(offsets[2 * w]) + inLen <= residentSamples &&
                    uint64_t(offsets[2 * w + 1]) + frames <= residentSamples,
                    "resident GPU window offset is outside training data");
        }
        if (!usingResidentOffsets) stepRecordingValid = false;
        usingResidentOffsets = true;
        referenceCompatible = referenceShadersEnabled && !residentHalf && !spectraCacheEnabled &&
            !options.mrstft_residual && !irTail;
        const auto streamed = uint32_t(streamedSamples());
        if (referenceCompatible) {
            referenceShift = offsets[1] - offsets[0]; // uint32 wrap is intentional (same as Bolt)
            referenceStarts.resize(batch);
            for (int w = 0; w < batch; ++w) {
                if (offsets[2*w+1] - offsets[2*w] != referenceShift) {
                    referenceCompatible = false;
                    break;
                }
                referenceStarts[w] = streamed + offsets[2*w];
            }
        }
        // The conventional resident route consumes one start per window,
        // not an intermediate pair table. Keep the general format for the
        // optional FP16 audio, FFT cache, IR and mixed-recording paths.
        if (!referenceCompatible) {
            residentOffsets.resize(2 * batch);
            for (size_t i = 0; i < residentOffsets.size(); ++i)
                residentOffsets[i] = residentHalf
                    ? (0x80000000u | uint32_t(2 * streamed + offsets[i]))
                    : uint32_t(streamed + offsets[i]);
        }
        bool allCached = spectraCacheEnabled;
        if (spectraCacheEnabled) {
            residentSpectra.resize(batch);
            for (int w = 0; w < batch; ++w) {
                auto it = targetSpectra.find(offsets[2 * w + 1]);
                residentSpectra[w] = it == targetSpectra.end() ? 0u : it->second;
                allCached = allCached && it != targetSpectra.end();
            }
        }
        if (residentSpectraComplete != allCached) stepRecordingValid = false;
        residentSpectraComplete = allCached;
        targetShift = 0;
    }
    // The upstream fused log-MRSTFT kernel requires every target FFT.
    // Streamed batches and partial caches keep the general split path.
    bool useFullSpectra() const {
        return !options.mrstft_spectral_convergence &&
               !(usingResidentOffsets && spectraCacheEnabled && residentSpectraComplete);
    }
    bool referenceRoute() const { return usingResidentOffsets && referenceCompatible; }
    uint32_t lossOffsets() const { return referenceRoute() ? referenceOffsetsTable : offsetsTable; }
    uint32_t lossShift() const { return referenceRoute() ? referenceShift : targetShift; }
    void refreshResidentOffsets() {
        if (referenceRoute()) context.SetHostWords(referenceOffsetsTable, referenceStarts.data(), referenceStarts.size());
        else context.SetHostWords(offsetsTable, residentOffsets.data(), residentOffsets.size());
        if (spectraCacheEnabled) context.SetHostWords(spectraTable, residentSpectra.data(), residentSpectra.size());
    }
    void recordResidentOffsets() {
        if (referenceRoute()) context.RecordUpload(referenceOffsetsTable, referenceStarts.data(), referenceStarts.size());
        else context.RecordUpload(offsetsTable, residentOffsets.data(), residentOffsets.size());
        if (spectraCacheEnabled)
            context.RecordUpload(spectraTable, residentSpectra.data(), residentSpectra.size());
    }
    void configureResident(size_t sourceCount, const uint32_t* map) override {
        require(!irTail && !residentWeightCount && sourceCount >= weightCount && sourceCount <= 12145,
                "Invalid resident acoustic weight layout");
        std::vector<uint32_t> table;
        size_t index = 0;
        for (const auto& block : blocks())
            for (size_t i = 0; i < block.weights.count; ++i) {
                const uint32_t serialized = uint32_t(weightMap[index++]);
                const uint32_t source = map ? map[serialized] : serialized;
                require(source < sourceCount, "Resident weight index outside source");
                table.insert(table.end(), { source, block.weights.offset + uint32_t(i),
                                            block.dWeights.offset + uint32_t(i) });
            }
        residentWeightTable = context.GetBufferArena().Allocate(table.size());
        residentWeightValues = context.GetBufferArena().Allocate(sourceCount);
        residentWeightCount = sourceCount;
        context.UploadNow(residentWeightTable, table.data(), table.size());
    }

    void residentStep(gpugrad::GpuConditioner& conditioner, const float* inputs,
                      const float* targets, const float* coeffs, bool add, const uint32_t* offsets) override {
        require(residentWeightCount == conditioner.GetWeightCount() && (offsets || (inputs && targets)) && coeffs,
                "Resident acoustic step is not configured");
        require(!options.deterministic, "Resident training is disabled in deterministic mode");
        stepRecordingValid = false; packedValid = false;
        if (offsets) setResidentOffsets(offsets);
        else uploadData(inputs, targets);
        context.SelectRecording(5);
        context.Begin();
        context.RecordCopyFrom(conditioner.GetContext(), conditioner.GetWeightOffset(),
                               residentWeightValues, residentWeightCount);
        struct { uint32_t table, values, destination, count; } push{
            residentWeightTable, residentWeightValues, 0, uint32_t(weightCount) };
        context.Dispatch("resident_weights", {0}, push, gpugrad::NumGroups(weightCount), 1);
        context.RecordZeroGradients();
        if (offsets) recordResidentOffsets();
        recordForward();
        recordWaveform(coeffs);
        const bool level = levelActive(coeffs);
        if (level) recordDeviceLevel(coeffs);
        if (coeffs[3] != 0.f) {
            require(frames > 1024, "Resident MRSTFT needs more than 1024 samples");
            if (!spectralReady) {
                mrStft->EnableConvergence();
                spectralReady = true;
            }
            setMrStftTerm(coeffs);
            mrStft->Record(lossOffsets(), offsets && spectraCacheEnabled ? spectraTable : 0, output, dOutput, lossShift(),
                           batch, 1.0 / batch, useFullSpectra());
        }
        // configureResident requires no IR tail: dRaw aliases dOutput.
        model.Backward(input, dRaw, dInput);
        context.RecordReduceGradients();
        push.count = uint32_t(residentWeightCount);
        context.Dispatch("resident_weights", {3}, push, gpugrad::NumGroups(residentWeightCount), 1);
        push.count = uint32_t(weightCount);
        context.Dispatch("resident_weights", {1}, push, gpugrad::NumGroups(weightCount), 1);
        context.Submit();

        auto& destination = conditioner.GetContext();
        destination.SelectRecording(5);
        destination.Begin();
        const uint32_t offset = add ? conditioner.GetScratchGradientOffset() : conditioner.GetGradientOffset();
        destination.RecordCopyFrom(context, residentWeightValues, offset, residentWeightCount);
        if (add) {
            push.values = offset;
            push.destination = conditioner.GetGradientOffset();
            push.count = uint32_t(residentWeightCount);
            destination.Dispatch("resident_weights", {2}, push, gpugrad::NumGroups(residentWeightCount), 1);
        }
        destination.Submit();
    }

    unsigned arithmeticModes() const override {
        if (options.deterministic || !context.HasHalfMemory() || !context.GetDevice().HasFloat16())
            return 1u;
        return C == 8 ? (context.GetDevice().HasCooperativeMatrix() ? 15u : 7u) : 5u;
    }
    void setArithmetic(unsigned mode) override {
        validationRecordingValid = false;
        require(mode <= 3 && (arithmeticModes() & (1u << mode)), "GPU arithmetic mode unavailable");
        context.SetPackedArithmetic(mode);
        selectedArithmetic=mode;
        stepRecordingValid = false; packedValid = false;
    }
    void setIrMode(bool enabled) override {
        deviceFir = enabled && irTail;
        stepRecordingValid = false; packedValid = false;
    }
    void recordFir(uint32_t operation, const gpugrad::GpuSpan<1>& rawSpan,
                   const gpugrad::GpuSpan<1>& signal) {
        struct { uint32_t raw, rawStride, signal, signalStride, taps, gradient, frames, count, windows; } push = {
            rawSpan.GetOffset(), rawSpan.GetWindowStride(), signal.GetOffset(), signal.GetWindowStride(),
            firTail, firGradient, uint32_t(frames), uint32_t(irTail), uint32_t(batch)};
        const auto columns = operation == 0 ? size_t(frames) : rawFrames;
        context.Dispatch("trainable_fir", {operation}, push,
            operation == 2 ? uint32_t(irTail) : gpugrad::NumGroups(columns),
            operation == 2 ? 1u : uint32_t(batch));
    }
    void recordAcousticBackward(bool download = true) {
        if (deviceFir) {
            recordFir(2, raw, dOutput);
            recordFir(1, dRaw, dOutput);
        }
        model.Backward(input, dRaw, dInput);
        if (download) context.RecordDownloadParameters();
        if (deviceFir) context.RecordDownload(firGradient, irTail);
    }
    void recordForward(uint32_t table = 0) {
        struct { uint32_t offsets, dstOffset, dstStride, numCols; } gather = {
            table ? table : lossOffsets(), input.GetOffset(), input.GetWindowStride(), uint32_t(inLen)};
        if (!table && referenceRoute()) context.Dispatch("gather_windows_reference", {}, gather, gpugrad::NumGroups(inLen), uint32_t(batch));
        else context.Dispatch("gather_windows", {uint32_t(residentHalf && (table || usingResidentOffsets))}, gather, gpugrad::NumGroups(inLen), uint32_t(batch));
        raw.SetZero();
        model.Forward(input, raw);
        if (deviceFir) {
            context.RecordUpload(firTail, pendingTail.data(), irTail);
            recordFir(0, raw, output);
        }
    }
    // After a forward submission: make `output` hold the post-IR prediction.
    void finishForwardHost(float* outputsOrNull) {
        if (irTail && !deviceFir) {
            context.Download(raw, hostA.data());
            for (int w = 0; w < batch; w++)
                cpugrad::DirectFirForward(hostA.data() + size_t(w) * rawFrames, pendingTail.data(), irTail,
                            frames, hostB.data() + size_t(w) * frames);
            context.Upload(output, hostB.data());
            if (outputsOrNull)
                std::copy_n(hostB.data(), size_t(batch) * frames, outputsOrNull);
        } else if (outputsOrNull) {
            context.Download(output, outputsOrNull);
        }
    }
    void recordWaveform(const float* coeffs) {
        const double whole = coeffs[6];
        struct {
            uint32_t offsets, outOffset, outStride, dOutOffset, dOutStride, numCols, targetShift, numActive;
            float scale;
        } push = {lossOffsets(), output.GetOffset(), output.GetWindowStride(),
                  dOutput.GetOffset(), dOutput.GetWindowStride(), uint32_t(frames),
                  lossShift(), uint32_t(batch), float(coeffs[0] * whole)};
        if (coeffs[1] == 0.f) {
            if (referenceRoute()) context.Dispatch("mse_loss_reference", {}, push, gpugrad::NumGroups(frames), uint32_t(batch));
            else context.Dispatch("mse_loss", {uint32_t(residentHalf && usingResidentOffsets)}, push, gpugrad::NumGroups(frames), uint32_t(batch));
        } else {
            struct { decltype(push) base; float emphScale, pre; } esr = {
                push, float(coeffs[1] * whole), coeffs[2]};
            if (referenceRoute()) context.Dispatch("waveform_loss_reference", {}, esr, gpugrad::NumGroups(frames), uint32_t(batch));
            else context.Dispatch("waveform_loss", {uint32_t(residentHalf && usingResidentOffsets)}, esr, gpugrad::NumGroups(frames), uint32_t(batch));
        }
    }
    bool useDeviceLevel(bool level) const {
        return level && (!irTail || deviceFir) && deviceLevel;
    }
    void setStepOptions(bool level, bool reuse) override {
        validationRecordingValid = false;
        deviceLevel = level;
        options.disable_recording_reuse = !reuse;
        stepRecordingValid = false; packedValid = false;
    }
    void recordDeviceLevel(const float* coeffs) {
        std::vector<float> targets(batch);
        for (int w = 0; w < batch; ++w) targets[w] = coeffs[w * PNAM_COEFFS + 5];
        context.RecordUpload(levelTargets, targets.data(), targets.size());
        struct {
            uint32_t outputOffset, outputStride, gradientOffset, gradientStride, targets, frames;
            float scale;
        } push = {output.GetOffset(), output.GetWindowStride(), dOutput.GetOffset(),
                  dOutput.GetWindowStride(), levelTargets, uint32_t(frames), coeffs[4] * coeffs[6]};
        context.Dispatch("level_loss", {}, push, 1, uint32_t(batch));
    }
    void setMrStftTerm(const float* coeffs) {
        cpugrad::LossTerm term = cpugrad::ParseLossSpec(
            options.mrstft_spectral_convergence ? "mrstft:1:sc=1" : "mrstft:1:sc=0").front();
        term.Weight = double(coeffs[3]) * coeffs[6];
        term.Params["floor"] = options.mrstft_floor_dbfs;
        mrStft->SetHalfAudio(residentHalf && usingResidentOffsets);
        mrStft->SetReferenceOffsets(referenceRoute());
        mrStft->SetTerm(term);
    }
    bool levelActive(const float* coeffs) const {
        for (int w = 0; w < batch; w++)
            if (coeffs[w * PNAM_COEFFS + 4] != 0.f) return true;
        return false;
    }
    // Upload the host level gradient into scratch (needs host predictions).
    void prepareLevel(const float* coeffs) {
        context.Download(output, hostA.data());
        std::fill_n(hostB.data(), size_t(batch) * frames, 0.f);
        for (int w = 0; w < batch; w++)
            level_gradient(hostA.data() + size_t(w) * frames, frames,
                           coeffs + w * PNAM_COEFFS, hostB.data() + size_t(w) * frames);
        context.Upload(scratch, hostB.data());
    }
    void recordLevelAdd() {
        gpugrad::RecordElementwise(gpugrad::ElementwiseOp::Add, scratch, dOutput);
    }
    // Backward from dOutput (post-IR) to the summed weight gradient.
    // dOutput must already hold waveform + level + spectral gradient.
    void backwardFromDOutput(float* gradient) {
        if (irTail && !deviceFir) {
            context.Download(dOutput, hostA.data());
            context.Download(raw, hostB.data());
            std::fill(pendingDTail.begin(), pendingDTail.end(), 0.f);
            std::vector<float> dRawHost(size_t(batch) * rawFrames);
            for (int w = 0; w < batch; w++)
                cpugrad::DirectFirBackward(hostB.data() + size_t(w) * rawFrames, pendingTail.data(), irTail,
                             frames, hostA.data() + size_t(w) * frames,
                             dRawHost.data() + size_t(w) * rawFrames, pendingDTail.data());
            context.Upload(dRaw, dRawHost.data());
        }
        context.Begin();
        recordAcousticBackward();
        context.Submit();
        readGradient(gradient);
    }

    void forward(const float* weights, const float* inputs, float* outputs) override {
        stepRecordingValid = false; packedValid = false;
        setWeights(weights);
        context.ZeroGradients();
        uploadData(inputs, nullptr);
        context.SelectRecording(recordingSlot);
        context.Begin();
        recordForward();
        context.Submit();
        finishForwardHost(outputs);
    }
    // Evaluation uses its own offset table and command slot. It must not
    // overwrite the training recording or the training offset table.
    void predict(const float* weights, const float* inputs, const uint32_t* starts, float* outputs) override {
        require(!irTail && weights && outputs && (inputs || starts), "invalid GPU prediction");
        std::vector<uint32_t> offsets = streamedOffsets;
        if (starts) {
            require(residentSamples > 0, "resident prediction data unavailable");
            for (int w = 0; w < batch; ++w) {
                require(uint64_t(starts[w]) + inLen <= residentSamples, "resident prediction window outside audio");
                offsets[2*w] = residentHalf
                    ? (0x80000000u | uint32_t(2 * streamedSamples() + starts[w]))
                    : uint32_t(streamedSamples() + starts[w]);
            }
        } else {
            // Reserve only scratch; never modify the resident audio or the
            // offsets used by cached training commands.
            std::vector<float> data(streamedSamples());
            packData(data.data(), inputs, nullptr);
            context.UploadData(0, data.data(), data.size());
        }
        setWeights(weights);
        context.SelectRecording(6 + recordingSlot);
        if (!options.disable_recording_reuse && validationRecordingValid && context.CanResubmit()) {
            context.SetHostWords(validationOffsetsTable, offsets.data(), offsets.size());
            context.Resubmit();
        } else {
            context.Begin();
            context.RecordUpload(validationOffsetsTable, offsets.data(), offsets.size());
            recordForward(validationOffsetsTable);
            context.RecordDownload(output.GetOffset(), size_t(batch - 1) * output.GetWindowStride() + frames);
            context.Submit();
            validationRecordingValid = !options.disable_recording_reuse;
        }
        for (int w = 0; w < batch; ++w)
            context.GetHostWords(output.GetOffset() + w * output.GetWindowStride(),
                                 outputs + size_t(w) * frames, frames);
    }

    void backward(const float* weights, const float* inputs, const float* error,
                  float* gradient) override {
        // Re-run the forward so activations match these weights/inputs.
        forward(weights, inputs, nullptr);
        context.Upload(dOutput, error);
        backwardFromDOutput(gradient);
    }

    // Append a complete acoustic step to the pair's recording.
    void recordPacked(const float* coeffs, bool resident) {
        stepRecordingValid = false; packedValid = false;
        if (resident) recordResidentOffsets();
        recordForward();
        recordWaveform(coeffs);
        if (levelActive(coeffs)) recordDeviceLevel(coeffs);
        if (coeffs[3] != 0.f) {
            setMrStftTerm(coeffs);
            if (!spectralReady) {
                mrStft->EnableConvergence();
                spectralReady = true;
            }
            mrStft->Record(lossOffsets(), resident && spectraCacheEnabled ? spectraTable : 0,
                           output, dOutput, lossShift(), batch, 1.0 / batch,
                           useFullSpectra());
        }
        recordAcousticBackward(false);
    }

    void step(const float* weights, const float* inputs, const float* targets,
              const float* coeffs, float* gradient, float* outputsOrNull) override {
        const bool level = levelActive(coeffs);
        setWeights(weights);
        context.ZeroGradients();
        uploadData(inputs, targets);
        context.SelectRecording(recordingSlot);
        if ((!level || useDeviceLevel(level)) && (!irTail || deviceFir)) {
            // The recording includes the parameter upload. Refresh its host
            // staging and data each step, then reuse the same command buffer
            // while the loss constants and kernel configuration are unchanged.
            if (!level && !irTail && recordingSlot == 0 && !options.disable_recording_reuse && stepRecordingValid && context.CanResubmit() &&
                std::equal(stepRecordingCoeffs.begin(), stepRecordingCoeffs.end(), coeffs)) {
                context.Resubmit();
                if (outputsOrNull) context.Download(output, outputsOrNull);
                readGradient(gradient);
                return;
            }
            stepRecordingValid = false; packedValid = false;
            context.Begin();
            recordForward();
            recordWaveform(coeffs);
            if (level) recordDeviceLevel(coeffs);
            if (coeffs[3] != 0.f) {
                setMrStftTerm(coeffs);
                if (!spectralReady) {
                    mrStft->EnableConvergence();
                    spectralReady = true;
                }
                mrStft->Record(offsetsTable, 0, output, dOutput, targetShift,
                               batch, 1.0 / batch, useFullSpectra());
            }
            recordAcousticBackward();
            context.Submit();
            std::copy_n(coeffs, PNAM_COEFFS, stepRecordingCoeffs.begin());
            stepRecordingValid = !level && !irTail;
            if (outputsOrNull) context.Download(output, outputsOrNull);
            readGradient(gradient);
            return;
        }
        // Host phases for level / IR around the same kernels.
        stepRecordingValid = false; packedValid = false;
        context.Begin();
        recordForward();
        context.Submit();
        finishForwardHost(outputsOrNull);
        if (level && !useDeviceLevel(level)) prepareLevel(coeffs);
        context.Begin();
        recordWaveform(coeffs);
        if (useDeviceLevel(level)) recordDeviceLevel(coeffs);
        else if (level) recordLevelAdd();
        if (coeffs[3] != 0.f) {
            setMrStftTerm(coeffs);
            if (!spectralReady) {
                mrStft->EnableConvergence();
                spectralReady = true;
            }
            mrStft->Record(offsetsTable, 0, output, dOutput, targetShift,
                           batch, 1.0 / batch, useFullSpectra());
        }
        context.Submit();
        backwardFromDOutput(gradient);
    }

    void stepResident(const float* weights, const uint32_t* offsets,
                      const float* coeffs, float* gradient, size_t* recordingHint) override {
        const auto started = GpuStepTiming::Clock::now();
        require(offsets && coeffs && gradient, "invalid resident GPU step arguments");
        const bool level = levelActive(coeffs);
        setWeights(weights);
        context.ZeroGradients();
        setResidentOffsets(offsets);
        context.SelectRecording(recordingSlot);
        if ((!level || useDeviceLevel(level)) && (!irTail || deviceFir)) {
            const bool reuse = !level && !irTail && recordingSlot == 0 && !options.disable_recording_reuse;
            if (!stepRecordingValid || !reuse) {
                residentRecordings.clear();
                nextResidentRecording = 0;
            }
            size_t slot = 0;
            bool found = false;
            if (reuse) {
                const auto reference = referenceRoute();
                const auto shift = lossShift();
                const auto fullSpectra = useFullSpectra();
                const auto matches = [&](size_t i) {
                    const auto& key = residentRecordings[i];
                    return key.reference == reference && key.shift == shift &&
                        key.fullSpectra == fullSpectra &&
                        std::equal(key.coeffs.begin(), key.coeffs.end(), coeffs);
                };
                // A native capture normally reuses its own slot. Validate the
                // hint even after eviction or a generic-path invalidation.
                if (recordingHint && *recordingHint < residentRecordings.size() &&
                    matches(*recordingHint)) {
                    slot = *recordingHint;
                    found = true;
                } else {
                    for (; slot < residentRecordings.size(); ++slot)
                        if (matches(slot)) { found = true; break; }
                }
                if (!found) {
                    ResidentRecording key{referenceRoute(), useFullSpectra(), lossShift(), {}};
                    std::copy_n(coeffs, PNAM_COEFFS, key.coeffs.begin());
                    if (residentRecordings.size() < residentRecordingLimit) {
                        slot = residentRecordings.size();
                        residentRecordings.push_back(key);
                    } else {
                        slot = nextResidentRecording++ % residentRecordings.size();
                        residentRecordings[slot] = key;
                    }
                }
                if (recordingHint) *recordingHint = slot;
                context.SelectRecording(16 + slot);
            }
            if (found && context.CanResubmit()) {
                refreshResidentOffsets();
                const auto ready = GpuStepTiming::Clock::now();
                timings.gpu += context.Resubmit() / 1000.;
                const auto done = GpuStepTiming::Clock::now();
                readGradient(gradient);
                timings.write += GpuStepTiming::ms(started, ready);
                timings.submit += GpuStepTiming::ms(ready, done);
                timings.read += GpuStepTiming::ms(done, GpuStepTiming::Clock::now());
                timings.count++; timings.reused++;
                return;
            }
            const auto ready = GpuStepTiming::Clock::now();
            stepRecordingValid = false; packedValid = false;
            context.Begin();
            recordResidentOffsets();
            recordForward();
            recordWaveform(coeffs);
            if (level) recordDeviceLevel(coeffs);
            if (coeffs[3] != 0.f) {
                setMrStftTerm(coeffs);
                if (!spectralReady) {
                    mrStft->EnableConvergence();
                    spectralReady = true;
                }
                mrStft->Record(lossOffsets(), spectraCacheEnabled ? spectraTable : 0, output, dOutput, lossShift(),
                               batch, 1.0 / batch, useFullSpectra());
            }
            recordAcousticBackward();
            const auto built = GpuStepTiming::Clock::now();
            timings.gpu += context.Submit() / 1000.;
            const auto done = GpuStepTiming::Clock::now();
            stepRecordingValid = reuse;
            readGradient(gradient);
            timings.write += GpuStepTiming::ms(started, ready);
            timings.record += GpuStepTiming::ms(ready, built);
            timings.submit += GpuStepTiming::ms(built, done);
            timings.read += GpuStepTiming::ms(done, GpuStepTiming::Clock::now());
            timings.count++;
            return;
        }
        stepRecordingValid = false; packedValid = false;
        context.Begin();
        recordResidentOffsets();
        recordForward();
        context.Submit();
        finishForwardHost(nullptr);
        if (level && !useDeviceLevel(level)) prepareLevel(coeffs);
        context.Begin();
        recordWaveform(coeffs);
        if (useDeviceLevel(level)) recordDeviceLevel(coeffs);
        else if (level) recordLevelAdd();
        if (coeffs[3] != 0.f) {
            setMrStftTerm(coeffs);
            if (!spectralReady) {
                mrStft->EnableConvergence();
                spectralReady = true;
            }
            mrStft->Record(lossOffsets(), spectraCacheEnabled ? spectraTable : 0, output, dOutput, lossShift(),
                           batch, 1.0 / batch, useFullSpectra());
        }
        context.Submit();
        backwardFromDOutput(gradient);
    }

    void stepBeginResident(const float* weights, const uint32_t* offsets,
                           const float* coeffs, int totalBatch, float* norms) override {
        stepRecordingValid = false; packedValid = false;
        if (!spectralReady) {
            mrStft->EnableConvergence();
            spectralReady = true;
        }
        const bool level = levelActive(coeffs);
        setWeights(weights);
        context.ZeroGradients();
        setResidentOffsets(offsets);
        context.SelectRecording(recordingSlot);
        std::copy_n(coeffs, PNAM_COEFFS, pendingCoeffs.begin());
        pendingTotal = totalBatch;
        pending = true;
        if ((!level || useDeviceLevel(level)) && (!irTail || deviceFir)) {
            context.Begin();
            recordResidentOffsets();
            recordForward();
            recordWaveform(coeffs);
            if (level) recordDeviceLevel(coeffs);
            setMrStftTerm(coeffs);
            mrStft->RecordNorms(lossOffsets(), output, lossShift(), 1.0 / totalBatch,
                                spectraCacheEnabled ? spectraTable : 0);
            context.Submit();
        } else {
            context.Begin();
            recordResidentOffsets();
            recordForward();
            context.Submit();
            finishForwardHost(nullptr);
            if (level && !useDeviceLevel(level)) prepareLevel(coeffs);
            context.Begin();
            recordWaveform(coeffs);
            if (useDeviceLevel(level)) recordDeviceLevel(coeffs);
            else if (level) recordLevelAdd();
            setMrStftTerm(coeffs);
            mrStft->RecordNorms(lossOffsets(), output, lossShift(), 1.0 / totalBatch,
                                spectraCacheEnabled ? spectraTable : 0);
            context.Submit();
        }
        mrStft->GetNorms(norms);
    }

    void stepBegin(const float* weights, const float* inputs, const float* targets,
                   const float* coeffs, int totalBatch, float* norms) override {
        stepRecordingValid = false; packedValid = false;
        if (!spectralReady) {
            mrStft->EnableConvergence();
            spectralReady = true;
        }
        const bool level = levelActive(coeffs);
        setWeights(weights);
        context.ZeroGradients();
        uploadData(inputs, targets);
        context.SelectRecording(recordingSlot);
        std::copy_n(coeffs, PNAM_COEFFS, pendingCoeffs.begin());
        pendingTotal = totalBatch;
        pending = true;
        if ((!level || useDeviceLevel(level)) && (!irTail || deviceFir)) {
            context.Begin();
            recordForward();
            recordWaveform(coeffs);
            if (level) recordDeviceLevel(coeffs);
            setMrStftTerm(coeffs);
            mrStft->RecordNorms(offsetsTable, output, targetShift, 1.0 / totalBatch);
            context.Submit();
        } else {
            context.Begin();
            recordForward();
            context.Submit();
            finishForwardHost(nullptr);
            if (level && !useDeviceLevel(level)) prepareLevel(coeffs);
            context.Begin();
            recordWaveform(coeffs);
            if (useDeviceLevel(level)) recordDeviceLevel(coeffs);
            else if (level) recordLevelAdd();
            setMrStftTerm(coeffs);
            mrStft->RecordNorms(offsetsTable, output, targetShift, 1.0 / totalBatch);
            context.Submit();
        }
        mrStft->GetNorms(norms);
    }
    void stepFinish(const float* globalNorms, float* gradient) override {
        require(pending, "pnam_gpu_step_finish without pnam_gpu_step_begin");
        pending = false;
        context.SelectRecording(recordingSlot);
        mrStft->SetNorms(globalNorms);
        if (pendingCoeffs[3] != 0.f) {
            context.Begin();
            setMrStftTerm(pendingCoeffs.data());
            mrStft->RecordRest(dOutput, 1.0 / pendingTotal, pendingTotal);
            if (!irTail || deviceFir) {
                recordAcousticBackward();
                context.Submit();
                readGradient(gradient);
                return;
            }
            context.Submit();
        }
        backwardFromDOutput(gradient);
    }
};

}  // namespace
#endif  // PNAM_CPUGRAD_NO_GPU

#ifndef PNAM_CPUGRAD_NO_GPU
#include "GpuAdam.h"
#include "GpuConditioner.h"
namespace {

class GpuAdamSession {
public:
    GpuAdamSession(gpugrad::GpuDevice& device, const std::vector<size_t>& counts,
                   const std::vector<float>& scales)
        : context(device, 1, parameterCapacity(counts), stateCapacity(counts)) {
        require(!counts.empty() && counts.size() == scales.size(),
                "GPU Adam needs matching non-empty parameter blocks and scales");
        size_t offset = 0;
        for (size_t i = 0; i < counts.size(); ++i) {
            require(counts[i] > 0 && counts[i] <= std::numeric_limits<uint32_t>::max(),
                    "GPU Adam parameter block has an invalid size");
            require(std::isfinite(scales[i]) && scales[i] >= 0.f,
                    "GPU Adam parameter block has an invalid learning-rate scale");
            weights.push_back(context.AllocateParameters(counts[i]));
            gradients.push_back(context.AllocateParameters(counts[i]));
            context.AddWeightGradient(weights.back(), gradients.back(), scales[i]);
            offsets.push_back(offset);
            offset += counts[i];
        }
        adam = std::make_unique<gpugrad::GpuAdam>(context);
    }

    void update(const float* w, const float* g, const float* scales, size_t step,
                float learningRate, float gradientScale, float decay, float* updated, bool decoupled = true) {
        require(updated, "GPU Adam update has no destination");
        start(w, g, scales, step, learningRate, gradientScale, decay, decoupled);
        finish(updated);
    }

    void start(const float* w, const float* g, const float* scales, size_t step,
               float learningRate, float gradientScale, float decay, bool decoupled = true) {
        require(!pending && w && g && scales && step > 0,
                "GPU Adam update has a missing argument");
        require(std::isfinite(learningRate) && learningRate >= 0.f &&
                std::isfinite(gradientScale) && gradientScale >= 0.f &&
                std::isfinite(decay) && decay >= 0.f,
                "GPU Adam update has invalid settings");
        for (size_t i = 0; i < weights.size(); ++i) {
            const size_t n = weights[i].count;
            require(std::isfinite(scales[i]) && scales[i] >= 0.f,
                    "GPU Adam update has an invalid learning-rate scale");
            std::copy_n(w + offsets[i], n, weights[i].host);
            std::copy_n(g + offsets[i], n, gradients[i].host);
        }
        context.ParametersChanged();
        context.Begin();
        adam->SetLearningRateScales(std::span<const float>(scales, weights.size()));
        adam->SetStep(step, learningRate, gradientScale, decay, .9f, .999f, 1e-8f, decoupled);
        adam->Record();
        context.RecordDownloadParameters();
        context.SubmitStart();
        pending = true;
    }

    void finish(float* updated) {
        require(updated && pending, "GPU Adam needs a pending update and a destination");
        context.Finish();
        pending = false;
        for (size_t i = 0; i < weights.size(); ++i)
            std::copy_n(weights[i].host, weights[i].count, updated + offsets[i]);
    }

    void setState(const float* state) {
        require(state && !pending, "GPU Adam state cannot be set while an update is pending");
        size_t offset = 0;
        for (size_t i = 0; i < weights.size(); ++i) {
            const size_t n = 2 * weights[i].count;
            adam->SetState(i, std::span<const float>(state + offset, n));
            offset += n;
        }
    }

    void getState(float* state) {
        require(state && !pending, "GPU Adam state cannot be read while an update is pending");
        context.Begin();
        adam->RecordStateDownload();
        context.Submit();
        size_t offset = 0;
        for (size_t i = 0; i < weights.size(); ++i) {
            const auto block = adam->ReadState(i);
            std::copy(block.begin(), block.end(), state + offset);
            offset += block.size();
        }
    }

private:
    static size_t parameterCapacity(const std::vector<size_t>& counts) {
        size_t total = 0;
        for (size_t n : counts) total += 2 * n;
        // GpuTrainingContext aligns every parameter block; leave ample room
        // for device-specific uniform-buffer alignment without changing data.
        return total + 512 * counts.size() + 16;
    }
    static size_t stateCapacity(const std::vector<size_t>& counts) {
        size_t total = 48;  // GpuAdam settings and alignment slack
        for (size_t n : counts) total += (2 * n + 15) & ~size_t(15);
        return total;
    }

    gpugrad::GpuTrainingContext context;
    std::vector<gpugrad::GpuParameters> weights, gradients;
    std::vector<size_t> offsets;
    std::unique_ptr<gpugrad::GpuAdam> adam;
    bool pending = false;
};


}  // namespace
#endif

struct PNAM_HIDDEN PnamGpuEngine {
    PnamGpuOptions options{};
    std::string deviceName, driverName;
#ifndef PNAM_CPUGRAD_NO_GPU
    std::unique_ptr<gpugrad::GpuDevice> device;
    std::vector<std::unique_ptr<GpuSideBase>> sides;
    std::vector<std::unique_ptr<GpuSideBase>> singleSides;  // batch-1, lazy
    std::vector<std::array<int, 3>> sideConfig;             // channels, activation, irTaps
    std::vector<float> sideHeadScale;
    std::unique_ptr<GpuAdamSession> gpuAdam;
    std::unique_ptr<gpugrad::GpuConditioner> gpuConditioner, alternateConditioner;
    int conditionerSlot = 0;
    int residentSide = -1, residentLite = -1;
    int alternateResidentSide = -1, alternateResidentLite = -1;
    bool packed = false;
    struct PackedRecording { bool resident, liteFullSpectra, fullFullSpectra, reference; uint32_t shift; std::array<float, PNAM_COEFFS> coeffs; };
    std::vector<PackedRecording> packedRecordings;
    size_t nextPackedRecording = 0, packedRecordingLimit = 16;
#endif
    std::vector<std::vector<float>> storedWeights;
    // Last forward belongs to the acoustic model, not to the Vulkan context.
    struct ForwardState { bool valid = false, perWindow = false; std::vector<float> weights, inputs; };
    std::vector<ForwardState> forwards;
};

namespace {

#ifndef PNAM_CPUGRAD_NO_GPU
GpuSideBase& sideAt(PnamGpuEngine* e, int side) {
    require(e && side >= 0 && side < int(e->sides.size()), "invalid GPU side");
    return *e->sides[side];
}
GpuSideBase& singleSideAt(PnamGpuEngine* e, int side) {
    (void)sideAt(e, side);
    if (!e->singleSides[side]) {
        const auto [channels, activation, irTaps] = e->sideConfig[side];
        if (channels == 3)
            e->singleSides[side] = std::make_unique<GpuSide<3>>(
                *e->device, e->options, 1, e->sideHeadScale[side], activation, irTaps);
        else
            e->singleSides[side] = std::make_unique<GpuSide<8>>(
                *e->device, e->options, 1, e->sideHeadScale[side], activation, irTaps);
    }
    return *e->singleSides[side];
}
const float* resolveWeights(PnamGpuEngine* e, int side, const float* weights) {
    if (weights) return weights;
    require(side >= 0 && side < int(e->storedWeights.size()) && !e->storedWeights[side].empty(),
            "no weights given and none stored for this side (pnam_gpu_set_weights)");
    return e->storedWeights[side].data();
}
size_t sideInputLength(PnamGpuEngine* e, int side) {
    return size_t(e->options.frames) + PNAM_RECEPTIVE_FIELD +
           (e->sideConfig[side][2] ? e->sideConfig[side][2] - 1 : 0);
}
int finishStepStatus(PnamGpuEngine* e, const float* gradient, size_t count, double* stats,
                     const float* preds, const float* targets) {
    if (stats && preds && targets)
        fill_stats(preds, targets, e->options.batch, e->options.frames,
                   e->options.mrstft_floor_dbfs, e->options.mrstft_residual,
                   e->options.mrstft_spectral_convergence,
                   gradient, count, stats);
    if (!stats && !e->options.check_nonfinite) return PNAM_OK;
    size_t bad = 0;
    pnam_grad_norm_sq(gradient, count, &bad);
    if (stats && !(preds && targets)) {
        stats[0] = stats[1] = 0;
        stats[2] = pnam_grad_norm_sq(gradient, count, &bad);
        stats[3] = double(bad);
    }
    if (e->options.check_nonfinite && bad)
        return fail("non-finite gradient (" + std::to_string(bad) + " values)",
                    PNAM_ERR_NONFINITE);
    return PNAM_OK;
}
#endif

}  // namespace

extern "C" {

PNAM_PUBLIC PnamGpuEngine* pnam_gpu_create_ex(const PnamGpuOptions* options) {
    try {
        g_error.clear();
        require(options && options->struct_size >=
                    offsetof(PnamGpuOptions, mrstft_spectral_convergence),
                "pnam_gpu_create_ex: options missing or too small");
        require(options->batch > 0 && options->frames > 0, "GPU batch/frames must be positive");
        require(isFinite(options->mrstft_floor_dbfs) &&
                options->mrstft_floor_dbfs >= -300.f && options->mrstft_floor_dbfs <= 0.f,
                "MR-STFT floor must be in [-300, 0] dBFS");
        auto e = std::make_unique<PnamGpuEngine>();
        e->options.mrstft_spectral_convergence = 1;  // historical loss
        std::memcpy(&e->options, options,
                    std::min<size_t>(options->struct_size, sizeof(PnamGpuOptions)));
#ifndef PNAM_CPUGRAD_NO_GPU
        e->device = std::make_unique<gpugrad::GpuDevice>(
            false, false, options->device_index, e->options.transfer_queue != 0);
        e->deviceName = e->device->GetName();
        e->driverName = e->device->GetInfo().Driver;
#else
        throw std::runtime_error("built without gpugrad/Vulkan (PNAM_CPUGRAD_NO_GPU)");
#endif
        return e.release();
    } catch (const std::exception& ex) {
        g_error = ex.what();
        return nullptr;
    }
}
PNAM_PUBLIC PnamGpuEngine* pnam_gpu_create(int batch, int frames, int half, int device_index) {
    PnamGpuOptions options{};
    options.struct_size = sizeof(options);
    options.batch = batch;
    options.frames = frames;
    options.half = half;
    options.device_index = device_index;
    options.mrstft_floor_dbfs = -300.f;
    options.mrstft_spectral_convergence = 1;
    return pnam_gpu_create_ex(&options);
}
PNAM_PUBLIC void pnam_gpu_destroy(PnamGpuEngine* e) { delete e; }
PNAM_PUBLIC const char* pnam_gpu_device_name(PnamGpuEngine* e) {
    return e ? e->deviceName.c_str() : "";
}
PNAM_PUBLIC const char* pnam_gpu_driver_name(PnamGpuEngine* e) {
    return e ? e->driverName.c_str() : "";
}
PNAM_PUBLIC int pnam_gpu_enable_prefetch(PnamGpuEngine* e, int side) {
#ifndef PNAM_CPUGRAD_NO_GPU
    return guard([&] { return int(sideAt(e, side).enablePrefetch()); });
#else
    (void)e; (void)side;
    return 0;
#endif
}
PNAM_PUBLIC int pnam_gpu_prefetch(PnamGpuEngine* e, int side, int slot,
                                  const float* inputs, const float* targets) {
#ifndef PNAM_CPUGRAD_NO_GPU
    return guard([&] {
        require(slot >= 0 && slot < 2 && inputs && targets, "invalid GPU upload batch");
        return int(sideAt(e, side).prefetch(slot, inputs, targets));
    });
#else
    (void)e; (void)side; (void)slot; (void)inputs; (void)targets;
    return 0;
#endif
}
PNAM_PUBLIC int pnam_gpu_select_prefetch(PnamGpuEngine* e, int side, int slot) {
#ifndef PNAM_CPUGRAD_NO_GPU
    return guard([&] {
        require(slot >= 0 && slot < 2, "invalid GPU upload slot");
        sideAt(e, side).selectPrefetch(slot);
        return PNAM_OK;
    });
#else
    (void)e; (void)side; (void)slot;
    return PNAM_ERR;
#endif
}
PNAM_PUBLIC int pnam_gpu_release_prefetch(PnamGpuEngine* e, int side, int slot) {
#ifndef PNAM_CPUGRAD_NO_GPU
    return guard([&] {
        require(slot >= 0 && slot < 2, "invalid GPU upload slot");
        sideAt(e, side).releasePrefetch(slot);
        return PNAM_OK;
    });
#else
    (void)e; (void)side; (void)slot;
    return PNAM_ERR;
#endif
}
PNAM_PUBLIC int pnam_gpu_select_conditioner(PnamGpuEngine* e, int side) {
    return guard([&]() -> int {
#ifndef PNAM_CPUGRAD_NO_GPU
        require(e && e->packed && (side == 0 || side == 1), "invalid packed conditioner side");
        if (e->conditionerSlot != side) {
            e->gpuConditioner.swap(e->alternateConditioner);
            std::swap(e->residentSide, e->alternateResidentSide);
            std::swap(e->residentLite, e->alternateResidentLite);
            e->conditionerSlot = side;
        }
        return PNAM_OK;
#else
        (void)e; (void)side;
        return fail("built without gpugrad/Vulkan");
#endif
    });
}
PNAM_PUBLIC int pnam_gpu_hyper_create(PnamGpuEngine* e, int count,
                                      const int* widths, int num_widths, float slope,
                                      const float* anchor, const PnamHyperTarget* targets,
                                      int num_targets) {
    return guard([&]() -> int {
        require(e && count > 0 && widths && num_widths >= 2 && anchor && targets &&
                num_targets > 0, "pnam_gpu_hyper_create: invalid argument");
#ifndef PNAM_CPUGRAD_NO_GPU
        require(!e->gpuConditioner, "pnam_gpu_hyper_create: conditioner already exists");
        std::vector<int> shape(widths, widths + num_widths);
        e->gpuConditioner = std::make_unique<gpugrad::GpuConditioner>(
            *e->device, false, count, shape, slope, anchor, targets, num_targets,
            nullptr, nullptr, 0, nullptr, nullptr, 0);
        return PNAM_OK;
#else
        (void)slope; (void)anchor; (void)targets; (void)num_targets;
        return fail("built without gpugrad/Vulkan (PNAM_CPUGRAD_NO_GPU)");
#endif
    });
}
PNAM_PUBLIC int pnam_gpu_film_create(PnamGpuEngine* e, int count,
                                     const int* widths, int num_widths, float slope,
                                     const int* gamma_index, const int* gamma_slot, int num_gamma,
                                     const int* beta_index, const int* beta_slot, int num_beta) {
    return guard([&]() -> int {
        require(e && count > 0 && widths && num_widths >= 2,
                "pnam_gpu_film_create: invalid argument");
#ifndef PNAM_CPUGRAD_NO_GPU
        require(!e->gpuConditioner, "pnam_gpu_film_create: conditioner already exists");
        std::vector<int> shape(widths, widths + num_widths);
        e->gpuConditioner = std::make_unique<gpugrad::GpuConditioner>(
            *e->device, true, count, shape, slope, nullptr, static_cast<const PnamHyperTarget*>(nullptr), 0,
            gamma_index, gamma_slot, num_gamma, beta_index, beta_slot, num_beta);
        return PNAM_OK;
#else
        (void)slope; (void)gamma_index; (void)gamma_slot; (void)num_gamma;
        (void)beta_index; (void)beta_slot; (void)num_beta;
        return fail("built without gpugrad/Vulkan (PNAM_CPUGRAD_NO_GPU)");
#endif
    });
}
PNAM_PUBLIC int pnam_gpu_conditioner_forward(PnamGpuEngine* e, const float* base,
                                             const float* conditioner_params,
                                             const float* controls, float* weights) {
    return guard([&]() -> int {
        require(e && base && conditioner_params && controls && weights,
                "pnam_gpu_conditioner_forward: invalid argument");
#ifndef PNAM_CPUGRAD_NO_GPU
        require(bool(e->gpuConditioner), "pnam_gpu_conditioner_forward: no conditioner");
        e->gpuConditioner->forward(base, conditioner_params, controls, weights);
        return PNAM_OK;
#else
        return fail("built without gpugrad/Vulkan (PNAM_CPUGRAD_NO_GPU)");
#endif
    });
}
PNAM_PUBLIC int pnam_gpu_conditioner_backward(PnamGpuEngine* e,
                                              const float* gradient_weights,
                                              float* gradient_base,
                                              float* gradient_params) {
    return guard([&]() -> int {
        require(e && gradient_weights && gradient_base && gradient_params,
                "pnam_gpu_conditioner_backward: invalid argument");
#ifndef PNAM_CPUGRAD_NO_GPU
        require(bool(e->gpuConditioner), "pnam_gpu_conditioner_backward: no conditioner");
        e->gpuConditioner->backward(gradient_weights, gradient_base, gradient_params);
        return PNAM_OK;
#else
        return fail("built without gpugrad/Vulkan (PNAM_CPUGRAD_NO_GPU)");
#endif
    });
}
PNAM_PUBLIC size_t pnam_gpu_data_budget(PnamGpuEngine* e, int side) {
#ifndef PNAM_CPUGRAD_NO_GPU
    try {
        sideAt(e, side);
        if (!e->device || e->device->GetInfo().MemoryBytes == 0) return 0;
        // Try the entire resident dataset like Bolt; allocation failure is
        // handled by the caller's progressively smaller capture caches.
        // Packed Full+Lite have one shared data buffer. The previous side
        // count incorrectly halved their audio budget even though the audio is
        // only allocated once. Independent resident sides still have separate
        // data buffers (including the additional FiLM Lite side).
        const size_t dataBuffers = e->packed ? 1 : std::max<size_t>(1, e->sides.size());
        return size_t(std::min<uint64_t>(e->device->GetMaxBufferBytes(),
            e->device->GetInfo().MemoryBytes / dataBuffers));
    } catch (...) { return 0; }
#else
    (void)e; (void)side;
    return 0;
#endif
}
PNAM_PUBLIC int pnam_gpu_adam_create(PnamGpuEngine* e, size_t block_count,
                                     const size_t* block_sizes,
                                     const float* learning_rate_scales) {
    return guard([&]() -> int {
        require(e && block_count && block_sizes && learning_rate_scales,
                "pnam_gpu_adam_create: invalid argument");
#ifndef PNAM_CPUGRAD_NO_GPU
        require(!e->gpuAdam, "pnam_gpu_adam_create: optimizer already exists");
        std::vector<size_t> counts(block_sizes, block_sizes + block_count);
        std::vector<float> scales(learning_rate_scales, learning_rate_scales + block_count);
        e->gpuAdam = std::make_unique<GpuAdamSession>(*e->device, counts, scales);
        return PNAM_OK;
#else
        (void)block_count; (void)block_sizes; (void)learning_rate_scales;
        return fail("built without gpugrad/Vulkan (PNAM_CPUGRAD_NO_GPU)");
#endif
    });
}
PNAM_PUBLIC int pnam_gpu_adam_update(PnamGpuEngine* e, const float* weights,
                                     const float* gradients,
                                     const float* learning_rate_scales,
                                     size_t timestep, float learning_rate,
                                     float gradient_scale, float weight_decay,
                                     float* updated_weights) {
    return guard([&]() -> int {
        require(e && weights && gradients && learning_rate_scales && updated_weights,
                "pnam_gpu_adam_update: invalid argument");
#ifndef PNAM_CPUGRAD_NO_GPU
        require(bool(e->gpuAdam), "pnam_gpu_adam_update: optimizer was not created");
        e->gpuAdam->update(weights, gradients, learning_rate_scales, timestep,
                           learning_rate, gradient_scale, weight_decay, updated_weights);
        return PNAM_OK;
#else
        (void)timestep; (void)learning_rate; (void)gradient_scale; (void)weight_decay;
        return fail("built without gpugrad/Vulkan (PNAM_CPUGRAD_NO_GPU)");
#endif
    });
}
PNAM_PUBLIC int pnam_gpu_adam_start(PnamGpuEngine* e, const float* weights,
                                    const float* gradients, const float* learning_rate_scales,
                                    size_t timestep, float learning_rate,
                                    float gradient_scale, float weight_decay) {
#ifndef PNAM_CPUGRAD_NO_GPU
    return guard([&] {
        require(e && e->gpuAdam, "GPU Adam was not configured");
        e->gpuAdam->start(weights, gradients, learning_rate_scales, timestep,
                          learning_rate, gradient_scale, weight_decay);
        return PNAM_OK;
    });
#else
    (void)e; (void)weights; (void)gradients; (void)learning_rate_scales;
    (void)timestep; (void)learning_rate; (void)gradient_scale; (void)weight_decay;
    return fail("built without gpugrad/Vulkan (PNAM_CPUGRAD_NO_GPU)");
#endif
}
// Versioned entry points retain the original AdamW ABI for old clients.
PNAM_PUBLIC int pnam_gpu_adam_update_mode(PnamGpuEngine* e, const float* weights,
                                         const float* gradients, const float* learning_rate_scales,
                                         size_t timestep, float learning_rate,
                                         float gradient_scale, float weight_decay, int adamw,
                                         float* updated_weights) {
#ifndef PNAM_CPUGRAD_NO_GPU
    return guard([&] {
        require(e && e->gpuAdam && (adamw == 0 || adamw == 1), "GPU Adam mode unavailable");
        e->gpuAdam->update(weights, gradients, learning_rate_scales, timestep,
                           learning_rate, gradient_scale, weight_decay, updated_weights, adamw != 0);
        return PNAM_OK;
    });
#else
    (void)e; (void)weights; (void)gradients; (void)learning_rate_scales;
    (void)timestep; (void)learning_rate; (void)gradient_scale; (void)weight_decay;
    (void)adamw; (void)updated_weights;
    return fail("built without gpugrad/Vulkan (PNAM_CPUGRAD_NO_GPU)");
#endif
}
PNAM_PUBLIC int pnam_gpu_adam_start_mode(PnamGpuEngine* e, const float* weights,
                                        const float* gradients, const float* learning_rate_scales,
                                        size_t timestep, float learning_rate,
                                        float gradient_scale, float weight_decay, int adamw) {
#ifndef PNAM_CPUGRAD_NO_GPU
    return guard([&] {
        require(e && e->gpuAdam && (adamw == 0 || adamw == 1), "GPU Adam mode unavailable");
        e->gpuAdam->start(weights, gradients, learning_rate_scales, timestep,
                          learning_rate, gradient_scale, weight_decay, adamw != 0);
        return PNAM_OK;
    });
#else
    (void)e; (void)weights; (void)gradients; (void)learning_rate_scales;
    (void)timestep; (void)learning_rate; (void)gradient_scale; (void)weight_decay; (void)adamw;
    return fail("built without gpugrad/Vulkan (PNAM_CPUGRAD_NO_GPU)");
#endif
}
PNAM_PUBLIC int pnam_gpu_adam_finish(PnamGpuEngine* e, float* updated_weights) {
#ifndef PNAM_CPUGRAD_NO_GPU
    return guard([&] {
        require(e && e->gpuAdam, "GPU Adam was not configured");
        e->gpuAdam->finish(updated_weights);
        return PNAM_OK;
    });
#else
    (void)e; (void)updated_weights;
    return fail("built without gpugrad/Vulkan (PNAM_CPUGRAD_NO_GPU)");
#endif
}
PNAM_PUBLIC int pnam_gpu_adam_set_state(PnamGpuEngine* e, const float* state) {
    return guard([&]() -> int {
        require(e && state, "pnam_gpu_adam_set_state: invalid argument");
#ifndef PNAM_CPUGRAD_NO_GPU
        require(bool(e->gpuAdam), "pnam_gpu_adam_set_state: optimizer was not created");
        e->gpuAdam->setState(state);
        return PNAM_OK;
#else
        return fail("built without gpugrad/Vulkan (PNAM_CPUGRAD_NO_GPU)");
#endif
    });
}
PNAM_PUBLIC int pnam_gpu_adam_get_state(PnamGpuEngine* e, float* state) {
    return guard([&]() -> int {
        require(e && state, "pnam_gpu_adam_get_state: invalid argument");
#ifndef PNAM_CPUGRAD_NO_GPU
        require(bool(e->gpuAdam), "pnam_gpu_adam_get_state: optimizer was not created");
        e->gpuAdam->getState(state);
        return PNAM_OK;
#else
        return fail("built without gpugrad/Vulkan (PNAM_CPUGRAD_NO_GPU)");
#endif
    });
}
PNAM_PUBLIC int pnam_gpu_resident_init(PnamGpuEngine* e, int side, int liteSide,
                                       const uint32_t* liteMap, const float* base, const float* net,
                                       const float* baseMoments, const float* netMoments) {
#ifndef PNAM_CPUGRAD_NO_GPU
    return guard([&] {
        require(e && e->gpuConditioner && e->residentSide < 0 && !e->options.deterministic,
                "Invalid resident parametric initialization");
        auto& conditioner = *e->gpuConditioner;
        const auto count = conditioner.GetWeightCount();
        sideAt(e, side).configureResident(count, nullptr);
        if (liteSide >= 0) {
            require(liteMap && liteSide != side, "Resident FiLM needs a Lite mapping");
            sideAt(e, liteSide).configureResident(count, liteMap);
        }
        conditioner.EnableResident(base, net, baseMoments, netMoments);
        e->residentSide = side;
        e->residentLite = liteSide;
        return PNAM_OK;
    });
#else
    (void)e; (void)side; (void)liteSide; (void)liteMap; (void)base; (void)net;
    (void)baseMoments; (void)netMoments;
    return fail("built without gpugrad/Vulkan");
#endif
}

PNAM_PUBLIC int pnam_gpu_resident_prepare(PnamGpuEngine* e, const float* controls,
                                          const float* inputs, const float* targets,
                                          const float* coeffs, const uint32_t* offsets, double* normSq) {
#ifndef PNAM_CPUGRAD_NO_GPU
    return guard([&] {
        require(e && e->gpuConditioner && e->residentSide >= 0 && controls && (offsets || (inputs && targets)) && coeffs && normSq,
                "Resident parametric session is not initialized");
        require(coeffs_valid(coeffs, e->options.batch) && coeffs_homogeneous(coeffs, e->options.batch),
                "Resident parametric coefficients must be homogeneous");
        auto& conditioner = *e->gpuConditioner;
        conditioner.ForwardResident(controls);
        sideAt(e, e->residentSide).residentStep(conditioner, inputs, targets, coeffs, false, offsets);
        if (e->residentLite >= 0)
            sideAt(e, e->residentLite).residentStep(conditioner, inputs, targets, coeffs, true, offsets);
        *normSq = conditioner.BackwardResident();
        return PNAM_OK;
    });
#else
    (void)e; (void)controls; (void)inputs; (void)targets; (void)coeffs; (void)offsets; (void)normSq;
    return fail("built without gpugrad/Vulkan");
#endif
}

PNAM_PUBLIC int pnam_gpu_resident_update(PnamGpuEngine* e, size_t step, float learningRate,
                                         float netRate, float decay, float gradientScale, int adamw) {
#ifndef PNAM_CPUGRAD_NO_GPU
    return guard([&] {
        require(e && e->gpuConditioner && e->residentSide >= 0, "Resident session is not initialized");
        e->gpuConditioner->UpdateResident(step, learningRate, netRate, decay, gradientScale, adamw != 0);
        return PNAM_OK;
    });
#else
    (void)e; (void)step; (void)learningRate; (void)netRate; (void)decay; (void)gradientScale; (void)adamw;
    return fail("built without gpugrad/Vulkan");
#endif
}

PNAM_PUBLIC int pnam_gpu_resident_sync(PnamGpuEngine* e, float* base, float* net,
                                       float* baseMoments, float* netMoments) {
#ifndef PNAM_CPUGRAD_NO_GPU
    return guard([&] {
        require(e && e->gpuConditioner && e->residentSide >= 0, "Resident session is not initialized");
        e->gpuConditioner->SynchronizeResident(base, net, baseMoments, netMoments);
        return PNAM_OK;
    });
#else
    (void)e; (void)base; (void)net; (void)baseMoments; (void)netMoments;
    return fail("built without gpugrad/Vulkan");
#endif
}

PNAM_PUBLIC int pnam_gpu_arithmetic_modes(PnamGpuEngine* e, int side) {
#ifndef PNAM_CPUGRAD_NO_GPU
    return guard([&] { return int(sideAt(e, side).arithmeticModes()); });
#else
    (void)e; (void)side;
    return 0;
#endif
}

PNAM_PUBLIC int pnam_gpu_arithmetic(PnamGpuEngine* e, int side, unsigned mode) {
#ifndef PNAM_CPUGRAD_NO_GPU
    return guard([&] {
        sideAt(e, side).setArithmetic(mode);
        return PNAM_OK;
    });
#else
    (void)e; (void)side; (void)mode;
    return fail("built without gpugrad/Vulkan (PNAM_CPUGRAD_NO_GPU)");
#endif
}

PNAM_PUBLIC int pnam_gpu_ir_mode(PnamGpuEngine* e, int side, int enabled) {
#ifndef PNAM_CPUGRAD_NO_GPU
    return guard([&] {
        sideAt(e, side).setIrMode(enabled != 0);
        return PNAM_OK;
    });
#else
    (void)e; (void)side; (void)enabled;
    return fail("built without gpugrad/Vulkan (PNAM_CPUGRAD_NO_GPU)");
#endif
}

PNAM_PUBLIC int pnam_gpu_step_options(PnamGpuEngine* e, int side, int level, int reuse) {
#ifndef PNAM_CPUGRAD_NO_GPU
    return guard([&] {
        sideAt(e, side).setStepOptions(level != 0, reuse != 0);
        return PNAM_OK;
    });
#else
    (void)e; (void)side; (void)level; (void)reuse;
    return fail("built without gpugrad/Vulkan (PNAM_CPUGRAD_NO_GPU)");
#endif
}
PNAM_PUBLIC int pnam_gpu_tuning(PnamGpuEngine* e, int side, int uniform, uint32_t maxSums) {
    return guard([&]() -> int {
#ifndef PNAM_CPUGRAD_NO_GPU
        sideAt(e, side).tuning(uniform != 0, maxSums);
        return PNAM_OK;
#else
        (void)e; (void)side; (void)uniform; (void)maxSums;
        return fail("built without gpugrad/Vulkan");
#endif
    });
}
PNAM_PUBLIC int pnam_gpu_profile(PnamGpuEngine* e, int side, int enabled) {
    return guard([&]() -> int {
#ifndef PNAM_CPUGRAD_NO_GPU
        sideAt(e, side).profile(enabled != 0);
        return PNAM_OK;
#else
        (void)e; (void)side; (void)enabled;
        return fail("built without gpugrad/Vulkan");
#endif
    });
}
PNAM_PUBLIC double pnam_gpu_weight_grad_us(PnamGpuEngine* e, int side) {
#ifndef PNAM_CPUGRAD_NO_GPU
    try { return sideAt(e, side).weightGradUs(); }
    catch (...) { return -1.; }
#else
    (void)e; (void)side;
    return -1.;
#endif
}
PNAM_PUBLIC const char* pnam_gpu_kernel_time(PnamGpuEngine* e, int side, size_t index,
                                             double* us, size_t* count) {
#ifndef PNAM_CPUGRAD_NO_GPU
    if (!us || !count) return nullptr;
    try { return sideAt(e, side).kernelTime(index, us, count); }
    catch (...) { return nullptr; }
#else
    (void)e; (void)side; (void)index; (void)us; (void)count;
    return nullptr;
#endif
}
PNAM_PUBLIC int pnam_gpu_clear_kernel_times(PnamGpuEngine* e, int side) {
    return guard([&]() -> int {
#ifndef PNAM_CPUGRAD_NO_GPU
        sideAt(e, side).clearKernelTimes();
        return PNAM_OK;
#else
        (void)e; (void)side;
        return fail("built without gpugrad/Vulkan");
#endif
    });
}
PNAM_PUBLIC int pnam_gpu_add_side(PnamGpuEngine* e, int channels, float head_scale,
                                  int activation, int ir_taps) {
    return guard([&]() -> int {
        require(e && isFinite(head_scale), "pnam_gpu_add_side: invalid argument");
        require(channels == 3 || channels == 8,
                "GPU sides are Lite (3) or Full (8); 16 channels is CPU-only");
        require(ir_taps == 0 || (ir_taps >= 2 && ir_taps <= 8192),
                "trainable IR taps must be 0 or 2..8192");
#ifndef PNAM_CPUGRAD_NO_GPU
        std::unique_ptr<GpuSideBase> side;
        if (channels == 3)
            side = std::make_unique<GpuSide<3>>(*e->device, e->options, e->options.batch,
                                                head_scale, activation, ir_taps);
        else
            side = std::make_unique<GpuSide<8>>(*e->device, e->options, e->options.batch,
                                                head_scale, activation, ir_taps);
        require(!e->packed, "cannot append a side to a packed GPU engine");
        e->sides.push_back(std::move(side));
        e->singleSides.emplace_back();
        e->sideConfig.push_back({channels, activation, ir_taps});
        e->sideHeadScale.push_back(head_scale);
        e->storedWeights.emplace_back();
        e->forwards.emplace_back();
        return int(e->sides.size()) - 1;
#else
        (void)activation;
        return fail("built without gpugrad/Vulkan (PNAM_CPUGRAD_NO_GPU)");
#endif
    });
}
PNAM_PUBLIC int pnam_gpu_add_packed(PnamGpuEngine* e, float liteScale, float fullScale, int activation) {
    return guard([&]() -> int {
#ifndef PNAM_CPUGRAD_NO_GPU
        require(e && e->sides.empty() && isFinite(liteScale) && isFinite(fullScale),
                "packed GPU engine requires an empty handle and valid scales");
        auto& o = e->options;
        const size_t liteCount = GpuSide<3>::probeCount(), fullCount = GpuSide<8>::probeCount();
        auto shared = std::make_shared<gpugrad::GpuTrainingContext>(*e->device, o.batch,
            2 * (liteCount + fullCount) + 8192,
            GpuSide<3>::arenaFloats(o.batch, o.frames, 0, liteCount) +
            GpuSide<8>::arenaFloats(o.batch, o.frames, 0, fullCount));
        auto lite = std::make_unique<GpuSide<3>>(*e->device, o, o.batch, liteScale, activation, 0, shared, 1);
        auto full = std::make_unique<GpuSide<8>>(*e->device, o, o.batch, fullScale, activation, 0, shared, 2);
        e->sides.push_back(std::move(lite));
        e->sides.push_back(std::move(full));
        e->singleSides.resize(2);
        e->sideConfig = {{3, activation, 0}, {8, activation, 0}};
        e->sideHeadScale = {liteScale, fullScale};
        e->storedWeights.resize(2);
        e->forwards.resize(2);
        e->packed = true;
        return PNAM_OK;
#else
        (void)e; (void)liteScale; (void)fullScale; (void)activation;
        return fail("built without gpugrad/Vulkan");
#endif
    });
}
PNAM_PUBLIC size_t pnam_gpu_side_count(PnamGpuEngine* e, int side) {
#ifndef PNAM_CPUGRAD_NO_GPU
    if (e && side >= 0 && side < int(e->sides.size())) return e->sides[side]->count();
#else
    (void)e; (void)side;
#endif
    return 0;
}
PNAM_PUBLIC int pnam_gpu_side_channels(PnamGpuEngine* e, int side) {
#ifndef PNAM_CPUGRAD_NO_GPU
    if (e && side >= 0 && side < int(e->sides.size())) return e->sides[side]->channels();
#else
    (void)e; (void)side;
#endif
    return 0;
}
PNAM_PUBLIC int pnam_gpu_set_weights(PnamGpuEngine* e, int side, const float* weights) {
    return guard([&]() -> int {
        require(e && weights, "pnam_gpu_set_weights: invalid argument");
#ifndef PNAM_CPUGRAD_NO_GPU
        auto& s = sideAt(e, side);
        e->storedWeights[side].assign(weights, weights + s.count());
        return PNAM_OK;
#else
        (void)side;
        return fail("built without gpugrad/Vulkan (PNAM_CPUGRAD_NO_GPU)");
#endif
    });
}

PNAM_PUBLIC int pnam_gpu_forward(PnamGpuEngine* e, int side, const float* weights,
                                 const float* inputs, const float* targets,
                                 float* outputs, double* errors) {
    return guard([&]() -> int {
        require(e && inputs && outputs, "pnam_gpu_forward: invalid argument");
#ifndef PNAM_CPUGRAD_NO_GPU
        auto& s = sideAt(e, side);
        const float* w = resolveWeights(e, side, weights);
        s.forward(w, inputs, outputs);
        e->forwards.at(side).valid = true;
        e->forwards.at(side).perWindow = false;
        e->forwards.at(side).weights.assign(w, w + s.count());
        e->forwards.at(side).inputs.assign(inputs, inputs + size_t(e->options.batch) * sideInputLength(e, side));
        if (errors && targets) {
            for (int win = 0; win < e->options.batch; win++) {
                double mse = 0, power = 0;
                for (int i = 0; i < e->options.frames; i++) {
                    const double pred = outputs[size_t(win) * e->options.frames + i];
                    const double tgt = targets[size_t(win) * e->options.frames + i];
                    mse += (pred - tgt) * (pred - tgt);
                    power += tgt * tgt;
                }
                errors[2 * win] = mse / e->options.frames;
                errors[2 * win + 1] = power / e->options.frames;
            }
        }
        if (e->options.check_nonfinite &&
            count_nonfinite(outputs, size_t(e->options.batch) * e->options.frames))
            return fail("non-finite GPU forward output", PNAM_ERR_NONFINITE);
        return PNAM_OK;
#else
        (void)side; (void)weights; (void)targets; (void)errors;
        return fail("built without gpugrad/Vulkan (PNAM_CPUGRAD_NO_GPU)");
#endif
    });
}
PNAM_PUBLIC int pnam_gpu_forward_per_window(PnamGpuEngine* e, int side, const float* weights_batch,
                                            const float* inputs, const float* targets,
                                            float* outputs, double* errors) {
    return guard([&]() -> int {
        require(e && weights_batch && inputs && outputs,
                "pnam_gpu_forward_per_window: invalid argument");
#ifndef PNAM_CPUGRAD_NO_GPU
        auto& single = singleSideAt(e, side);
        const size_t count = single.count();
        const size_t inLen = sideInputLength(e, side);
        for (int w = 0; w < e->options.batch; w++)
            single.forward(weights_batch + size_t(w) * count, inputs + size_t(w) * inLen,
                           outputs + size_t(w) * e->options.frames);
        e->forwards.at(side).valid = true;
        e->forwards.at(side).perWindow = true;
        e->forwards.at(side).weights.assign(weights_batch, weights_batch + size_t(e->options.batch) * count);
        e->forwards.at(side).inputs.assign(inputs, inputs + size_t(e->options.batch) * inLen);
        if (errors && targets) {
            for (int win = 0; win < e->options.batch; win++) {
                double mse = 0, power = 0;
                for (int i = 0; i < e->options.frames; i++) {
                    const double pred = outputs[size_t(win) * e->options.frames + i];
                    const double tgt = targets[size_t(win) * e->options.frames + i];
                    mse += (pred - tgt) * (pred - tgt);
                    power += tgt * tgt;
                }
                errors[2 * win] = mse / e->options.frames;
                errors[2 * win + 1] = power / e->options.frames;
            }
        }
        if (e->options.check_nonfinite &&
            count_nonfinite(outputs, size_t(e->options.batch) * e->options.frames))
            return fail("non-finite GPU forward output", PNAM_ERR_NONFINITE);
        return PNAM_OK;
#else
        (void)side; (void)targets; (void)errors;
        return fail("built without gpugrad/Vulkan (PNAM_CPUGRAD_NO_GPU)");
#endif
    });
}
PNAM_PUBLIC int pnam_gpu_backward(PnamGpuEngine* e, int side, const float* error, float* gradient) {
    return guard([&]() -> int {
        require(e && error && gradient, "pnam_gpu_backward: invalid argument");
#ifndef PNAM_CPUGRAD_NO_GPU
        require(e->forwards.at(side).valid && !e->forwards.at(side).perWindow,
                "pnam_gpu_backward requires a matching shared pnam_gpu_forward");
        auto& s = sideAt(e, side);
        s.backward(e->forwards.at(side).weights.data(), e->forwards.at(side).inputs.data(), error, gradient);
        return finishStepStatus(e, gradient, s.count(), nullptr, nullptr, nullptr);
#else
        (void)side;
        return fail("built without gpugrad/Vulkan (PNAM_CPUGRAD_NO_GPU)");
#endif
    });
}
PNAM_PUBLIC int pnam_gpu_backward_per_window(PnamGpuEngine* e, int side, const float* error,
                                             float* gradient_batch) {
    return guard([&]() -> int {
        require(e && error && gradient_batch, "pnam_gpu_backward_per_window: invalid argument");
#ifndef PNAM_CPUGRAD_NO_GPU
        require(e->forwards.at(side).valid && e->forwards.at(side).perWindow,
                "pnam_gpu_backward_per_window requires a matching per-window forward");
        auto& single = singleSideAt(e, side);
        const size_t count = single.count();
        const size_t inLen = sideInputLength(e, side);
        for (int w = 0; w < e->options.batch; w++)
            single.backward(e->forwards.at(side).weights.data() + size_t(w) * count,
                            e->forwards.at(side).inputs.data() + size_t(w) * inLen,
                            error + size_t(w) * e->options.frames,
                            gradient_batch + size_t(w) * count);
        return PNAM_OK;
#else
        (void)side;
        return fail("built without gpugrad/Vulkan (PNAM_CPUGRAD_NO_GPU)");
#endif
    });
}

PNAM_PUBLIC int pnam_gpu_set_packed_cache_limit(PnamGpuEngine* e, size_t count) {
#ifndef PNAM_CPUGRAD_NO_GPU
    return guard([&] {
        require(e && count > 0, "invalid recording limit");
        if (!e->packed) for (auto& side : e->sides) side->setRecordingLimit(std::max<size_t>(16, count));
        e->packedRecordingLimit = std::max<size_t>(16, count);
        e->packedRecordings.clear();
        e->nextPackedRecording = 0;
        return PNAM_OK;
    });
#else
    (void)e; (void)count;
    return fail("built without gpugrad/Vulkan");
#endif
}

PNAM_PUBLIC size_t pnam_gpu_packed_recording_count(PnamGpuEngine* e) {
#ifndef PNAM_CPUGRAD_NO_GPU
    if (!e) return 0;
    if (e->packed) return e->packedRecordings.size();
    return e->sides.empty() ? 0 : e->sides.front()->recordingCount();
#else
    (void)e;
    return 0;
#endif
}

PNAM_PUBLIC int pnam_gpu_step_times(PnamGpuEngine* e, int side, double* totals, int reset) {
#ifndef PNAM_CPUGRAD_NO_GPU
    return guard([&] { require(totals, "GPU timing output missing"); sideAt(e, side).stepTimes(totals, reset != 0); return PNAM_OK; });
#else
    (void)e; (void)side; (void)totals; (void)reset;
    return fail("built without gpugrad/Vulkan");
#endif
}

PNAM_PUBLIC int pnam_gpu_predict(PnamGpuEngine* e, int side, const float* weights,
        const float* inputs, const uint32_t* starts, float* outputs) {
#ifndef PNAM_CPUGRAD_NO_GPU
    return guard([&] {
        sideAt(e, side).predict(weights, inputs, starts, outputs);
        return PNAM_OK;
    });
#else
    (void)e; (void)side; (void)weights; (void)inputs; (void)starts; (void)outputs;
    return fail("built without gpugrad/Vulkan");
#endif
}

static int packedStepImpl(PnamGpuEngine* e, const float* liteWeights,
        const float* fullWeights, const float* inputs, const float* targets,
        const uint32_t* offsets, const float* coeffs, float* liteGrad, float* fullGrad,
        size_t* recordingHint, bool registeredCapture) {
    return guard([&]() -> int {
#ifndef PNAM_CPUGRAD_NO_GPU
        require(e && e->packed && liteWeights && fullWeights && coeffs && liteGrad && fullGrad
                && (offsets || (inputs && targets)), "invalid packed GPU step arguments");
        if (!registeredCapture) {
            require(coeffs_valid(coeffs, e->options.batch) && coeffs_homogeneous(coeffs, e->options.batch),
                    "invalid packed GPU coefficients");
            require(coeffs[3] == 0.f || e->options.frames > 1024, "MR-STFT requires frames > 1024");
        }
        auto& lite = static_cast<GpuSide<3>&>(*e->sides[0]);
        auto& full = static_cast<GpuSide<8>&>(*e->sides[1]);
        auto& context = lite.context;
        auto& times = lite.timings;
        const auto started = GpuStepTiming::Clock::now();
        const bool level = lite.levelActive(coeffs);
        require(!level || (lite.useDeviceLevel(level) && full.useDeviceLevel(level)),
                "packed level loss requires GPU level loss");
        lite.setWeights(liteWeights);
        full.setWeights(fullWeights);
        context.ZeroGradients();
        if (offsets) {
            lite.setResidentOffsets(offsets);
            full.setResidentOffsets(offsets);
        } else {
            lite.uploadData(inputs, targets);
            full.selectStreamedOffsets();
        }
        // Cache recordings for different capture/loss constants, like Bolt.
        // Changes to the shared context, or independent side operations,
        // invalidate the entire cache before any slot may be replayed.
        const bool reuse = !level && !lite.options.disable_recording_reuse &&
            !full.options.disable_recording_reuse;
        if (!lite.packedValid || !full.packedValid || !reuse) {
            e->packedRecordings.clear();
            e->nextPackedRecording = 0;
        }
        size_t slot = 0;
        bool found = false;
        if (reuse) {
            const auto liteSpectra = lite.useFullSpectra();
            const auto fullSpectra = full.useFullSpectra();
            const auto reference = lite.referenceRoute();
            const auto shift = lite.lossShift();
            const auto matches = [&](size_t i) {
                const auto& key = e->packedRecordings[i];
                return key.resident == (offsets != nullptr) &&
                    key.liteFullSpectra == liteSpectra && key.fullFullSpectra == fullSpectra &&
                    key.reference == reference && key.shift == shift &&
                    std::equal(key.coeffs.begin(), key.coeffs.end(), coeffs);
            };
            if (recordingHint && *recordingHint < e->packedRecordings.size() &&
                matches(*recordingHint)) {
                slot = *recordingHint;
                found = true;
            } else {
                for (; slot < e->packedRecordings.size(); ++slot)
                    if (matches(slot)) { found = true; break; }
            }
            if (!found) {
                PnamGpuEngine::PackedRecording key{offsets != nullptr, lite.useFullSpectra(), full.useFullSpectra(), lite.referenceRoute(), lite.lossShift(), {}};
                std::copy_n(coeffs, PNAM_COEFFS, key.coeffs.begin());
                if (e->packedRecordings.size() < e->packedRecordingLimit) {
                    slot = e->packedRecordings.size();
                    e->packedRecordings.push_back(key);
                } else {
                    slot = e->nextPackedRecording++ % e->packedRecordings.size();
                    e->packedRecordings[slot] = key;
                }
            }
        }
        if (reuse && recordingHint) *recordingHint = slot;
        context.SelectRecording(16 + slot);
        if (found && context.CanResubmit()) {
            if (offsets) {
                lite.refreshResidentOffsets();
                full.refreshResidentOffsets();
            }
            const auto ready = GpuStepTiming::Clock::now();
            times.write += GpuStepTiming::ms(started, ready);
            times.gpu += context.Resubmit() / 1000.;
            times.submit += GpuStepTiming::ms(ready, GpuStepTiming::Clock::now());
            times.reused++;
        } else {
            const auto ready = GpuStepTiming::Clock::now();
            times.write += GpuStepTiming::ms(started, ready);
            context.Begin();
            lite.recordPacked(coeffs, offsets != nullptr);
            full.recordPacked(coeffs, offsets != nullptr);
            context.RecordDownloadParameters();
            const auto built = GpuStepTiming::Clock::now();
            times.record += GpuStepTiming::ms(ready, built);
            times.gpu += context.Submit() / 1000.;
            times.submit += GpuStepTiming::ms(built, GpuStepTiming::Clock::now());
            lite.packedValid = full.packedValid = reuse;
        }
        const auto done = GpuStepTiming::Clock::now();
        lite.readGradient(liteGrad);
        full.readGradient(fullGrad);
        times.read += GpuStepTiming::ms(done, GpuStepTiming::Clock::now());
        times.count++;
        if (e->options.check_nonfinite) {
            int status = finishStepStatus(e, liteGrad, lite.count(), nullptr, nullptr, nullptr);
            if (status != PNAM_OK) return status;
            return finishStepStatus(e, fullGrad, full.count(), nullptr, nullptr, nullptr);
        }
        return PNAM_OK;
#else
        (void)e; (void)liteWeights; (void)fullWeights; (void)inputs; (void)targets;
        (void)offsets; (void)coeffs; (void)liteGrad; (void)fullGrad;
        (void)recordingHint; (void)registeredCapture;
        return fail("built without gpugrad/Vulkan");
#endif
    });
}

PNAM_PUBLIC int pnam_gpu_packed_step(PnamGpuEngine* e, const float* liteWeights,
        const float* fullWeights, const float* inputs, const float* targets,
        const uint32_t* offsets, const float* coeffs, float* liteGrad, float* fullGrad) {
    return packedStepImpl(e, liteWeights, fullWeights, inputs, targets, offsets,
                          coeffs, liteGrad, fullGrad, nullptr, false);
}

PNAM_PUBLIC int pnam_gpu_step(PnamGpuEngine* e, int side, const float* weights,
                              const float* inputs, const float* targets, const float* coeffs,
                              float* gradient, double* stats) {
    return guard([&]() -> int {
        require(e && inputs && targets && coeffs && gradient,
                "pnam_gpu_step: invalid argument");
        require(coeffs_valid(coeffs, e->options.batch), "pnam_gpu_step: non-finite coefficient");
        require(coeffs_homogeneous(coeffs, e->options.batch),
                "pnam_gpu_step: coefficients differ per window; use pnam_gpu_step_per_window");
        require(coeffs[3] == 0.f || e->options.frames > 1024,
                "MR-STFT requires frames > 1024");
#ifndef PNAM_CPUGRAD_NO_GPU
        auto& s = sideAt(e, side);
        const float* w = resolveWeights(e, side, weights);
        std::vector<float> preds;
        float* predsPtr = nullptr;
        if (stats) {
            preds.assign(size_t(e->options.batch) * e->options.frames, 0.f);
            predsPtr = preds.data();
        }
        s.step(w, inputs, targets, coeffs, gradient, predsPtr);
        return finishStepStatus(e, gradient, s.count(), stats, predsPtr, targets);
#else
        (void)side; (void)weights; (void)stats;
        return fail("built without gpugrad/Vulkan (PNAM_CPUGRAD_NO_GPU)");
#endif
    });
}

PNAM_PUBLIC int pnam_gpu_set_training_data(PnamGpuEngine* e, int side,
                                           const float* data, size_t count) {
    return guard([&]() -> int {
        require(e && data && count > 0, "pnam_gpu_set_training_data: invalid argument");
#ifndef PNAM_CPUGRAD_NO_GPU
        auto& s = sideAt(e, side);
        s.setTrainingData(data, count);
        if (e->packed) {
            auto& lite = static_cast<GpuSide<3>&>(*e->sides[0]);
            auto& full = static_cast<GpuSide<8>&>(*e->sides[1]);
            lite.residentSamples = full.residentSamples = count;
            lite.residentHalf = full.residentHalf = false;
            lite.stepRecordingValid = full.stepRecordingValid = false;
            lite.validationRecordingValid = full.validationRecordingValid = false;
            e->packedRecordings.clear();
            lite.targetSpectra.clear();
            full.targetSpectra.clear();
            lite.spectraCacheEnabled = full.spectraCacheEnabled = false;
            lite.packedValid = full.packedValid = false;
        }
        if (!e->packed && side == e->residentSide && e->residentLite >= 0)
            sideAt(e, e->residentLite).setTrainingData(data, count);
        return PNAM_OK;
#else
        (void)side; (void)data; (void)count;
        return fail("built without gpugrad/Vulkan (PNAM_CPUGRAD_NO_GPU)");
#endif
    });
}

PNAM_PUBLIC int pnam_gpu_set_training_data_cached(PnamGpuEngine* e, int side, const float* data,
                                                   size_t count, const uint32_t* target_offsets,
                                                   size_t num_offsets) {
#ifndef PNAM_CPUGRAD_NO_GPU
    return guard([&] {
        require(data && target_offsets && num_offsets, "invalid GPU target spectra input");
        const int cached = int(sideAt(e, side).setTrainingData(data, count, target_offsets, num_offsets));
        if (e->packed) {
            auto& lite = static_cast<GpuSide<3>&>(*e->sides[0]);
            auto& full = static_cast<GpuSide<8>&>(*e->sides[1]);
            if (side == 0) full.targetSpectra = lite.targetSpectra;
            else lite.targetSpectra = full.targetSpectra;
            lite.residentSamples = full.residentSamples = count;
            lite.residentHalf = full.residentHalf = false;
            lite.stepRecordingValid = full.stepRecordingValid = false;
            lite.validationRecordingValid = full.validationRecordingValid = false;
            e->packedRecordings.clear();
            lite.spectraCacheEnabled = full.spectraCacheEnabled = false;
            lite.packedValid = full.packedValid = false;
        }
        if (!e->packed && side == e->residentSide && e->residentLite >= 0)
            return std::min(cached, int(sideAt(e, e->residentLite).setTrainingData(
                data, count, target_offsets, num_offsets)));
        return cached;
    });
#else
    (void)e; (void)side; (void)data; (void)count; (void)target_offsets; (void)num_offsets;
    return fail("built without gpugrad/Vulkan (PNAM_CPUGRAD_NO_GPU)");
#endif
}
// Packed resident audio shares the original FP32 streamed/FFT data buffer.
PNAM_PUBLIC int pnam_gpu_set_training_data_fp16(PnamGpuEngine* e, int side,
        const float* rounded, const uint16_t* data, size_t count,
        const uint32_t* targets, size_t numTargets) {
#ifndef PNAM_CPUGRAD_NO_GPU
    return guard([&] {
        require(e && rounded && data && count, "invalid FP16 resident audio");
        const int cached = int(sideAt(e, side).setTrainingData(rounded, count, targets, numTargets, data));
        if (e->packed) {
            auto& lite = static_cast<GpuSide<3>&>(*e->sides[0]);
            auto& full = static_cast<GpuSide<8>&>(*e->sides[1]);
            if (side == 0) full.targetSpectra = lite.targetSpectra;
            else lite.targetSpectra = full.targetSpectra;
            lite.residentSamples = full.residentSamples = count;
            lite.residentHalf = full.residentHalf = true;
            lite.spectraCacheEnabled = full.spectraCacheEnabled = false;
            lite.stepRecordingValid = full.stepRecordingValid = false;
            lite.validationRecordingValid = full.validationRecordingValid = false;
            lite.packedValid = full.packedValid = false;
            e->packedRecordings.clear();
        } else if (side == e->residentSide && e->residentLite >= 0) {
            return std::min(cached, int(sideAt(e, e->residentLite).setTrainingData(
                rounded, count, targets, numTargets, data)));
        }
        return cached;
    });
#else
    (void)e; (void)side; (void)rounded; (void)data; (void)count; (void)targets; (void)numTargets;
    return fail("built without gpugrad/Vulkan");
#endif
}

PNAM_PUBLIC int pnam_gpu_resident_shared_supported() {
#ifndef PNAM_CPUGRAD_NO_GPU
    return 1;
#else
    return 0;
#endif
}

PNAM_PUBLIC int pnam_gpu_use_target_spectra(PnamGpuEngine* e, int side, int enabled) {
#ifndef PNAM_CPUGRAD_NO_GPU
    return guard([&] {
        sideAt(e, side).useTargetSpectra(enabled != 0);
        if (!e->packed && side == e->residentSide && e->residentLite >= 0)
            sideAt(e, e->residentLite).useTargetSpectra(enabled != 0);
        return PNAM_OK;
    });
#else
    (void)e; (void)side; (void)enabled;
    return fail("built without gpugrad/Vulkan (PNAM_CPUGRAD_NO_GPU)");
#endif
}
PNAM_PUBLIC int pnam_gpu_step_resident(PnamGpuEngine* e, int side, const float* weights,
                                       const uint32_t* offsets, const float* coeffs,
                                       float* gradient) {
    return guard([&]() -> int {
        require(e && offsets && coeffs && gradient, "pnam_gpu_step_resident: invalid argument");
        require(coeffs_valid(coeffs, e->options.batch), "pnam_gpu_step_resident: non-finite coefficient");
        require(coeffs_homogeneous(coeffs, e->options.batch),
                "pnam_gpu_step_resident: coefficients differ per window");
        require(coeffs[3] == 0.f || e->options.frames > 1024,
                "MR-STFT requires frames > 1024");
#ifndef PNAM_CPUGRAD_NO_GPU
        auto& s = sideAt(e, side);
        s.stepResident(resolveWeights(e, side, weights), offsets, coeffs, gradient);
        return finishStepStatus(e, gradient, s.count(), nullptr, nullptr, nullptr);
#else
        (void)side; (void)weights;
        return fail("built without gpugrad/Vulkan (PNAM_CPUGRAD_NO_GPU)");
#endif
    });
}

PNAM_PUBLIC int pnam_gpu_step_per_window(PnamGpuEngine* e, int side, const float* weights_batch,
                                         const float* inputs, const float* targets,
                                         const float* coeffs, float* gradient_summed,
                                         float* gradient_per_window, double* stats) {
    return guard([&]() -> int {
        require(e && weights_batch && inputs && targets && coeffs,
                "pnam_gpu_step_per_window: invalid argument");
        require(gradient_summed || gradient_per_window,
                "pnam_gpu_step_per_window: no gradient output requested");
        require(coeffs_valid(coeffs, e->options.batch),
                "pnam_gpu_step_per_window: non-finite coefficient");
        for (int w = 0; w < e->options.batch; w++)
            require(coeffs[w * PNAM_COEFFS + 3] == 0.f || e->options.frames > 1024,
                    "MR-STFT requires frames > 1024");
#ifndef PNAM_CPUGRAD_NO_GPU
        auto& s = sideAt(e, side);
        const size_t count = s.count();
        const size_t inLen = sideInputLength(e, side);
        const int batch = e->options.batch;
        // Identical weights + homogeneous coefficients collapse to the
        // shared fast path when only the summed gradient is wanted.
        bool identical = coeffs_homogeneous(coeffs, batch);
        for (int w = 1; identical && w < batch; w++)
            identical = !std::memcmp(weights_batch, weights_batch + size_t(w) * count,
                                     count * sizeof(float));
        if (identical && !gradient_per_window)
            return pnam_gpu_step(e, side, weights_batch, inputs, targets, coeffs,
                                 gradient_summed, stats);
        auto& single = singleSideAt(e, side);
        std::vector<float> perWindow(size_t(batch) * count, 0.f);
        // Phase A: local MR-STFT norms per window (spectral windows only).
        double normSquares[6] = {};
        float norms[6];
        for (int w = 0; w < batch; w++) {
            single.stepBegin(weights_batch + size_t(w) * count, inputs + size_t(w) * inLen,
                             targets + size_t(w) * e->options.frames,
                             coeffs + w * PNAM_COEFFS, batch, norms);
            if (coeffs[w * PNAM_COEFFS + 3] != 0.f)
                for (int i = 0; i < 6; i++) normSquares[i] += double(norms[i]) * norms[i];
        }
        float globalNorms[6];
        for (int i = 0; i < 6; i++) globalNorms[i] = float(std::sqrt(normSquares[i]));
        // Phase B: re-forward each window, finish with the global norms.
        for (int w = 0; w < batch; w++) {
            single.stepBegin(weights_batch + size_t(w) * count, inputs + size_t(w) * inLen,
                             targets + size_t(w) * e->options.frames,
                             coeffs + w * PNAM_COEFFS, batch, norms);
            single.stepFinish(globalNorms, perWindow.data() + size_t(w) * count);
        }
        std::vector<float> summed(count, 0.f);
        for (int w = 0; w < batch; w++)
            for (size_t i = 0; i < count; i++) summed[i] += perWindow[size_t(w) * count + i];
        if (gradient_summed) std::copy(summed.begin(), summed.end(), gradient_summed);
        if (gradient_per_window)
            std::copy(perWindow.begin(), perWindow.end(), gradient_per_window);
        std::vector<float> preds;
        const float* predsPtr = nullptr;
        if (stats) {
            preds.assign(size_t(batch) * e->options.frames, 0.f);
            require(pnam_gpu_forward_per_window(e, side, weights_batch, inputs, targets,
                                                preds.data(), nullptr) == PNAM_OK,
                    "pnam_gpu_step_per_window: stats forward failed");
            predsPtr = preds.data();
        }
        return finishStepStatus(e, summed.data(), count, stats, predsPtr, targets);
#else
        (void)side; (void)gradient_summed; (void)gradient_per_window; (void)stats;
        return fail("built without gpugrad/Vulkan (PNAM_CPUGRAD_NO_GPU)");
#endif
    });
}

PNAM_PUBLIC int pnam_gpu_step_begin(PnamGpuEngine* e, int side, const float* weights,
                                    const float* inputs, const float* targets,
                                    const float* coeffs, int total_batch, float* norms) {
    return guard([&]() -> int {
        require(e && inputs && targets && coeffs && norms && total_batch >= e->options.batch,
                "pnam_gpu_step_begin: invalid argument");
        require(coeffs_valid(coeffs, e->options.batch),
                "pnam_gpu_step_begin: non-finite coefficient");
        require(coeffs_homogeneous(coeffs, e->options.batch),
                "pnam_gpu_step_begin: coefficients differ per window; use the per-window step");
        require(e->options.frames > 1024, "split MR-STFT step requires frames > 1024");
#ifndef PNAM_CPUGRAD_NO_GPU
        auto& s = sideAt(e, side);
        s.stepBegin(resolveWeights(e, side, weights), inputs, targets, coeffs, total_batch, norms);
        return PNAM_OK;
#else
        (void)side; (void)weights;
        return fail("built without gpugrad/Vulkan (PNAM_CPUGRAD_NO_GPU)");
#endif
    });
}
PNAM_PUBLIC int pnam_gpu_step_begin_resident(PnamGpuEngine* e, int side, const float* weights,
                                             const uint32_t* offsets, const float* coeffs,
                                             int total_batch, float* norms) {
    return guard([&]() -> int {
        require(e && offsets && coeffs && norms && total_batch >= e->options.batch,
                "pnam_gpu_step_begin_resident: invalid argument");
        require(coeffs_valid(coeffs, e->options.batch),
                "pnam_gpu_step_begin_resident: non-finite coefficient");
        require(coeffs_homogeneous(coeffs, e->options.batch),
                "pnam_gpu_step_begin_resident: coefficients differ per window");
        require(e->options.frames > 1024, "split MR-STFT step requires frames > 1024");
#ifndef PNAM_CPUGRAD_NO_GPU
        auto& s = sideAt(e, side);
        s.stepBeginResident(resolveWeights(e, side, weights), offsets, coeffs, total_batch, norms);
        return PNAM_OK;
#else
        (void)side; (void)weights;
        return fail("built without gpugrad/Vulkan (PNAM_CPUGRAD_NO_GPU)");
#endif
    });
}
PNAM_PUBLIC int pnam_gpu_step_finish(PnamGpuEngine* e, int side, const float* global_norms,
                                     float* gradient, double* stats) {
    return guard([&]() -> int {
        require(e && global_norms && gradient, "pnam_gpu_step_finish: invalid argument");
#ifndef PNAM_CPUGRAD_NO_GPU
        auto& s = sideAt(e, side);
        s.stepFinish(global_norms, gradient);
        return finishStepStatus(e, gradient, s.count(), stats, nullptr, nullptr);
#else
        (void)side; (void)stats;
        return fail("built without gpugrad/Vulkan (PNAM_CPUGRAD_NO_GPU)");
#endif
    });
}

}  // extern "C"

/* Native host-side parametric training session. Shared parameter/moment
 * buffers may be native-owned; their views remain authoritative for host
 * validation and checkpoints. Temporary weights and gradients live here. */
// Reusable linear-convolution FFT for trainable IR. The acoustic signal and
// filter transforms are shared by both adjoints. Padding prevents circular aliasing.
struct PnamFirFft {
    size_t frames, tail, n=1;
    std::vector<std::complex<double>> signal, filter, error, work, roots;
    std::vector<size_t> reverse;
    std::vector<float> raw, weights;
    bool valid=false, direct=false;
    PnamFirFft(size_t f,size_t t):frames(f),tail(t) {
        while(n<frames+2*tail)n*=2;
        signal.resize(n);filter.resize(n);error.resize(n);work.resize(n);
        roots.resize(n/2);reverse.resize(n);
        constexpr double pi=3.14159265358979323846;
        for(size_t k=0;k<n/2;++k)roots[k]=std::polar(1.,-2*pi*double(k)/double(n));
        for(size_t i=1,j=0;i<n;++i){
            size_t bit=n>>1;for(;j&bit;bit>>=1)j^=bit;j^=bit;reverse[i]=j;
        }
        raw.resize(frames+tail);weights.resize(tail);
    }
    void transform(std::vector<std::complex<double>>& a,bool inverse) const {
        for(size_t i=1;i<n;++i)if(i<reverse[i])std::swap(a[i],a[reverse[i]]);
        for(size_t len=2;len<=n;len<<=1){
            const size_t stride=n/len;
            for(size_t i=0;i<n;i+=len)for(size_t k=0;k<len/2;++k){
                const auto w=inverse?std::conj(roots[k*stride]):roots[k*stride];
                const auto u=a[i+k],v=a[i+k+len/2]*w;
                a[i+k]=u+v;a[i+k+len/2]=u-v;
            }
        }
        if(inverse)for(auto& v:a)v/=double(n);
    }
    void forward(const float* x,const float* w,float* out) {
        std::copy_n(x,raw.size(),raw.data());std::copy_n(w,tail,weights.data());
        direct=count_nonfinite(x,raw.size()) || count_nonfinite(w,tail);
        if(direct)cpugrad::DirectFirForward(x,w,tail,frames,out);
        else {
            std::fill(signal.begin(),signal.end(),std::complex<double>{});
            std::fill(filter.begin(),filter.end(),std::complex<double>{});
            for(size_t i=0;i<raw.size();++i)signal[i]=x[i];
            filter[0]=1.;for(size_t i=0;i<tail;++i)filter[i+1]=w[i];
            transform(signal,false);transform(filter,false);
            for(size_t i=0;i<n;++i)work[i]=signal[i]*filter[i];
            transform(work,true);
            for(size_t i=0;i<frames;++i)out[i]=float(work[i+tail].real());
        }
        valid=true;
    }
    void backward(const float* grad,float* dx,float* dh) {
        require(valid,"trainable IR FFT backward requires forward");
        if(direct || count_nonfinite(grad,frames)) {
            std::fill_n(dh,tail,0.f);
            cpugrad::DirectFirBackward(raw.data(),weights.data(),tail,frames,grad,dx,dh);
            return;
        }
        std::fill(error.begin(),error.end(),std::complex<double>{});
        for(size_t i=0;i<frames;++i)error[i]=grad[i];
        transform(error,false);
        for(size_t i=0;i<n;++i)work[i]=error[i]*std::conj(filter[i]);
        transform(work,true);
        for(size_t i=0;i<tail;++i)dx[i]=float(work[n-tail+i].real());
        for(size_t i=0;i<frames;++i)dx[tail+i]=float(work[i].real());
        for(size_t i=0;i<n;++i)work[i]=signal[i]*std::conj(error[i]);
        transform(work,true);
        for(size_t i=0;i<tail;++i)dh[i]=float(work[tail-1-i].real());
    }
};
extern "C" {
PNAM_PUBLIC PnamFirFft* pnam_fir_fft_create(size_t frames,size_t taps) {
    try {
        g_error.clear();
        require(frames && frames<=1048576 && taps>=2 && taps<=8192,"invalid trainable IR FFT geometry");
        return new PnamFirFft(frames,taps-1);
    } catch(const std::exception& e){g_error=e.what();return nullptr;}
}
PNAM_PUBLIC void pnam_fir_fft_destroy(PnamFirFft* p){delete p;}
PNAM_PUBLIC int pnam_fir_fft_forward(PnamFirFft* p,const float* x,const float* w,float* out){
    return guard([&]{require(p&&x&&w&&out,"invalid trainable IR FFT operands");p->forward(x,w,out);return PNAM_OK;});
}
PNAM_PUBLIC int pnam_fir_fft_backward(PnamFirFft* p,const float* grad,float* dx,float* dh){
    return guard([&]{require(p&&grad&&dx&&dh,"invalid trainable IR FFT adjoint");p->backward(grad,dx,dh);return PNAM_OK;});
}
}

struct PnamTrainingGroup {
    std::vector<float*> params, moments, variances;
    std::vector<size_t> sizes;
    std::vector<float> packed, gradient;
    const float* direct = nullptr;
    std::vector<const float*> gradPtrs;
    bool bound = false;
    void bind(float* const* p, float* const* m, float* const* v,
              const size_t* n, size_t count, size_t expected) {
        require(p && m && v && n && count && count <= 1024, "invalid native parametric group");
        size_t total = 0;
        for (size_t i = 0; i < count; ++i) {
            require(p[i] && m[i] && v[i] && n[i] && n[i] <= expected-total,
                    "native parametric group shape");
            total += n[i];
        }
        require(total == expected, "native parametric parameter count mismatch");
        params.assign(p, p+count); moments.assign(m, m+count); variances.assign(v, v+count);
        sizes.assign(n, n+count);
        direct = nullptr;
        packed.resize(total); gradient.resize(total); gradPtrs.resize(count);
        size_t pos = 0;
        for (size_t i = 0; i < count; ++i) {
            gradPtrs[i] = gradient.data()+pos; pos += sizes[i];
        }
        bound = true;
    }
    void useContiguous(const float* data, size_t count) {
        require(bound && data && count == gradient.size(), "native contiguous parameter count");
        size_t pos = 0;
        for (size_t i = 0; i < sizes.size(); ++i) {
            require(params[i] == data+pos, "native contiguous parameter layout");
            pos += sizes[i];
        }
        direct = data;
    }
    const float* data() const { return direct ? direct : packed.data(); }
    void gather() {
        if (!direct) {
            size_t pos = 0;
            for (size_t i = 0; i < sizes.size(); ++i) {
                std::copy_n(params[i], sizes[i], packed.data()+pos); pos += sizes[i];
            }
        }
        std::fill(gradient.begin(), gradient.end(), 0.f);
    }
};

struct PnamHostParametric {
    bool legacyClock=false,strictFinite=false;
#ifndef PNAM_CPUGRAD_NO_GPU
    PnamGpuEngine* engine = nullptr;
    unsigned mask = 0;
    size_t batch=0,frames=0;
    bool deterministic=false,wide=false,split=false;
    size_t irTail=0;
    bool hostIr=false,fftIr=false,convergence=true,activationReuse=false,joinedRejected=false;
    bool profiling=false,clipZero=false,scalarArithmetic=false;
    struct Joined { size_t batch=0;std::unique_ptr<GpuSideBase> context; };
    Joined joined[2][2], exceptional[2];
    float batchFloor=-300.f;int batchWorkers=1;bool batchResidual=false;
    std::unique_ptr<PnamCpuPool,decltype(&pnam_cpu_pool_destroy)> irPool{nullptr,pnam_cpu_pool_destroy};
    std::vector<std::unique_ptr<PnamSpectral,decltype(&mrstft_destroy)>> irSpectral;
    std::vector<PnamSpectral*> irSpectralPtrs;
    std::vector<float> irPred[2],irErrors[2];
    struct Part {
        PnamGpuEngine* engine=nullptr;
        size_t offset=0, batch=0;
        int side=0,nativeSide=0;
        std::array<float,6> norms{};
        std::vector<float> grad,raw,rawGrad;
        std::vector<std::unique_ptr<PnamFirFft>> fir;
        Joined joined[2];
    };
    std::vector<Part> parts;
    PnamGpuEngine* conditionerEngine(int side) const {
        if(split)for(const auto& part:parts)if(part.side==side)return part.engine;
        return engine;
    }
    bool residentOptimizer = false, deviceConditioner = false, deviceAdam = false;
    bool asyncAdam = false, adamPending = false, scheduled = false;
    bool hostPrefetch=false,devicePrefetch=false,prepared=false;
    int prefetchSlot=-1;
    struct Prepared {
        std::vector<float> x,y;
        std::vector<PnamGpuEngine*> uploaded;
        int slot=0;
    };
    void releasePrepared(Prepared& b) {
        for(auto* e:b.uploaded)pnam_gpu_release_prefetch(e,0,b.slot);
        b.uploaded.clear();
    }
    Prepared prepare(size_t capture,const uint32_t* positions,int slot) {
        Prepared result;result.slot=slot;
        const auto& c=captures.at(capture);
        if(!c.hostInput || scheduled_count(positions,batch)!=batch)return result;
        const size_t in=frames+irTail+PNAM_RECEPTIVE_FIELD;
        result.x.resize(batch*in);result.y.resize(batch*frames);
        for(size_t w=0;w<batch;++w){
            require(positions[w]<=c.maxStart,"native prefetch outside capture");
            std::copy_n(c.hostInput+positions[w],in,result.x.data()+w*in);
            std::copy_n(c.hostTarget+positions[w],frames,result.y.data()+w*frames);
        }
        if(devicePrefetch && split && !hostIr)for(auto& part:parts){
            if(pnam_gpu_prefetch(part.engine,0,slot,result.x.data()+part.offset*in,
                    result.y.data()+part.offset*frames)>0)result.uploaded.push_back(part.engine);
        }
        return result;
    }
    std::vector<float> optimizerWeights, optimizerGradients, optimizerScales;
    std::vector<float> filmAcoustic, filmGradient;
    std::unique_ptr<PnamHyper> hyper[2];
    std::unique_ptr<PnamFilm> film;
    PnamTrainingGroup groups[2];
    PnamHyper::Row hyperRows[2];
    PnamFilm::Row filmRow;
    std::vector<float> acoustic[2], gradients[2];
    struct Capture {
        uint32_t input = 0, target = 0, maxStart = 0;
        const float* hostInput = nullptr;
        const float* hostTarget = nullptr;
        const float* fallbackInput=nullptr;
        const float* fallbackTarget=nullptr;
        std::array<float,PNAM_COEFFS> baseCoeffs{};
        int dynamicLoss=0;
        double floorDbfs=0.,levelWeight=0.;
        size_t recordingHint = std::numeric_limits<size_t>::max();
        std::vector<float> controls, coeffs;
        bool valid = false;
    };
    std::vector<Capture> captures;
    std::vector<uint32_t> offsets, sampledPositions;
    std::vector<float> streamedInput, streamedTarget;
    std::mt19937 sampler{1};
    std::vector<float*> params, moments, variances;
    std::vector<const float*> gradPtrs;
    std::vector<size_t> sizes;
    std::vector<double> rates;
    std::vector<uint8_t> baseRate;
    std::vector<float> adamScratch;
    std::array<double, 6> times{};
    // Exceptional batches keep the native optimizer/session. Use the exact
    // acoustic geometry and the native loss on the original window boundaries.
    int exceptionalStep(const Capture& c,const uint32_t* positions,size_t count) {
        const auto* input=c.hostInput?c.hostInput:c.fallbackInput;
        const auto* target=c.hostTarget?c.hostTarget:c.fallbackTarget;
        require(input && target,"native exceptional batch requires host capture");
        const size_t in=frames+irTail+PNAM_RECEPTIVE_FIELD;
        std::vector<float> x(count*in),y(count*frames);
        for(size_t i=0;i<count;++i){
            std::copy_n(input+positions[i],in,x.data()+i*in);
            std::copy_n(target+positions[i],frames,y.data()+i*frames);
        }
        const bool spectral=c.coeffs[3]!=0.f;
        const bool wantFused=count!=batch && !c.dynamicLoss && !hostIr &&
            coeffs_homogeneous(c.coeffs.data(),int(count));
        const auto ensureLoss=[&]{
            if(!irPool)irPool.reset(pnam_cpu_pool_create(size_t(batchWorkers)));
            require(bool(irPool),"native exceptional loss pool");
            if(spectral)while(irSpectral.size()<count){
                auto* state=mrstft_create_floor(int(frames),0,batchFloor);
                require(state,"native exceptional spectral state");
                irSpectral.emplace_back(state,mrstft_destroy);
                require(!batchResidual || mrstft_enable_residual(state)==PNAM_OK,"native exceptional residual state");
                irSpectralPtrs.push_back(state);
            }
        };
        for(int side=0;side<2;++side)if(mask&(1u<<side)){
            auto* source=conditionerEngine(side);
            const int slot=source->packed?side:0;
            auto& cache=exceptional[side];
            const auto* w=acoustic[side].data();
            auto& grad=gradients[side];
            // Prefer a fused, exactly sized GPU graph for a short homogeneous
            // batch on one device. On VRAM pressure use the existing graphs.
            if(wantFused && size_t(source->options.batch)==batch){
                if(cache.batch!=count){
                    cache.context.reset();cache.batch=count;
                    try{
                        const auto [channels,activation,taps]=source->sideConfig[slot];
                        auto opts=source->options;opts.batch=int(count);
                        if(channels==3)cache.context=std::make_unique<GpuSide<3>>(*source->device,opts,int(count),source->sideHeadScale[slot],activation,taps);
                        else cache.context=std::make_unique<GpuSide<8>>(*source->device,opts,int(count),source->sideHeadScale[slot],activation,taps);
                        sideAt(source,slot).copyTuningTo(*cache.context);
                        if(taps)cache.context->setIrMode(true);
                        if(profiling)cache.context->profile(true);
                    }catch(const std::exception&){cache.context.reset();}
                }
                if(cache.context){
                    cache.context->step(w,x.data(),y.data(),c.coeffs.data(),grad.data(),nullptr);
                    continue;
                }
            }
            ensureLoss();
            // The loss sees only valid windows, even when a GPU arena has
            // spare batch slots. All extra adjoints remain exactly zero.
            struct Run {GpuSideBase* graph;size_t offset,n,capacity;std::vector<float> input;};
            std::vector<Run> runs;
            const auto add=[&](PnamGpuEngine* e,int nativeSide,size_t offset,size_t capacity){
                if(offset>=count)return;
                const size_t n=std::min(capacity,count-offset);
                Run r{&sideAt(e,nativeSide),offset,n,capacity,std::vector<float>(capacity*in,0.f)};
                std::copy_n(x.data()+offset*in,n*in,r.input.data());
                runs.push_back(std::move(r));
            };
            if(split){
                for(auto& part:parts)if(part.side==side)add(part.engine,part.nativeSide,part.offset,part.batch);
            }else add(source,slot,0,batch);
            require(!runs.empty(),"native exceptional GPU partition");
            const bool hostFir=hostIr && irTail;
            const size_t rawFrames=frames+(hostFir?irTail:0);
            std::vector<float> raw(count*rawFrames),pred(count*frames),error(count*frames),dx(count*rawFrames);
            for(auto& r:runs){
                std::vector<float> output(r.capacity*rawFrames);
                r.graph->forward(w,r.input.data(),output.data());
                std::copy_n(output.data(),r.n*rawFrames,raw.data()+r.offset*rawFrames);
            }
            if(!hostFir)pred=raw;
            std::vector<std::unique_ptr<PnamFirFft>> ffts;
            const size_t base=runs.front().graph->count();
            if(hostFir)for(size_t i=0;i<count;++i){
                if(fftIr){
                    ffts.push_back(std::make_unique<PnamFirFft>(frames,irTail));
                    ffts.back()->forward(raw.data()+i*rawFrames,w+base,pred.data()+i*frames);
                }else cpugrad::DirectFirForward(raw.data()+i*rawFrames,w+base,irTail,frames,pred.data()+i*frames);
            }
            const int rc=pnam_cpu_pool_loss(irPool.get(),pred.data(),y.data(),c.coeffs.data(),count,frames,
                spectral?irSpectralPtrs.data():nullptr,convergence,error.data());
            if(rc!=PNAM_OK)return rc;
            std::fill(grad.begin(),grad.end(),0.f);
            if(hostFir){
                std::vector<float> dh(irTail);
                for(size_t i=0;i<count;++i){
                    std::fill(dh.begin(),dh.end(),0.f);
                    if(fftIr)ffts[i]->backward(error.data()+i*frames,dx.data()+i*rawFrames,dh.data());
                    else cpugrad::DirectFirBackward(raw.data()+i*rawFrames,w+base,irTail,frames,
                        error.data()+i*frames,dx.data()+i*rawFrames,dh.data());
                    for(size_t j=0;j<irTail;++j)grad[base+j]+=dh[j];
                }
            }else dx=error;
            for(auto& r:runs){
                std::vector<float> paddedError(r.capacity*rawFrames,0.f),partial(base,0.f);
                std::copy_n(dx.data()+r.offset*rawFrames,r.n*rawFrames,paddedError.data());
                r.graph->backward(w,r.input.data(),paddedError.data(),partial.data());
                for(size_t j=0;j<base;++j)grad[j]+=partial[j];
            }
        }
        return PNAM_OK;
    }
    // A resident conditioner cannot consume a heterogeneous loss or a
    // different geometry. Transfer its exact moments once, then keep the
    // native host optimizer for the remainder of this session.
    std::map<std::string,std::pair<double,size_t>> profileTotals;
    template<class F> void visitProfileGraphs(F fn){
        if(split){
            size_t index[2]{};
            for(auto& part:parts){
                const auto label=std::string(part.engine->packed?"Full+Lite":part.side?"Full":"Lite")+
                    " GPU "+std::to_string(index[part.side]++);
                if(!part.engine->packed || part.side==1 || !(mask&2))
                    fn(sideAt(part.engine,part.nativeSide),label);
                for(auto& cache:part.joined)if(cache.context)fn(*cache.context,label+" joined");
            }
        }else if(engine->packed){
            fn(sideAt(engine,0),"Full+Lite GPU 0");
        }else fn(sideAt(engine,0),mask==1?"Lite GPU 0":"Full GPU 0");
        for(int side=0;side<2;++side){
            const auto label=std::string(side?"Full":"Lite")+" GPU 0";
            for(auto& cache:joined[side])if(cache.context)fn(*cache.context,label+" joined");
            if(exceptional[side].context)fn(*exceptional[side].context,label+" short");
        }
    }
    void beginProfile(){
        if(profiling)visitProfileGraphs([](auto& graph,const auto&){graph.clearKernelTimes();});
    }
    void endProfile(){
        if(!profiling)return;
        std::map<std::string,double> batchTimes;
        visitProfileGraphs([&](auto& graph,const auto& label){
            double us=0.;size_t count=0;
            for(size_t i=0;;++i){
                const char* name=graph.kernelTime(i,&us,&count);
                if(!name)break;
                if(count)batchTimes[std::string(label)+" "+name]+=us/1000.;
            }
            graph.clearKernelTimes();
        });
        for(auto& [key,ms]:batchTimes){auto& row=profileTotals[key];row.first+=ms;++row.second;}
    }
    void leaveResident(){
        if(!residentOptimizer)return;
        for(int side=0;side<2;++side){
            if(film && side!=1)continue;
            if(!(mask&(1u<<side)))continue;
            auto& group=groups[film?0:side];
            auto* device=conditionerEngine(side);
            if(device->packed)require(pnam_gpu_select_conditioner(device,side)==PNAM_OK,"resident conditioner selection");
            const size_t base=group.sizes[0],net=group.gradient.size()-base;
            std::vector<float> n(net),bm(2*base),nm(2*net);
            require(pnam_gpu_resident_sync(device,group.params[0],n.data(),bm.data(),nm.data())==PNAM_OK,
                    "native resident optimizer migration");
            std::copy_n(bm.data(),base,group.moments[0]);std::copy_n(bm.data()+base,base,group.variances[0]);
            size_t offset=0;
            for(size_t j=1;j<group.sizes.size();++j){
                const size_t len=group.sizes[j];
                std::copy_n(n.data()+offset,len,group.params[j]);
                std::copy_n(nm.data()+offset,len,group.moments[j]);
                std::copy_n(nm.data()+net+offset,len,group.variances[j]);offset+=len;
            }
        }
        residentOptimizer=false;
    }
    bool joinedMse(const Capture& c,const uint32_t* positions,size_t count) {
        if(!activationReuse || joinedRejected || deterministic || irTail || hostIr ||
                !c.hostInput || c.dynamicLoss || frames>8192 || c.coeffs[1]!=0.f || c.coeffs[2]!=0.f ||
                c.coeffs[3]!=0.f || c.coeffs[4]!=0.f)return false;
        std::unordered_map<uint32_t,size_t> byPosition;
        for(size_t i=0;i<count;++i)byPosition[positions[i]]=i;
        std::vector<uint8_t> used(count);
        std::vector<size_t> paired,solo;
        for(size_t i=0;i<count;++i){
            if(used[i])continue;
            const auto next=uint64_t(positions[i])+frames;
            const auto it=next<=std::numeric_limits<uint32_t>::max()?byPosition.find(uint32_t(next)):byPosition.end();
            if(it!=byPosition.end() && it->second!=i && !used[it->second]){
                paired.push_back(i);used[it->second]=1;
            }else solo.push_back(i);
            used[i]=1;
        }
        if(paired.empty())return false;
        const std::vector<size_t>* groups[2]={&paired,&solo};
        try{
            for(int side=0;side<2;++side)if(mask&(1u<<side)){
                auto& gradient=gradients[side];
                std::fill(gradient.begin(),gradient.end(),0.f);
                const auto run=[&](PnamGpuEngine* source,int slot,const std::vector<size_t>* const* assignments,
                                   Joined* caches,std::vector<float>& result){
                    const auto [channels,activation,taps]=source->sideConfig[slot];
                    require(!taps,"joined FIR unavailable");
                    result.assign(gradient.size(),0.f);
                    std::vector<float> partial(gradient.size());
                    for(int g=0;g<2;++g){
                        const auto& selected=*assignments[g];
                        const size_t n=selected.size();if(!n)continue;
                        const size_t f=(g==0?2:1)*frames, in=f+PNAM_RECEPTIVE_FIELD;
                        auto& cache=caches[g];
                        if(!cache.context || cache.batch!=n){
                            cache.context.reset();
                            auto opts=source->options;opts.batch=int(n);opts.frames=int(f);
                            if(channels==3)cache.context=std::make_unique<GpuSide<3>>(*source->device,opts,int(n),source->sideHeadScale[slot],activation,0);
                            else cache.context=std::make_unique<GpuSide<8>>(*source->device,opts,int(n),source->sideHeadScale[slot],activation,0);
                            sideAt(source,slot).copyTuningTo(*cache.context);
                            if(profiling)cache.context->profile(true);
                            cache.batch=n;
                        }
                        std::vector<float> x(n*in),y(n*f),co(n*PNAM_COEFFS);
                        for(size_t j=0;j<n;++j){
                            const auto i=selected[j];
                            std::copy_n(c.hostInput+positions[i],in,x.data()+j*in);
                            std::copy_n(c.hostTarget+positions[i],f,y.data()+j*f);
                            std::copy_n(c.coeffs.data()+i*PNAM_COEFFS,PNAM_COEFFS,co.data()+j*PNAM_COEFFS);
                        }
                        cache.context->step(acoustic[side].data(),x.data(),y.data(),co.data(),partial.data(),nullptr);
                        for(size_t j=0;j<result.size();++j)result[j]+=partial[j];
                    }
                };
                if(split){
                    // Distribute whole joined units by partition capacity,
                    // allowing pairs to cross the original window boundary.
                    // Stable load ties preserve reproducible reduction order.
                    std::vector<Part*> selectedParts;
                    for(auto& part:parts)if(part.side==side)selectedParts.push_back(&part);
                    require(!selectedParts.empty(),"missing native joined partitions");
                    std::vector<std::array<std::vector<size_t>,2>> assignments(selectedParts.size());
                    std::vector<size_t> load(selectedParts.size(),0);
                    for(int g=0;g<2;++g)for(auto i:*groups[g]){
                        size_t best=0;
                        for(size_t j=1;j<selectedParts.size();++j)
                            if(double(load[j])/selectedParts[j]->batch < double(load[best])/selectedParts[best]->batch)best=j;
                        assignments[best][g].push_back(i);load[best]+=g==0?2:1;
                    }
                    std::vector<std::future<void>> jobs;
                    for(size_t i=0;i<selectedParts.size();++i){
                        jobs.push_back(std::async(std::launch::async,[&,i]{
                            auto* part=selectedParts[i];
                            const std::vector<size_t>* assigned[2]={&assignments[i][0],&assignments[i][1]};
                            run(part->engine,part->nativeSide,assigned,part->joined,part->grad);
                        }));
                    }
                    for(auto& job:jobs)job.get();
                    for(auto& part:parts)if(part.side==side)
                        for(size_t j=0;j<gradient.size();++j)gradient[j]+=part.grad[j];
                }else{
                    auto* source=conditionerEngine(side);
                    std::vector<float> result;
                    run(source,source->packed?side:0,groups,joined[side],result);
                    gradient.swap(result);
                }
            }
            return true;
        }catch(const std::exception&){
            joinedRejected=true;
            for(auto& side:joined)for(auto& shape:side)shape.context.reset();
            for(auto& part:parts)for(auto& shape:part.joined)shape.context.reset();
            return false;
        }
    }
    void finishAdam() {
        if (!adamPending) return;
        require(pnam_gpu_adam_finish(engine, optimizerWeights.data()) == PNAM_OK,
                "native async GPU Adam finish failed");
        size_t offset=0;
        for(size_t j=0;j<sizes.size();++j){
            std::copy_n(optimizerWeights.data()+offset,sizes[j],params[j]); offset+=sizes[j];
        }
        adamPending=false;
    }
    void bindOptimizer() {
        params.clear(); moments.clear(); variances.clear(); gradPtrs.clear();
        sizes.clear(); rates.clear(); baseRate.clear();
        for (int i = 0; i < 2; ++i) {
            auto& g = groups[i];
            if (!g.bound) continue;
            for (size_t j = 0; j < g.sizes.size(); ++j) {
                params.push_back(g.params[j]); moments.push_back(g.moments[j]);
                variances.push_back(g.variances[j]); gradPtrs.push_back(g.gradPtrs[j]);
                sizes.push_back(g.sizes[j]); rates.push_back(0.); baseRate.push_back(j == 0);
            }
        }
        if (!sizes.empty()) adamScratch.resize(*std::max_element(sizes.begin(), sizes.end()));
    }
#endif
};

extern "C" {

PNAM_PUBLIC PnamHostParametric* pnam_host_parametric_create(PnamGpuEngine* e,
        const PnamHyper* lite, const PnamHyper* full, const PnamFilm* film, unsigned mask) {
#if !defined(PNAM_CPUGRAD_NO_GPU) && !defined(PNAM_CPUGRAD_NO_GRAPH)
    try {
        g_error.clear();
        require(e && mask && mask <= 3 &&
                ((mask == 3 && e->packed && e->sides.size() == 2) ||
                 (mask != 3 && !e->packed && e->sides.size() == 1)),
                "native parametric step requires one packed or single-width GPU engine");
        require(film ? (!lite && !full) : ((bool(lite) == bool(mask&1)) && (bool(full) == bool(mask&2))),
                "native parametric conditioner layout");
        auto p = std::make_unique<PnamHostParametric>();
        p->engine = e; p->mask = mask;p->batch=e->options.batch;p->frames=e->options.frames;
        p->deterministic = e->options.deterministic != 0;
        // Keep the fixed-order scalar conditioner and Adam in deterministic
        // sessions, even when both acoustic graphs share a submission.
        p->wide = p->deterministic;
        if (film) {
            p->film = std::make_unique<PnamFilm>(*film);
            p->film->mlp.eigen = !p->deterministic;
        } else {
            if (lite) { p->hyper[0] = std::make_unique<PnamHyper>(*lite); p->hyper[0]->mlp.eigen = !p->deterministic; }
            if (full) { p->hyper[1] = std::make_unique<PnamHyper>(*full); p->hyper[1]->mlp.eigen = !p->deterministic; }
        }
        for (int side = 0; side < 2; ++side) {
            if (!(mask & (1u<<side))) continue;
            const size_t n = sideAt(e, e->packed ? side : 0).count();
            const size_t expected = film ? (side ? film->fullCount : film->liteCount) : p->hyper[side]->count;
            require(n == expected, "native parametric acoustic dimensions");
            p->acoustic[side].resize(n); p->gradients[side].resize(n);
        }
        p->offsets.resize(size_t(e->options.batch)*2);
        p->sampledPositions.resize(size_t(e->options.batch));
        return p.release();
    } catch (const std::exception& ex) { g_error = ex.what(); return nullptr; }
#else
    (void)e; (void)lite; (void)full; (void)film; (void)mask;
    fail("native host parametric step unavailable"); return nullptr;
#endif
}
PNAM_PUBLIC PnamHostParametric* pnam_host_parametric_create_split(
        PnamGpuEngine* const* engines,const int* sides,size_t n,size_t batch,
        const PnamHyper* lite,const PnamHyper* full,const PnamFilm* film,unsigned mask,int wide,
        int irTail,int hostIr,int fftIr,float floor,int residual,int convergence,int workers) {
#if !defined(PNAM_CPUGRAD_NO_GPU) && !defined(PNAM_CPUGRAD_NO_GRAPH)
    try{
        g_error.clear();
        require(engines && sides && n && n<=512 && batch && mask && mask<=3 && engines[0],
                "invalid native separate GPU session");
        require(film ? (!lite && !full) : ((bool(lite)==bool(mask&1)) && (bool(full)==bool(mask&2))),
                "invalid native split conditioner layout");
        auto p=std::make_unique<PnamHostParametric>();
        p->engine=engines[0];p->split=true;p->batch=batch;p->mask=mask;
        require(irTail>=0 && irTail<=8191 && (!irTail || !film) &&
                engines[0]->options.frames>(hostIr?irTail:0),"native FIR GPU geometry");
        p->irTail=size_t(irTail);p->hostIr=hostIr!=0;p->fftIr=fftIr!=0;p->convergence=convergence!=0;
        p->batchFloor=floor;p->batchResidual=residual!=0;p->batchWorkers=std::max(1,workers);
        p->frames=engines[0]->options.frames-(hostIr?irTail:0);
        if(p->hostIr){
            p->irPool.reset(pnam_cpu_pool_create(size_t(std::max(1,workers))));
            require(bool(p->irPool),"native GPU FIR loss pool");
            if(p->frames>1024)for(size_t i=0;i<batch;++i){
                auto* state=mrstft_create_floor(int(p->frames),0,floor);
                require(state,"native GPU FIR spectral state");
                p->irSpectral.emplace_back(state,mrstft_destroy);
                require(!residual || mrstft_enable_residual(state)==PNAM_OK,"native GPU FIR residual state");
                p->irSpectralPtrs.push_back(state);
            }
        }
        p->deterministic=engines[0]->options.deterministic;p->wide=wide;
        if(film){
            p->film=std::make_unique<PnamFilm>(*film);p->film->mlp.eigen=!p->deterministic;
        }else{
            if(lite){p->hyper[0]=std::make_unique<PnamHyper>(*lite);p->hyper[0]->mlp.eigen=!p->deterministic;}
            if(full){p->hyper[1]=std::make_unique<PnamHyper>(*full);p->hyper[1]->mlp.eigen=!p->deterministic;}
        }
        size_t offset[2]{};
        for(size_t i=0;i<n;++i){
            auto* e=engines[i];const int side=sides[i];
            require(e && side>=0 && side<=1 && (mask&(1u<<side)) && (!e->packed || hostIr) && !e->sides.empty()
                && size_t(e->options.frames)==p->frames+(p->hostIr?p->irTail:0) && size_t(e->options.batch)<=batch-offset[side],
                "native split geometry mismatch");
            for(size_t j=0;j<i;++j)require(engines[j]!=e || (hostIr && e->packed && sides[j]!=side),"duplicate native split GPU context");
            const int nativeSide=e->packed?side:0;
            const size_t count=sideAt(e,nativeSide).count();
            const size_t expected=film?(side?film->fullCount:film->liteCount):p->hyper[side]->count;
            require(count+(p->hostIr?p->irTail:0)==expected,"native split acoustic shape mismatch");
            PnamHostParametric::Part part;part.engine=e;part.side=side;part.nativeSide=nativeSide;part.offset=offset[side];
            part.batch=e->options.batch;part.grad.resize(expected);
            if(p->hostIr){
                part.raw.resize(part.batch*(p->frames+p->irTail));part.rawGrad.resize(part.raw.size());
                if(p->fftIr && p->irTail)for(size_t w=0;w<part.batch;++w)
                    part.fir.push_back(std::make_unique<PnamFirFft>(p->frames,p->irTail));
                p->irPred[side].resize(batch*p->frames);p->irErrors[side].resize(batch*p->frames);
            }
            p->parts.push_back(std::move(part));offset[side]+=e->options.batch;
            p->acoustic[side].resize(expected);p->gradients[side].resize(expected);
        }
        for(int side=0;side<2;++side)require(offset[side]==((mask&(1u<<side))?batch:0),"native split batch size mismatch");
        p->offsets.resize(batch*2);p->sampledPositions.resize(batch);
        return p.release();
    }catch(const std::exception& e){g_error=e.what();return nullptr;}
#else
    (void)engines;(void)sides;(void)n;(void)batch;(void)lite;(void)full;(void)film;(void)mask;(void)wide;
    (void)irTail;(void)hostIr;(void)fftIr;(void)floor;(void)residual;(void)convergence;(void)workers;
    fail("native split GPU session unavailable");return nullptr;
#endif
}
PNAM_PUBLIC int pnam_host_parametric_options(PnamHostParametric* p,int resident,int conditioner,int adam,int async) {
#if !defined(PNAM_CPUGRAD_NO_GPU) && !defined(PNAM_CPUGRAD_NO_GRAPH)
    return guard([&]{
        require(p && (!resident || p->mask==3)
                && (!adam || bool(p->engine->gpuAdam)) && (!async || adam),
                "native GPU training options unavailable");
        p->residentOptimizer=resident!=0;p->deviceConditioner=conditioner!=0;
        p->deviceAdam=adam!=0;p->asyncAdam=async!=0;
        if(p->film && p->deviceConditioner){
            p->filmAcoustic.resize(p->film->fullCount);
            p->filmGradient.resize(p->film->fullCount);
        }
        if(p->deviceAdam){
            const size_t total=std::accumulate(p->sizes.begin(),p->sizes.end(),size_t(0));
            p->optimizerWeights.resize(total);p->optimizerGradients.resize(total);
            p->optimizerScales.resize(p->sizes.size());
        }
        return PNAM_OK;
    });
#else
    (void)p;(void)resident;(void)conditioner;(void)adam;(void)async;
    return fail("native GPU training options unavailable");
#endif
}
PNAM_PUBLIC int pnam_host_parametric_prefetch_options(PnamHostParametric* p,int host,int device){
#if !defined(PNAM_CPUGRAD_NO_GPU) && !defined(PNAM_CPUGRAD_NO_GRAPH)
    return guard([&]{require(p && (!device || (host && p->split)),"invalid native prefetch options");
        p->hostPrefetch=host!=0;p->devicePrefetch=device!=0;return PNAM_OK;});
#else
    (void)p;(void)host;(void)device;return fail("native prefetch unavailable");
#endif
}
PNAM_PUBLIC int pnam_host_parametric_activation_options(PnamHostParametric* p,int reuse){
#if !defined(PNAM_CPUGRAD_NO_GPU) && !defined(PNAM_CPUGRAD_NO_GRAPH)
    return guard([&]{require(p,"invalid native activation reuse session");p->activationReuse=reuse!=0;return PNAM_OK;});
#else
    (void)p;(void)reuse;return fail("native activation reuse unavailable");
#endif
}
PNAM_PUBLIC int pnam_host_parametric_batch_options(PnamHostParametric* p,float floor,int residual,int convergence,int workers){
#if !defined(PNAM_CPUGRAD_NO_GPU) && !defined(PNAM_CPUGRAD_NO_GRAPH)
    return guard([&]{require(p && workers>0,"invalid native batch options");
        p->batchFloor=floor;p->batchResidual=residual!=0;p->convergence=convergence!=0;p->batchWorkers=workers;return PNAM_OK;});
#else
    (void)p;(void)floor;(void)residual;(void)convergence;(void)workers;return fail("native batch options unavailable");
#endif
}
PNAM_PUBLIC int pnam_host_parametric_resident_active(PnamHostParametric* p){
#ifndef PNAM_CPUGRAD_NO_GPU
    return p && p->residentOptimizer;
#else
    (void)p;return 0;
#endif
}
PNAM_PUBLIC int pnam_host_parametric_capture_batch(PnamHostParametric* p,size_t index,const float* input,const float* target,
        int dynamicLoss,double floor,double levelWeight){
#if !defined(PNAM_CPUGRAD_NO_GPU) && !defined(PNAM_CPUGRAD_NO_GRAPH)
    return guard([&]{require(p && index<p->captures.size() && p->captures[index].valid && input && target &&
        (dynamicLoss==0||dynamicLoss==PNAM_LOSS_SEGMENT_ESR||dynamicLoss==PNAM_LOSS_DUAL_FILE_ESR_LEVEL) &&
        isFinite(floor) && isFinite(levelWeight),"invalid native capture batch options");
        auto& c=p->captures[index];c.fallbackInput=input;c.fallbackTarget=target;
        c.dynamicLoss=dynamicLoss;c.floorDbfs=floor;c.levelWeight=levelWeight;return PNAM_OK;});
#else
    (void)p;(void)index;(void)input;(void)target;(void)dynamicLoss;(void)floor;(void)levelWeight;
    return fail("native capture batch options unavailable");
#endif
}
PNAM_PUBLIC void pnam_host_parametric_destroy(PnamHostParametric* p) { delete p; }

PNAM_PUBLIC int pnam_host_parametric_bind(PnamHostParametric* p, int group,
        float* const* params, float* const* moments, float* const* variances,
        const size_t* sizes, size_t count) {
#if !defined(PNAM_CPUGRAD_NO_GPU) && !defined(PNAM_CPUGRAD_NO_GRAPH)
    return guard([&] {
        require(p && group >= 0 && group < 2, "native parametric group missing");
        require(p->film ? group == 0 : bool(p->hyper[group]), "native parametric inactive group");
        const size_t n = p->film ? p->film->paramCount() : p->hyper[group]->paramCount();
        p->groups[group].bind(params, moments, variances, sizes, count, n);
        p->bindOptimizer();
        return PNAM_OK;
    });
#else
    (void)p; (void)group; (void)params; (void)moments; (void)variances; (void)sizes; (void)count;
    return fail("native host parametric step unavailable");
#endif
}
PNAM_PUBLIC int pnam_host_parametric_contiguous(PnamHostParametric* p, int group,
        const float* data, size_t count) {
#if !defined(PNAM_CPUGRAD_NO_GPU) && !defined(PNAM_CPUGRAD_NO_GRAPH)
    return guard([&] {
        require(p && group >= 0 && group < 2, "native parametric group missing");
        p->groups[group].useContiguous(data, count);
        return PNAM_OK;
    });
#else
    (void)p; (void)group; (void)data; (void)count;
    return fail("native host parametric step unavailable");
#endif
}
PNAM_PUBLIC int pnam_host_parametric_capture(PnamHostParametric* p, size_t index,
        uint32_t input, uint32_t target, uint32_t maxStart, const float* controls,
        size_t controlCount, const float* coeffs) {
#if !defined(PNAM_CPUGRAD_NO_GPU) && !defined(PNAM_CPUGRAD_NO_GRAPH)
    return guard([&] {
        require(p && !p->hostIr && !p->irTail && controls && coeffs && index < (1u<<20), "invalid native parametric capture");
        const size_t n = p->film ? p->film->mlp.inputCount() : p->hyper[(p->mask&1) ? 0 : 1]->mlp.inputCount();
        require(controlCount == n && coeffs_valid(coeffs, 1) && coeffs[4] == 0.f,
                "native parametric capture coefficients or controls");
        require(coeffs[3] == 0.f || p->frames > 1024, "MR-STFT requires frames > 1024");
        require(uint64_t(input)+maxStart <= UINT32_MAX &&
                uint64_t(target)+maxStart+PNAM_RECEPTIVE_FIELD <= UINT32_MAX, "native capture offset overflow");
        if (p->captures.size() <= index) p->captures.resize(index+1);
        auto& c = p->captures[index];
        c.input = input; c.target = target; c.maxStart = maxStart;
        c.hostInput = c.hostTarget = nullptr;
        c.recordingHint = std::numeric_limits<size_t>::max();
        c.controls.assign(controls, controls+n);
        std::copy_n(coeffs,PNAM_COEFFS,c.baseCoeffs.data());
        c.coeffs.resize(size_t(p->batch)*PNAM_COEFFS);
        for (int w = 0; w < p->batch; ++w)
            std::copy_n(coeffs, PNAM_COEFFS, c.coeffs.data()+size_t(w)*PNAM_COEFFS);
        c.valid = true; return PNAM_OK;
    });
#else
    (void)p; (void)index; (void)input; (void)target; (void)maxStart; (void)controls; (void)controlCount; (void)coeffs;
    return fail("native host parametric step unavailable");
#endif
}

PNAM_PUBLIC int pnam_host_parametric_capture_host(PnamHostParametric* p,size_t index,
        const float* input,const float* target,uint32_t maxStart,const float* controls,
        size_t controlCount,const float* coeffs) {
#if !defined(PNAM_CPUGRAD_NO_GPU) && !defined(PNAM_CPUGRAD_NO_GRAPH)
    return guard([&]{
        require(p && input && target && controls && coeffs && index<(1u<<20),"invalid native streamed capture");
        const size_t n=p->film?p->film->mlp.inputCount():p->hyper[(p->mask&1)?0:1]->mlp.inputCount();
        require(controlCount==n && coeffs_valid(coeffs,1) && coeffs[4]==0.f,
                "native streamed capture coefficients or controls");
        require(coeffs[3]==0.f || p->frames>1024,"MR-STFT requires frames > 1024");
        if(p->captures.size()<=index)p->captures.resize(index+1);
        auto& c=p->captures[index];c.hostInput=input;c.hostTarget=target;c.maxStart=maxStart;
        c.recordingHint=std::numeric_limits<size_t>::max();
        c.controls.assign(controls,controls+n);
        std::copy_n(coeffs,PNAM_COEFFS,c.baseCoeffs.data());
        c.coeffs.resize(size_t(p->batch)*PNAM_COEFFS);
        for(int w=0;w<p->batch;++w)
            std::copy_n(coeffs,PNAM_COEFFS,c.coeffs.data()+size_t(w)*PNAM_COEFFS);
        c.valid=true;
        const size_t frames=size_t(p->frames),batch=size_t(p->batch);
        p->streamedInput.resize(batch*(frames+p->irTail+PNAM_RECEPTIVE_FIELD));
        p->streamedTarget.resize(batch*frames);
        return PNAM_OK;
    });
#else
    (void)p;(void)index;(void)input;(void)target;(void)maxStart;(void)controls;(void)controlCount;(void)coeffs;
    return fail("native host parametric step unavailable");
#endif
}

PNAM_PUBLIC int pnam_host_parametric_step(PnamHostParametric* p, size_t capture,
        const uint32_t* positions, size_t count, size_t step, double audioRate,
        double hyperRate, double decay, double clip, int adamw) {
#if !defined(PNAM_CPUGRAD_NO_GPU) && !defined(PNAM_CPUGRAD_NO_GRAPH)
    return guard([&]() -> int {
        require(p && positions && step && count && count <= size_t(p->batch) &&
                capture < p->captures.size() && p->captures[capture].valid, "native parametric invalid batch");
        require(isFinite(audioRate) && isFinite(hyperRate) && isFinite(decay) && isFinite(clip),
                "native parametric invalid optimizer settings");
        const auto started = GpuStepTiming::Clock::now();
        p->beginProfile();
        struct EndProfile {PnamHostParametric* p;~EndProfile(){try{p->endProfile();}catch(...){}}} profileGuard{p};
        auto& c = p->captures[capture];
        const size_t frames=size_t(p->frames), inputFrames=frames+p->irTail+PNAM_RECEPTIVE_FIELD;
        for(size_t i=0;i<count;++i)require(positions[i]<=c.maxStart,"native batch outside capture");
        if(count!=p->batch || c.dynamicLoss || c.coeffs[0]!=c.baseCoeffs[0] || c.coeffs[1]!=c.baseCoeffs[1])
            native_batch_coefficients(c.baseCoeffs.data(),c.coeffs.data(),count,p->batch,frames,c.dynamicLoss,
                c.floorDbfs,c.levelWeight,c.hostTarget?c.hostTarget:c.fallbackTarget,positions);
        const bool exceptional=count!=p->batch || !coeffs_homogeneous(c.coeffs.data(),int(count)) ||
                (c.dynamicLoss && c.coeffs[4]!=0.f && p->engine->packed &&
                !(static_cast<GpuSide<3>&>(*p->engine->sides[0]).useDeviceLevel(true) &&
                  static_cast<GpuSide<8>&>(*p->engine->sides[1]).useDeviceLevel(true)));
        for (size_t w = 0; w < count; ++w) {
            require(positions[w] <= c.maxStart, "native parametric window outside capture");
            if(c.hostInput){
                if(p->prepared)continue;
                std::copy_n(c.hostInput+positions[w],inputFrames,p->streamedInput.data()+w*inputFrames);
                std::copy_n(c.hostTarget+positions[w],frames,p->streamedTarget.data()+w*frames);
            } else {
                p->offsets[2*w] = c.input + positions[w];
                p->offsets[2*w+1] = c.target + positions[w] + PNAM_RECEPTIVE_FIELD;
            }
        }
        const auto startedOptimizer = GpuStepTiming::Clock::now();
        p->finishAdam();
        if(exceptional && p->residentOptimizer)p->leaveResident();
        if(p->residentOptimizer){
            const int slots[2]={p->film?1:0,1};
            const int n=p->film?1:2;
            double norm=0.;
            for(int i=0;i<n;++i){
                auto* device=p->conditionerEngine(slots[i]);
                int rc=device->packed?pnam_gpu_select_conditioner(device,slots[i]):PNAM_OK;if(rc!=PNAM_OK)return rc;
                double sq=0.;
                rc=pnam_gpu_resident_prepare(device,c.controls.data(),
                    c.hostInput?p->streamedInput.data():nullptr,c.hostInput?p->streamedTarget.data():nullptr,
                    c.coeffs.data(),c.hostInput?nullptr:p->offsets.data(),&sq);
                if(rc!=PNAM_OK)return rc;
                norm+=sq;
            }
            if(!isFinite(norm))return PNAM_ERR_NONFINITE;
            const auto residentPrepared=GpuStepTiming::Clock::now();
            const float scale=float((clip>0. || p->clipZero)?std::min(1.,clip/(std::sqrt(norm)+1e-6)):1.);
            for(int i=0;i<n;++i){
                auto* device=p->conditionerEngine(slots[i]);
                int rc=device->packed?pnam_gpu_select_conditioner(device,slots[i]):PNAM_OK;if(rc!=PNAM_OK)return rc;
                rc=pnam_gpu_resident_update(device,step,float(audioRate),float(hyperRate),float(decay),scale,adamw);
                if(rc!=PNAM_OK)return rc;
            }
            p->times[0]+=1;
            p->times[1]+=GpuStepTiming::ms(started,startedOptimizer);
            p->times[3]+=GpuStepTiming::ms(startedOptimizer,residentPrepared);
            p->times[5]+=GpuStepTiming::ms(residentPrepared,GpuStepTiming::Clock::now());
            return PNAM_OK;
        }
        for (int side = 0; side < 2; ++side)
            if (p->film ? side == 0 : bool(p->hyper[side])) {
                require(p->groups[side].bound, "native parametric group unbound");
                p->groups[side].gather();
            }
        const auto prepared = GpuStepTiming::Clock::now();
        if(p->deviceConditioner) {
            for(int side=0;side<2;++side){
                if(p->film && side!=((p->mask&2)?1:0))continue;
                if(!(p->mask&(1u<<side)))continue;
                auto& group=p->groups[p->film?0:side];
                const size_t base=p->film?p->film->fullCount:p->hyper[side]->count;
                auto* device=p->conditionerEngine(side);
                int rc=device->packed?pnam_gpu_select_conditioner(device,side):PNAM_OK;if(rc!=PNAM_OK)return rc;
                rc=pnam_gpu_conditioner_forward(device,group.data(),group.data()+base,c.controls.data(),
                    p->film?p->filmAcoustic.data():p->acoustic[side].data());
                if(rc!=PNAM_OK)return rc;
                if(p->film){
                    if(p->mask&2)std::copy(p->filmAcoustic.begin(),p->filmAcoustic.end(),p->acoustic[1].begin());
                    if(p->mask&1)for(size_t k=0;k<p->film->liteIndex.size();++k)p->acoustic[0][k]=p->filmAcoustic[p->film->liteIndex[k]];
                }
            }
        } else if (p->film)
            p->film->forwardRow(p->groups[0].data(), c.controls.data(), p->filmRow,
                                p->acoustic[0].empty() ? nullptr : p->acoustic[0].data(),
                                p->acoustic[1].empty() ? nullptr : p->acoustic[1].data());
        else
            for (int side = 0; side < 2; ++side)
                if (p->hyper[side]) p->hyper[side]->forwardRow(p->groups[side].data(),
                    c.controls.data(), p->hyperRows[side], p->acoustic[side].data());
        const auto conditioned = GpuStepTiming::Clock::now();
        int status;
        if(p->joinedMse(c,positions,count))status=PNAM_OK;
        else if(exceptional)status=p->exceptionalStep(c,positions,count);
        else if(p->split) {
            // Each context has independent command buffers. Split MR-STFT
            // combines the per-part norms before *any* gradient is finalized.
            const auto execute=[&](auto fn)->int{
                if(p->deterministic || p->parts.size()==1 || p->engine->packed){
                    for(auto& part:p->parts){const int rc=fn(part);if(rc!=PNAM_OK)return rc;}
                    return PNAM_OK;
                }
                std::vector<std::future<int>> jobs;
                for(auto& part:p->parts)jobs.push_back(std::async(std::launch::async,[&fn,ptr=&part]{return fn(*ptr);}));
                int result=PNAM_OK;
                for(auto& job:jobs){const int rc=job.get();if(rc!=PNAM_OK && result==PNAM_OK)result=rc;}
                if(result!=PNAM_OK)fail("native split GPU part failed",result);
                return result;
            };
            size_t partsPerSide[2]{};
            for(auto& part:p->parts)++partsPerSide[part.side];
            const bool spectral=c.coeffs[3]!=0.f;
            if(p->hostIr){
                require(c.hostInput,"native host FIR requires streamed audio");
                const size_t rawFrames=frames+p->irTail;
                status=execute([&](auto& part)->int{
                    const size_t base=sideAt(part.engine,part.nativeSide).count();
                    const auto* w=p->acoustic[part.side].data();
                    const auto* x=p->streamedInput.data()+part.offset*inputFrames;
                    const int rc=pnam_gpu_forward(part.engine,part.nativeSide,w,x,nullptr,part.raw.data(),nullptr);
                    if(rc!=PNAM_OK)return rc;
                    for(size_t j=0;j<part.batch;++j){
                        auto* out=p->irPred[part.side].data()+(part.offset+j)*frames;
                        const auto* raw=part.raw.data()+j*rawFrames;
                        if(!p->irTail)std::copy_n(raw,frames,out);
                        else if(p->fftIr)part.fir[j]->forward(raw,w+base,out);
                        else cpugrad::DirectFirForward(raw,w+base,p->irTail,frames,out);
                    }
                    return PNAM_OK;
                });
                if(status!=PNAM_OK)return status;
                for(int side=0;side<2;++side)if(p->mask&(1u<<side)){
                    status=pnam_cpu_pool_loss(p->irPool.get(),p->irPred[side].data(),p->streamedTarget.data(),
                        c.coeffs.data(),count,frames,spectral?p->irSpectralPtrs.data():nullptr,p->convergence,p->irErrors[side].data());
                    if(status!=PNAM_OK)return status;
                }
                status=execute([&](auto& part)->int{
                    const size_t base=sideAt(part.engine,part.nativeSide).count();
                    const auto* w=p->acoustic[part.side].data();
                    auto* tailGrad=part.grad.data()+base;
                    std::fill_n(tailGrad,p->irTail,0.f);
                    std::vector<float> dh(p->irTail);
                    for(size_t j=0;j<part.batch;++j){
                        const auto* error=p->irErrors[part.side].data()+(part.offset+j)*frames;
                        auto* dx=part.rawGrad.data()+j*rawFrames;
                        if(!p->irTail)std::copy_n(error,frames,dx);
                        else if(p->fftIr)part.fir[j]->backward(error,dx,dh.data());
                        else{
                            std::fill(dh.begin(),dh.end(),0.f);
                            cpugrad::DirectFirBackward(part.raw.data()+j*rawFrames,w+base,p->irTail,frames,error,dx,dh.data());
                        }
                        for(size_t k=0;k<p->irTail;++k)tailGrad[k]+=dh[k];
                    }
                    return pnam_gpu_backward(part.engine,part.nativeSide,part.rawGrad.data(),part.grad.data());
                });
                if(status!=PNAM_OK)return status;
            }else{
            status=execute([&](auto& part){
                const auto* w=p->acoustic[part.side].data();
                const auto* x=c.hostInput?p->streamedInput.data()+part.offset*inputFrames:nullptr;
                const auto* y=c.hostInput?p->streamedTarget.data()+part.offset*frames:nullptr;
                const auto* offsets=c.hostInput?nullptr:p->offsets.data()+2*part.offset;
                const auto* co=c.coeffs.data()+PNAM_COEFFS*part.offset;
                if(spectral && partsPerSide[part.side]>1)
                    return offsets?pnam_gpu_step_begin_resident(part.engine,0,w,offsets,co,int(count),part.norms.data()):
                        pnam_gpu_step_begin(part.engine,0,w,x,y,co,int(count),part.norms.data());
                return offsets?pnam_gpu_step_resident(part.engine,0,w,offsets,co,part.grad.data()):
                    pnam_gpu_step(part.engine,0,w,x,y,co,part.grad.data(),nullptr);
            });
            if(status!=PNAM_OK)return status;
            if(spectral){
                std::array<float,6> norms[2]{};
                for(int side=0;side<2;++side)for(size_t k=0;k<6;++k){
                    double total=0.;for(auto& part:p->parts)if(part.side==side)total+=double(part.norms[k])*part.norms[k];
                    norms[side][k]=float(std::sqrt(total));
                }
                status=execute([&](auto& part){
                    return partsPerSide[part.side]>1?pnam_gpu_step_finish(part.engine,0,norms[part.side].data(),part.grad.data(),nullptr):PNAM_OK;
                });
                if(status!=PNAM_OK)return status;
            }
            }
            for(int side=0;side<2;++side)std::fill(p->gradients[side].begin(),p->gradients[side].end(),0.f);
            for(auto& part:p->parts)for(size_t j=0;j<part.grad.size();++j)p->gradients[part.side][j]+=part.grad[j];
        } else if (p->mask == 3)
            status = packedStepImpl(p->engine, p->acoustic[0].data(), p->acoustic[1].data(),
                c.hostInput?p->streamedInput.data():nullptr,c.hostInput?p->streamedTarget.data():nullptr,
                c.hostInput?nullptr:p->offsets.data(), c.coeffs.data(), p->gradients[0].data(),
                p->gradients[1].data(), &c.recordingHint, true);
        else {
            const int side = p->mask == 1 ? 0 : 1;
            // The session registered homogeneous finite coefficients once.
            // Retain the checked public ABI for callers with arbitrary batches.
            auto& gpuSide = sideAt(p->engine, 0);
            if(c.hostInput)
                gpuSide.step(p->acoustic[side].data(),p->streamedInput.data(),p->streamedTarget.data(),
                    c.coeffs.data(),p->gradients[side].data(),nullptr);
            else
                gpuSide.stepResident(p->acoustic[side].data(), p->offsets.data(),
                    c.coeffs.data(), p->gradients[side].data(), &c.recordingHint);
            status = finishStepStatus(p->engine, p->gradients[side].data(),
                gpuSide.count(), nullptr, nullptr, nullptr);
        }
        if (status != PNAM_OK) return status;
        const auto acoustic = GpuStepTiming::Clock::now();
        if(p->deviceConditioner) {
            for(int side=0;side<2;++side){
                if(p->film && side!=1)continue;
                if(!(p->mask&(1u<<side)))continue;
                auto& group=p->groups[p->film?0:side];
                const size_t base=p->film?p->film->fullCount:p->hyper[side]->count;
                if(p->film){
                    std::fill(p->filmGradient.begin(),p->filmGradient.end(),0.f);
                    if(p->mask&2)std::copy(p->gradients[1].begin(),p->gradients[1].end(),p->filmGradient.begin());
                    if(p->mask&1)for(size_t k=0;k<p->film->liteIndex.size();++k)p->filmGradient[p->film->liteIndex[k]]+=p->gradients[0][k];
                }
                auto* device=p->conditionerEngine(side);
                int rc=device->packed?pnam_gpu_select_conditioner(device,side):PNAM_OK;if(rc!=PNAM_OK)return rc;
                rc=pnam_gpu_conditioner_backward(device,p->film?p->filmGradient.data():p->gradients[side].data(),
                     group.gradient.data(),group.gradient.data()+base);
                if(rc!=PNAM_OK)return rc;
            }
        } else if (p->film)
            p->film->backwardRow(p->groups[0].data(), p->filmRow,
                p->gradients[0].empty() ? nullptr : p->gradients[0].data(),
                p->gradients[1].empty() ? nullptr : p->gradients[1].data(), p->groups[0].gradient.data());
        else
            for (int side = 0; side < 2; ++side)
                if (p->hyper[side]) p->hyper[side]->backwardRow(p->groups[side].data(),
                   p->hyperRows[side], p->gradients[side].data(), p->groups[side].gradient.data());
        const auto backward = GpuStepTiming::Clock::now();
        for (size_t j = 0; j < p->rates.size(); ++j) p->rates[j] = p->baseRate[j] ? audioRate : hyperRate;
        // Same global clip and coupled Adam as Bolt. Unlike the standalone ABI,
        // keep a max-sized gradient scratch allocation for the session, so
        // differently shaped parameter tensors never cause heap churn.
        double norm = 0.;
        for (size_t j = 0; j < p->sizes.size(); ++j)
            norm += Mlp::CVec(p->gradPtrs[j], Eigen::Index(p->sizes[j])).cast<double>().squaredNorm();
        if (!std::isfinite(norm)) return PNAM_ERR_NONFINITE;
        const float factor = float((clip > 0. || p->clipZero) ? std::min(1.,clip/(std::sqrt(norm)+1e-6)) : 1.);
        const float bias2 = float(1.-std::pow(.999,double(step)));
        const double bias1 = 1.-std::pow(.9,double(step));
        if(p->deterministic || ((p->legacyClock || p->scalarArithmetic) && !p->deviceAdam)){
            const int rc=pnam_adam_grouped(p->params.data(),p->gradPtrs.data(),p->moments.data(),p->variances.data(),
                p->sizes.data(),p->rates.data(),p->sizes.size(),step,decay,clip,int(clip>0. || p->clipZero),int(p->wide),adamw,1);
            if(rc!=PNAM_OK)return rc;
        } else if(p->deviceAdam){
            const float base=float(*std::max_element(p->rates.begin(),p->rates.end()));
            size_t offset=0;
            for(size_t j=0;j<p->sizes.size();++j){
                std::copy_n(p->params[j],p->sizes[j],p->optimizerWeights.data()+offset);
                std::copy_n(p->gradPtrs[j],p->sizes[j],p->optimizerGradients.data()+offset);
                p->optimizerScales[j]=base>0.f?float(p->rates[j])/base:1.f;
                offset+=p->sizes[j];
            }
            if(p->asyncAdam && p->scheduled){
                int rc=pnam_gpu_adam_start_mode(p->engine,p->optimizerWeights.data(),p->optimizerGradients.data(),
                    p->optimizerScales.data(),step,base,factor,float(decay),adamw);
                if(rc!=PNAM_OK)return rc;
                p->adamPending=true;
            }else{
                int rc=pnam_gpu_adam_update_mode(p->engine,p->optimizerWeights.data(),p->optimizerGradients.data(),
                    p->optimizerScales.data(),step,base,factor,float(decay),adamw,p->optimizerWeights.data());
                if(rc!=PNAM_OK)return rc;
                offset=0;
                for(size_t j=0;j<p->sizes.size();++j){
                    std::copy_n(p->optimizerWeights.data()+offset,p->sizes[j],p->params[j]);offset+=p->sizes[j];
                }
            }
        } else for (size_t j = 0; j < p->sizes.size(); ++j) {
            const Eigen::Index n = Eigen::Index(p->sizes[j]);
            Mlp::Vec w(p->params[j],n), m(p->moments[j],n), v(p->variances[j],n);
            Mlp::Vec value(p->adamScratch.data(), n);
            value = Mlp::CVec(p->gradPtrs[j],n)*factor;
            if (adamw) w *= float(1.-p->rates[j]*decay);
            else if (decay != 0.) value += float(decay)*w;
            m = .9f*m + .1f*value;
            v = (.999f*v.array()+.001f*value.array().square()).matrix();
            w.array() -= float(p->rates[j]/bias1)*m.array()/((v.array()/bias2).sqrt()+1e-8f);
        }
        status = PNAM_OK;
        const auto done = GpuStepTiming::Clock::now();
        if (status == PNAM_OK) {
            p->times[0] += 1;
            p->times[1] += GpuStepTiming::ms(started, prepared);
            p->times[2] += GpuStepTiming::ms(prepared, conditioned);
            p->times[3] += GpuStepTiming::ms(conditioned, acoustic);
            p->times[4] += GpuStepTiming::ms(acoustic, backward);
            p->times[5] += GpuStepTiming::ms(backward, done);
        }
        return status;
    });
#else
    (void)p; (void)capture; (void)positions; (void)count; (void)step; (void)audioRate; (void)hyperRate; (void)decay; (void)clip; (void)adamw;
    return fail("native host parametric step unavailable");
#endif
}
// Bolt-style benchmark sampler and round: no Python calls or allocations
// between steps. Production training can still supply its exact scheduled
// windows through pnam_host_parametric_step.
PNAM_PUBLIC int pnam_host_parametric_sampled(PnamHostParametric* p,
        size_t firstStep, size_t captures, uint32_t windows, uint32_t stride,
        double seconds, double audioRate, double hyperRate, double decay,
        double clip, int adamw, size_t* completed) {
#if !defined(PNAM_CPUGRAD_NO_GPU) && !defined(PNAM_CPUGRAD_NO_GRAPH)
    return guard([&]() -> int {
        require(p && completed && firstStep && captures && captures <= p->captures.size() &&
                windows && stride && isFinite(seconds) && seconds >= 0. &&
                uint64_t(windows-1)*stride <= UINT32_MAX, "native sampled round arguments");
        *completed = 0;
        for (size_t c = 0; c < captures; ++c)
            require(p->captures[c].valid && uint64_t(windows-1)*stride <= p->captures[c].maxStart,
                    "native sampled capture invalid");
        const auto started = GpuStepTiming::Clock::now();
        do {
            for (auto& pos : p->sampledPositions) pos = (p->sampler() % windows)*stride;
            const size_t step = firstStep + *completed;
            const int rc = pnam_host_parametric_step(p, (step-1)%captures,
                p->sampledPositions.data(), p->sampledPositions.size(), step,
                audioRate, hyperRate, decay, clip, adamw);
            if (rc != PNAM_OK) return rc;
            ++*completed;
        } while (GpuStepTiming::ms(started, GpuStepTiming::Clock::now()) < seconds*1000.);
        return PNAM_OK;
    });
#else
    (void)p; (void)firstStep; (void)captures; (void)windows; (void)stride; (void)seconds;
    (void)audioRate; (void)hyperRate; (void)decay; (void)clip; (void)adamw; (void)completed;
    return fail("native host parametric step unavailable");
#endif
}
// Native-owned training storage shared as non-owning views by the app.
PNAM_PUBLIC float* pnam_training_storage_create(size_t count) {
    try {
        g_error.clear();
        require(count && count <= std::numeric_limits<size_t>::max()/sizeof(float),
                "invalid native training storage size");
        return new float[count]();
    } catch (const std::exception& ex) { g_error = ex.what(); return nullptr; }
}
PNAM_PUBLIC void pnam_training_storage_destroy(float* data) { delete[] data; }

// Execute a bounded portion of an exact host-supplied epoch schedule.
// The caller retains the canonical dataset shuffle / resume policy; no
// Python dispatch, conditioner or optimizer calls occur between batches.
PNAM_PUBLIC int pnam_host_parametric_run_schedule(PnamHostParametric* p,
        const size_t* captures, const uint32_t* positions, const double* rates,
        size_t batches, size_t firstStep, double seconds, double decay,
        double clip, int adamw, size_t* completed, size_t* skipped) {
#if !defined(PNAM_CPUGRAD_NO_GPU) && !defined(PNAM_CPUGRAD_NO_GRAPH)
    return guard([&]() -> int {
        require(p && captures && positions && rates && batches && firstStep &&
                completed && skipped && isFinite(seconds) && seconds >= 0.,
                "native scheduled batch arguments");
        *completed = 0; *skipped = 0;
        const size_t batch = size_t(p->batch);
        const auto started = GpuStepTiming::Clock::now();
        p->scheduled=true;
        struct EndSchedule { PnamHostParametric* p; ~EndSchedule(){p->scheduled=false;} } end{p};

        std::future<PnamHostParametric::Prepared> next;
        const auto prefetch=[&](size_t i,int slot) {
            return std::async(std::launch::async,[&,i,slot]{return p->prepare(captures[i],positions+i*batch,slot);});
        };
        if(p->hostPrefetch)next=prefetch(0,0);
        do {
            const size_t i = *completed;
            PnamHostParametric::Prepared current;
            if(next.valid()){
                current=next.get();
                if(!current.x.empty()){
                    p->streamedInput.swap(current.x);p->streamedTarget.swap(current.y);
                    p->prepared=true;
                    for(auto* e:current.uploaded)pnam_gpu_select_prefetch(e,0,current.slot);
                }
                if(i+1<batches)next=prefetch(i+1,int((i+1)%2));
            }
            const size_t step = firstStep + i - *skipped;
            const size_t rateIndex=p->legacyClock?i-*skipped:i;
            const int rc = pnam_host_parametric_step(p, captures[i],
                positions + i*batch, scheduled_count(positions+i*batch,batch), step, rates[2*rateIndex], rates[2*rateIndex+1],
                decay, clip, adamw);

            p->prepared=false;
            p->releasePrepared(current);
            if (rc == PNAM_ERR_NONFINITE && !p->strictFinite) ++*skipped;
            else if (rc != PNAM_OK) {
                if(next.valid()){auto unused=next.get();p->releasePrepared(unused);}
                p->finishAdam();return rc;
            }
            ++*completed;
        } while (*completed < batches &&
                 GpuStepTiming::ms(started, GpuStepTiming::Clock::now()) < seconds*1000.);
        if(next.valid()){auto unused=next.get();p->releasePrepared(unused);}
        p->finishAdam();
        return PNAM_OK;
    });
#else
    (void)p; (void)captures; (void)positions; (void)rates; (void)batches;
    (void)firstStep; (void)seconds; (void)decay; (void)clip; (void)adamw;
    (void)completed; (void)skipped;
    return fail("native host parametric step unavailable");
#endif
}


struct PnamHostCpu {
    bool legacyClock=false,strictFinite=false;
#ifndef PNAM_CPUGRAD_NO_GRAPH
    int frames=0,batch=0,workers=0,activation=0,mode=0,irTail=0;
    bool fftIr=false, deterministic=false;
    bool profiling=false;unsigned mask=3;
    std::array<double,6> times{};
    std::vector<std::unique_ptr<PnamFirFft>> fir[2];
    int channels[2]{};
    float scales[2]{};
    bool reuse=false,fast=false,residual=false,convergence=true,check=false,wide=false;
    float floor=-300.f;
    std::unique_ptr<PnamCpuPool,decltype(&pnam_cpu_pool_destroy)> pool{nullptr,pnam_cpu_pool_destroy};
    using Kernel=std::unique_ptr<PnamA2Kernel,decltype(&a2_destroy)>;
    std::vector<Kernel> kernels[2][2];
    std::unique_ptr<PnamSpectralCache,decltype(&mrstft_cache_destroy)> cache{nullptr,mrstft_cache_destroy};
    std::vector<std::unique_ptr<PnamSpectral,decltype(&mrstft_destroy)>> spectral;
    std::vector<PnamSpectral*> spectralPtrs;
    std::unique_ptr<PnamHyper> hyper[2];
    std::unique_ptr<PnamFilm> film;
    PnamHyper::Row hyperRows[2];
    PnamFilm::Row filmRow;
    PnamTrainingGroup groups[2];
    std::vector<float> weights[2], gradients[2], predictions[2], errors[2], targets;
    std::vector<float*> params,moments,variances;
    std::vector<const float*> gradPtrs;
    std::vector<size_t> sizes;
    std::vector<double> rates;
    std::vector<uint8_t> baseRate;
    struct Capture {
        const float* input=nullptr;
        const float* target=nullptr;
        size_t maxStart=0;
        std::vector<float> controls, coeffs;
        std::array<float,PNAM_COEFFS> baseCoeffs{};
        int dynamicLoss=0;
        double floorDbfs=0., levelWeight=0.;
        bool valid=false;
    };
    std::vector<Capture> captures;
    size_t acousticBase(int side) const { return size_t(179*channels[side]*channels[side]+86*channels[side]+1); }
    size_t acousticCount(int side) const { return acousticBase(side)+size_t(irTail); }
    size_t groupCount(int side) const {
        return mode==2 ? (side==0 ? film->paramCount():0) :
            mode==1 ? hyper[side]->paramCount():acousticCount(side);
    }
    void bindOptimizer() {
        params.clear(); moments.clear(); variances.clear(); gradPtrs.clear();
        sizes.clear(); rates.clear(); baseRate.clear();
        for (auto& g : groups) if (g.bound)
            for(size_t j=0;j<g.sizes.size();++j) {
                params.push_back(g.params[j]); moments.push_back(g.moments[j]);
                variances.push_back(g.variances[j]); gradPtrs.push_back(g.gradPtrs[j]);
                sizes.push_back(g.sizes[j]); rates.push_back(0.); baseRate.push_back(j==0);
            }
    }
    PnamA2Kernel* kernel(int side,int length,size_t index) {
        auto& v=kernels[side][length-1];
        while(v.size()<=index) {
            Kernel k(pnam_a2_create_ex(channels[side],frames*length+(fftIr?irTail:0),scales[side],activation,
                !fftIr&&irTail?irTail+1:0,int(deterministic)),a2_destroy);
            require(bool(k),"native CPU graph allocation failed");
            v.push_back(std::move(k));
        }
        return v[index].get();
    }
    void ensureSpectral(size_t count) {
        while(spectral.size()<count) {
            std::unique_ptr<PnamSpectral,decltype(&mrstft_destroy)> state(
                mrstft_create_floor(frames,int(fast),floor),mrstft_destroy);
            require(bool(state),"native CPU MRSTFT state allocation failed");
            if(residual) require(mrstft_enable_residual(state.get())==PNAM_OK,"native CPU residual MRSTFT unavailable");
            if(cache) mrstft_set_cache(state.get(),cache.get());
            spectralPtrs.push_back(state.get()); spectral.push_back(std::move(state));
        }
    }
#endif
};
PNAM_PUBLIC PnamHostCpu* pnam_host_cpu_create(int frames,int batch,int workers,
        const int* channels,const float* scales,int activation,int mode,
        const PnamHyper* lite,const PnamHyper* full,const PnamFilm* film,
        int reuse,int fast_fft,float floor_dbfs,int residual,int convergence,
        size_t spectral_cache_budget,int check_nonfinite,int wide_when_clipped) {
#ifndef PNAM_CPUGRAD_NO_GRAPH
    try {
        g_error.clear();
        require(frames>0 && batch>0 && workers>0 && channels && scales &&
                mode>=0 && mode<=2, "invalid native CPU training geometry");
        require(mode==2 ? bool(film) : mode==1 ? bool(lite)&&bool(full) : true,
                "invalid native CPU conditioner");
        auto p=std::make_unique<PnamHostCpu>();
        p->frames=frames;p->batch=batch;p->workers=workers;p->activation=activation;p->mode=mode;
        p->reuse=reuse;p->fast=fast_fft;p->floor=floor_dbfs;p->residual=residual;
        p->convergence=convergence;p->check=check_nonfinite;p->wide=wide_when_clipped;
        p->pool.reset(pnam_cpu_pool_create(size_t(workers)));
        require(bool(p->pool),"native CPU training worker pool unavailable");
        if(spectral_cache_budget) p->cache.reset(mrstft_cache_create(spectral_cache_budget));
        if(mode==2) {
            p->film=std::make_unique<PnamFilm>(*film);p->film->mlp.eigen=true;
        } else if(mode==1) {
            p->hyper[0]=std::make_unique<PnamHyper>(*lite);p->hyper[1]=std::make_unique<PnamHyper>(*full);
            for(auto& branch:p->hyper) branch->mlp.eigen=true;
        }
        for(int side=0;side<2;++side) {
            require((channels[side]==3 || channels[side]==8 || channels[side]==16) && isFinite(scales[side]),
                    "invalid native CPU acoustic shape");
            p->channels[side]=channels[side];p->scales[side]=scales[side];
            const size_t n=p->acousticCount(side);
            require(mode==2 ? n==size_t(side?film->fullCount:film->liteCount):
                    mode==1 ? n==size_t(p->hyper[side]->count):true,"native CPU conditioner dimensions");
            p->weights[side].resize(n);p->gradients[side].resize(n);
            p->predictions[side].resize(size_t(frames)*batch);p->errors[side].resize(size_t(frames)*batch);
        }
        p->targets.resize(size_t(frames)*batch);
        return p.release();
    } catch(const std::exception& e){g_error=e.what();return nullptr;}
#else
    (void)frames;(void)batch;(void)workers;(void)channels;(void)scales;(void)activation;(void)mode;
    (void)lite;(void)full;(void)film;(void)reuse;(void)fast_fft;(void)floor_dbfs;(void)residual;
    (void)convergence;(void)spectral_cache_budget;(void)check_nonfinite;(void)wide_when_clipped;
    fail("native CPU training graph unavailable");return nullptr;
#endif
}
PNAM_PUBLIC int pnam_host_cpu_options(PnamHostCpu* p,int deterministic,int irTaps,int fftIr){
#ifndef PNAM_CPUGRAD_NO_GRAPH
    return guard([&]{
        require(p && !p->groups[0].bound && !p->groups[1].bound &&
            (irTaps==0 || (p->mode==0 && irTaps>=2 && irTaps<=8192)),"invalid native CPU training options");
        p->deterministic=deterministic!=0;p->irTail=irTaps?irTaps-1:0;p->fftIr=p->irTail && fftIr;
        if(p->deterministic){
            p->reuse=false;
            if(p->film)p->film->mlp.eigen=false;
            for(auto& branch:p->hyper)if(branch)branch->mlp.eigen=false;
        }
        if(p->irTail)p->reuse=false;
        for(int side=0;side<2;++side){
            p->weights[side].resize(p->acousticCount(side));p->gradients[side].resize(p->acousticCount(side));
            if(p->fftIr)for(int w=0;w<p->batch;++w)p->fir[side].emplace_back(
                std::make_unique<PnamFirFft>(size_t(p->frames),size_t(p->irTail)));
        }
        return PNAM_OK;
    });
#else
    (void)p;(void)deterministic;(void)irTaps;(void)fftIr;return fail("native CPU training options unavailable");
#endif
}
PNAM_PUBLIC void pnam_host_cpu_destroy(PnamHostCpu* p){delete p;}
PNAM_PUBLIC int pnam_host_cpu_bind(PnamHostCpu* p,int group,float* const* params,float* const* moments,
        float* const* variances,const size_t* sizes,size_t count,const float* contiguous) {
#ifndef PNAM_CPUGRAD_NO_GRAPH
    return guard([&]{
        require(p && group>=0 && group<2 && p->groupCount(group),"invalid native CPU group");
        auto& g=p->groups[group];
        g.bind(params,moments,variances,sizes,count,p->groupCount(group));
        if(contiguous) g.useContiguous(contiguous,g.gradient.size());
        p->bindOptimizer();return PNAM_OK;
    });
#else
    (void)p;(void)group;(void)params;(void)moments;(void)variances;(void)sizes;(void)count;(void)contiguous;
    return fail("native CPU training graph unavailable");
#endif
}
PNAM_PUBLIC int pnam_host_cpu_capture_ex(PnamHostCpu* p,size_t index,const float* input,const float* target,
        size_t maxStart,const float* controls,size_t controlCount,const float* coeff,
        int dynamicLoss,double floorDbfs,double levelWeight) {
#ifndef PNAM_CPUGRAD_NO_GRAPH
    return guard([&]{
        require((dynamicLoss==0 || dynamicLoss==PNAM_LOSS_SEGMENT_ESR || dynamicLoss==PNAM_LOSS_DUAL_FILE_ESR_LEVEL)
                && isFinite(floorDbfs) && isFinite(levelWeight),"invalid dynamic CPU loss");
        require(p && input && target && coeff && index<(1u<<20) && coeffs_valid(coeff,1) && coeff[4]==0.f,
                "invalid native CPU capture");
        const size_t n=p->mode==2?p->film->mlp.inputCount():p->mode==1?p->hyper[0]->mlp.inputCount():0;
        require(controlCount==n && (!n || controls),"native CPU control dimensions");
        require(coeff[3]==0.f || p->frames>1024,"MRSTFT requires frames > 1024");
        // Preflight library/FFT support at registration, before any update.
        if(coeff[3]!=0.f)p->ensureSpectral(size_t(p->batch));
        if(p->captures.size()<=index)p->captures.resize(index+1);
        auto& c=p->captures[index];c.input=input;c.target=target;c.maxStart=maxStart;
        c.dynamicLoss=dynamicLoss;c.floorDbfs=floorDbfs;c.levelWeight=levelWeight;
        std::copy_n(coeff,PNAM_COEFFS,c.baseCoeffs.data());
        if(n)c.controls.assign(controls,controls+n);
        c.coeffs.resize(size_t(p->batch)*PNAM_COEFFS);
        for(int i=0;i<p->batch;++i)std::copy_n(coeff,PNAM_COEFFS,c.coeffs.data()+i*PNAM_COEFFS);
        c.valid=true;return PNAM_OK;
    });
#else
    (void)p;(void)index;(void)input;(void)target;(void)maxStart;(void)controls;(void)controlCount;(void)coeff;
    (void)dynamicLoss;(void)floorDbfs;(void)levelWeight;
    return fail("native CPU training graph unavailable");
#endif
}
PNAM_PUBLIC int pnam_host_cpu_capture(PnamHostCpu* p,size_t index,const float* input,const float* target,
        size_t maxStart,const float* controls,size_t controlCount,const float* coeff) {
    return pnam_host_cpu_capture_ex(p,index,input,target,maxStart,controls,controlCount,coeff,0,0.,0.);
}
PNAM_PUBLIC int pnam_host_cpu_step(PnamHostCpu* p,size_t capture,const uint32_t* positions,
        size_t count,size_t step,double audioRate,double hyperRate,double decay,double clip,int use_clip,int adamw) {
#ifndef PNAM_CPUGRAD_NO_GRAPH
    return guard([&]()->int{
        require(p && positions && step && count && count<=size_t(p->batch) && capture<p->captures.size() &&
                p->captures[capture].valid,"invalid native CPU batch");
        using Clock=std::chrono::steady_clock;
        const auto now=[&]{return p->profiling?Clock::now():Clock::time_point{};};
        const auto started=now();
        auto& c=p->captures[capture];const size_t frames=size_t(p->frames);
        std::vector<int> sides;if(p->mask&2)sides.push_back(1);if(p->mask&1)sides.push_back(0);
        for(size_t i=0;i<count;++i)require(positions[i]<=c.maxStart,"native CPU window outside capture");
        for(int side=0;side<(p->mode==2?1:2);++side){
            require(p->groups[side].bound,"native CPU parameter group unbound");p->groups[side].gather();
        }
        const auto prepared=now();
        if(p->mode==2) p->film->forwardRow(p->groups[0].data(),c.controls.data(),p->filmRow,
                                           p->weights[0].data(),p->weights[1].data());
        else for(int side=0;side<2;++side)
            if(p->mode==1)p->hyper[side]->forwardRow(p->groups[side].data(),c.controls.data(),
                         p->hyperRows[side],p->weights[side].data());
            else std::copy_n(p->groups[side].data(),p->acousticCount(side),p->weights[side].data());
        const auto conditioned=now();
        native_batch_coefficients(c.baseCoeffs.data(),c.coeffs.data(),count,size_t(p->batch),frames,
            c.dynamicLoss,c.floorDbfs,c.levelWeight,c.target,positions);
        const bool mse=!p->irTail && !p->deterministic && !c.dynamicLoss && c.coeffs[1]==0.f && c.coeffs[3]==0.f && c.coeffs[4]==0.f;
        struct Windows{size_t first,second,n;};
        std::vector<Windows> windows;
        std::vector<uint8_t> used(count,0);
        size_t pairs=0;
        for(size_t i=0;i<count;++i){
            if(used[i])continue;
            size_t j=count;
            if(p->reuse && frames<=8192 && (mse || pairs<2))
                for(size_t k=0;k<count;++k)
                    if(!used[k] && k!=i && uint64_t(positions[k])==uint64_t(positions[i])+frames){j=k;break;}
            used[i]=1;
            if(j<count){used[j]=1;++pairs;windows.push_back({i,j,2});}
            else windows.push_back({i,i,1});
        }
        if(windows.size()*2<std::min(count*2,size_t(p->workers))){
            windows.clear();for(size_t i=0;i<count;++i)windows.push_back({i,i,1});
        }
        const size_t tasks=windows.size()*sides.size();
        std::vector<int> channels, lengths;std::vector<float> scales;
        std::vector<const float*> weights,inputs,targets;
        std::vector<PnamA2Kernel*> kernels;
        std::vector<std::vector<float>> outputs(tasks),backwards(tasks);
        std::vector<float*> outPtrs,gradPtrs;
        for(int side:sides){
            size_t kernelIndex[2]{};
            for(const auto& g:windows){
                const size_t i=weights.size();const size_t n=g.n*frames;
                channels.push_back(p->channels[side]);lengths.push_back(int(n));scales.push_back(p->scales[side]);
                weights.push_back(p->weights[side].data());
                inputs.push_back(c.input+positions[g.first]);targets.push_back(c.target+positions[g.first]);
                backwards[i].resize(p->acousticCount(side));gradPtrs.push_back(backwards[i].data());
                if(!mse){
                    kernels.push_back(p->kernel(side,int(g.n),kernelIndex[g.n-1]++));
                    outputs[i].resize(n+(p->fftIr?p->irTail:0));outPtrs.push_back(outputs[i].data());
                }
            }
        }
        int rc;
        if(mse){
            const double multiplier=double(c.coeffs[0])*c.coeffs[6]*count*frames*.5;
            rc=pnam_cpu_pool_mse(p->pool.get(),channels.data(),lengths.data(),scales.data(),p->activation,
                weights.data(),inputs.data(),targets.data(),gradPtrs.data(),tasks,multiplier);
            if(rc!=PNAM_OK)return rc;
        } else {
            rc=pnam_cpu_pool_run(p->pool.get(),kernels.data(),weights.data(),inputs.data(),outPtrs.data(),tasks,0);
            if(rc!=PNAM_OK)return rc;
            for(size_t i=0;i<count;++i)std::copy_n(c.target+positions[i],frames,p->targets.data()+i*frames);
            if(c.coeffs[3]!=0.f)p->ensureSpectral(count);
            for(int side:sides){
                const size_t offset=side==1 || !(p->mask&2)?0:windows.size();
                for(size_t i=0;i<windows.size();++i){
                    const auto& g=windows[i];const auto& y=outputs[offset+i];

                    if(p->fftIr)
                        p->fir[side][g.first]->forward(y.data(),p->weights[side].data()+p->acousticBase(side),
                            p->predictions[side].data()+g.first*frames);
                    else {
                        std::copy_n(y.data(),frames,p->predictions[side].data()+g.first*frames);
                        if(g.n==2)std::copy_n(y.data()+frames,frames,p->predictions[side].data()+g.second*frames);
                    }
                }
                rc=pnam_cpu_pool_loss(p->pool.get(),p->predictions[side].data(),p->targets.data(),c.coeffs.data(),
                    count,frames,c.coeffs[3]!=0.f?p->spectralPtrs.data():nullptr,p->convergence,p->errors[side].data());
                if(rc!=PNAM_OK)return rc;
                for(size_t i=0;i<windows.size();++i){
                    const auto& g=windows[i];auto& row=outputs[offset+i];

                    if(p->fftIr)
                        p->fir[side][g.first]->backward(p->errors[side].data()+g.first*frames,row.data(),
                            backwards[offset+i].data()+p->acousticBase(side));
                    else {
                        std::copy_n(p->errors[side].data()+g.first*frames,frames,row.data());
                        if(g.n==2)std::copy_n(p->errors[side].data()+g.second*frames,frames,row.data()+frames);
                    }
                }
            }
            std::vector<const float*> errors;
            for(const auto& row:outputs)errors.push_back(row.data());
            rc=pnam_cpu_pool_run(p->pool.get(),kernels.data(),nullptr,errors.data(),gradPtrs.data(),tasks,1);
            if(rc!=PNAM_OK)return rc;
        }
        for(int side:sides){
            auto& g=p->gradients[side];std::fill(g.begin(),g.end(),0.f);
            const size_t offset=side==1 || !(p->mask&2)?0:windows.size();
            for(size_t i=0;i<windows.size();++i){
                const float factor=mse?float(windows[i].n):1.f;
                const auto& row=backwards[offset+i];
                for(size_t j=0;j<g.size();++j)g[j]+=factor*row[j];
            }
            if(mse)for(auto& v:g)v/=float(count);
        }
        const auto acoustic=now();
        for(int side=0;side<2;++side)if(!(p->mask&(1u<<side)))std::fill(p->gradients[side].begin(),p->gradients[side].end(),0.f);
        if(p->mode==2)p->film->backwardRow(p->groups[0].data(),p->filmRow,
            p->mask&1?p->gradients[0].data():nullptr,p->mask&2?p->gradients[1].data():nullptr,p->groups[0].gradient.data());
        else for(int side=0;side<2;++side)
            if(p->mode==1)p->hyper[side]->backwardRow(p->groups[side].data(),p->hyperRows[side],
                p->gradients[side].data(),p->groups[side].gradient.data());
            else std::copy(p->gradients[side].begin(),p->gradients[side].end(),p->groups[side].gradient.begin());
        const auto backward=now();
        for(size_t i=0;i<p->rates.size();++i)p->rates[i]=p->baseRate[i]?audioRate:hyperRate;
        rc=pnam_adam_grouped(p->params.data(),p->gradPtrs.data(),p->moments.data(),p->variances.data(),
            p->sizes.data(),p->rates.data(),p->sizes.size(),step,decay,clip,use_clip,p->wide,adamw,p->check);
        if(p->profiling){
            const auto done=now();const auto ms=[](auto a,auto b){return std::chrono::duration<double,std::milli>(b-a).count();};
            ++p->times[0];p->times[1]+=ms(started,prepared);p->times[2]+=ms(prepared,conditioned);
            p->times[3]+=ms(conditioned,acoustic);p->times[4]+=ms(acoustic,backward);p->times[5]+=ms(backward,done);
        }
        return rc;
    });
#else
    (void)p;(void)capture;(void)positions;(void)count;(void)step;(void)audioRate;(void)hyperRate;
    (void)decay;(void)clip;(void)use_clip;(void)adamw;
    return fail("native CPU training graph unavailable");
#endif
}

} // extern C
// The caller binds whole groups for the conditioner, then restricts Adam
// to sorted ranges of the already-bound parameter tensors.
template<class Session> static void restrictOptimizer(Session* p,const size_t* indices,
        const size_t* offsets,const size_t* lengths,size_t count){
    require(p && indices && offsets && lengths && count,"invalid optimizer view arguments");
    auto params=p->params, moments=p->moments, variances=p->variances;
    auto gradients=p->gradPtrs;auto sizes=p->sizes;auto base=p->baseRate;
    p->params.clear();p->moments.clear();p->variances.clear();p->gradPtrs.clear();
    p->sizes.clear();p->rates.clear();p->baseRate.clear();
    size_t previous=0,end=0;
    for(size_t k=0;k<count;++k){
        const size_t i=indices[k],offset=offsets[k],len=lengths[k];
        require(i<sizes.size() && len && offset<=sizes[i] && len<=sizes[i]-offset &&
            (!k || i>previous || (i==previous && offset>=end)),"invalid optimizer view range");
        p->params.push_back(params[i]+offset);p->moments.push_back(moments[i]+offset);
        p->variances.push_back(variances[i]+offset);p->gradPtrs.push_back(gradients[i]+offset);
        p->sizes.push_back(len);p->rates.push_back(0.);p->baseRate.push_back(base[i]);
        previous=i;end=offset+len;
    }
}
extern "C" {
PNAM_PUBLIC int pnam_host_training_views(PnamHostParametric* gpu,PnamHostCpu* cpu,const size_t* indices,
        const size_t* offsets,const size_t* lengths,size_t count){
    return guard([&]{
        require(bool(gpu)!=bool(cpu),"native optimizer view session");
#ifndef PNAM_CPUGRAD_NO_GPU
        if(gpu){require(!gpu->residentOptimizer && !gpu->deviceAdam,"GPU optimizer cannot mask parameters");
            restrictOptimizer(gpu,indices,offsets,lengths,count);return PNAM_OK;}
#endif
#ifndef PNAM_CPUGRAD_NO_GRAPH
        if(cpu){restrictOptimizer(cpu,indices,offsets,lengths,count);return PNAM_OK;}
#endif
        return fail("native optimizer views unavailable");
    });
}
PNAM_PUBLIC int pnam_host_training_options(PnamHostParametric* gpu,PnamHostCpu* cpu,
        int legacy_clock,int strict_finite,int profiling,unsigned mask,int clip_zero,int scalar_arithmetic){
    return guard([&]{
        require(bool(gpu)!=bool(cpu) && mask && mask<=3,"native training options");
#ifndef PNAM_CPUGRAD_NO_GPU
        if(gpu){gpu->legacyClock=legacy_clock;gpu->strictFinite=strict_finite;gpu->clipZero=clip_zero;
            gpu->profiling=profiling;gpu->scalarArithmetic=scalar_arithmetic;gpu->profileTotals.clear();
            if(scalar_arithmetic){if(gpu->film)gpu->film->mlp.eigen=false;
                for(auto& branch:gpu->hyper)if(branch)branch->mlp.eigen=false;}
            if(profiling)gpu->visitProfileGraphs([](auto& graph,const auto&){graph.profile(true);});
            return PNAM_OK;}
#endif
#ifndef PNAM_CPUGRAD_NO_GRAPH
        if(cpu){cpu->legacyClock=legacy_clock;cpu->strictFinite=strict_finite;cpu->profiling=profiling;
            cpu->mask=mask;cpu->times.fill(0.);
            if(scalar_arithmetic){if(cpu->film)cpu->film->mlp.eigen=false;
                for(auto& branch:cpu->hyper)if(branch)branch->mlp.eigen=false;}
            return PNAM_OK;}
#endif
        return fail("native training options unavailable");
    });
}
PNAM_PUBLIC int pnam_host_cpu_times(PnamHostCpu* p,double* totals,int reset){
#ifndef PNAM_CPUGRAD_NO_GRAPH
    return guard([&]{require(p && totals,"native CPU timing output");std::copy(p->times.begin(),p->times.end(),totals);
        if(reset)p->times.fill(0.);return PNAM_OK;});
#else
    (void)p;(void)totals;(void)reset;return fail("native CPU timing unavailable");
#endif
}
PNAM_PUBLIC const char* pnam_host_gpu_profile_at(PnamHostParametric* p,size_t index,double* total_ms,size_t* batches){
#ifndef PNAM_CPUGRAD_NO_GPU
    if(!p || !total_ms || !batches || index>=p->profileTotals.size())return nullptr;
    auto it=p->profileTotals.begin();std::advance(it,index);
    *total_ms=it->second.first;*batches=it->second.second;return it->first.c_str();
#else
    (void)p;(void)index;(void)total_ms;(void)batches;return nullptr;
#endif
}
PNAM_PUBLIC void pnam_host_gpu_profile_reset(PnamHostParametric* p){
#ifndef PNAM_CPUGRAD_NO_GPU
    if(p)p->profileTotals.clear();
#else
    (void)p;
#endif
}
PNAM_PUBLIC int pnam_training_batch_plan(const size_t* lengths, size_t captures,
        size_t batch, int drop_last, PnamTrainingShuffle shuffle, void* context,
        size_t* permutation, size_t* starts, size_t* counts, size_t* total) {
    return guard([&]() -> int {
        require(lengths && batch && shuffle && permutation && starts && counts && total,
                "invalid training batch plan arguments");
        *total = 0;
        size_t offset = 0;
        std::vector<std::pair<size_t,size_t>> batches;
        for (size_t capture = 0; capture < captures; ++capture) {
            const size_t n = lengths[capture];
            require(n <= std::numeric_limits<size_t>::max() - offset, "training plan overflow");
            std::iota(permutation + offset, permutation + offset + n, offset);
            if (shuffle(permutation + offset, n, context) < 0)
                return fail("host window shuffle failed");
            const size_t end = drop_last ? n / batch * batch : n;
            for (size_t j = 0; j < end;) {
                const size_t count = std::min(batch, end-j);
                batches.emplace_back(offset+j, count);
                j += count;
            }
            offset += n;
        }
        std::vector<size_t> order(batches.size());
        std::iota(order.begin(), order.end(), size_t(0));
        if (shuffle(order.data(), order.size(), context) < 0)
            return fail("host batch shuffle failed");
        for (size_t i = 0; i < order.size(); ++i) {
            require(order[i] < batches.size(), "invalid shuffled batch index");
            starts[i] = batches[order[i]].first;
            counts[i] = batches[order[i]].second;
        }
        *total = order.size();
        return PNAM_OK;
    });
}

PNAM_PUBLIC int pnam_training_epoch_loop(size_t start, PnamTrainingEpochCallback should_run,
        PnamTrainingEpochCallback execute, void* context) {
    return guard([&]() -> int {
        require(should_run && execute, "invalid training epoch callbacks");
        for (size_t epoch = start;; ++epoch) {
            const int proceed = should_run(epoch, context);
            if (proceed < 0) return fail("host epoch limit failed");
            if (!proceed) return PNAM_OK;
            const int result = execute(epoch, context);
            if (result < 0) return fail("host epoch execution failed");
            if (!result) return 1;
            require(epoch < std::numeric_limits<size_t>::max(), "training epoch overflow");
        }
    });
}

PNAM_PUBLIC int pnam_training_batch_loop(PnamHostParametric* session, PnamHostCpu* cpu,
        const size_t* captures, const uint32_t* positions, const double* rates,
        size_t total, size_t batch, size_t first_step, double decay, double clip, int use_clip, int adamw,
        PnamTrainingPoll poll, PnamTrainingFallback fallback, PnamTrainingNativeProgress progress,
        void* context) {
    return guard([&]() -> int {
        require(poll && fallback && progress && first_step && batch &&
                (!(session || cpu) || (captures && positions && rates)) && !(session && cpu), "invalid training batch callbacks");
        require(total <= std::numeric_limits<size_t>::max() - first_step, "training step overflow");
        using Clock = std::chrono::steady_clock;
        auto lastPoll = Clock::now();
        size_t done = 0, step = first_step;
        const bool legacy=session?session->legacyClock:cpu?cpu->legacyClock:false;
        while (done < total) {
            const auto now = Clock::now();
            if (!done || now-lastPoll >= std::chrono::milliseconds(250)) {
                lastPoll = now;
                const int proceed = poll(done, context);
                if (proceed < 0) return fail("host training poll failed");
                if (!proceed) return 1;
            }
            if ((session || cpu) && captures[done] != std::numeric_limits<size_t>::max()) {
                size_t block = 1;
                while (block < 16 && block < total-done &&
                       captures[done+block] != std::numeric_limits<size_t>::max()) ++block;
                size_t completed=0, skipped=0;
                const auto started = Clock::now();
                if (cpu) {
                    do {
                        const size_t i=done+completed;
                        const size_t rateIndex=legacy?step-first_step+completed-skipped:i;
                        const int rc=pnam_host_cpu_step(cpu,captures[i],positions+i*batch,scheduled_count(positions+i*batch,batch),
                            step+completed-skipped,rates[2*rateIndex],rates[2*rateIndex+1],decay,clip,use_clip,adamw);
                        if(rc==PNAM_ERR_NONFINITE && !cpu->strictFinite)++skipped;
                        else if(rc!=PNAM_OK)return rc;
                        ++completed;
                    } while(completed<block && Clock::now()-started<std::chrono::milliseconds(100));
                } else {
                    const int rc = pnam_host_parametric_run_schedule(session, captures+done,
                        positions+done*batch, rates+2*(legacy?step-first_step:done), block, step, .10, decay, clip,
                        adamw, &completed, &skipped);
                    if (rc != PNAM_OK) return rc;
                }
                require(completed && completed <= block && skipped <= completed,
                        "invalid native training block result");
                done += completed;
                step += completed-skipped;
                const double elapsed = std::chrono::duration<double>(Clock::now()-started).count();
                const int proceed = progress(done, completed, skipped, elapsed, context);
                if (proceed < 0) return fail("host training progress failed");
                if (!proceed) return 1;
            } else {
                size_t accepted = 0;
                const int proceed = fallback(done, &accepted, context);
                if (proceed < 0) return fail("host training fallback failed");
                if (!proceed) return 1;
                require(accepted <= 1, "invalid fallback update count");
                step += accepted;
                ++done;
            }
        }
        return PNAM_OK;
    });
}

PNAM_PUBLIC int pnam_host_parametric_times(PnamHostParametric* p, double* totals, int reset) {
#ifndef PNAM_CPUGRAD_NO_GPU
    return guard([&] { require(p && totals, "native parametric timing output missing");
        std::copy(p->times.begin(), p->times.end(), totals);
        if (reset) p->times.fill(0.);
        return PNAM_OK;
    });
#else
    (void)p; (void)totals; (void)reset; return fail("native host parametric step unavailable");
#endif
}
} // extern "C"

