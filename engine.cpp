// SPDX-License-Identifier: GPL-3.0-only
// ParaNAM cpugrad/gpugrad backend. See engine.h for the ABI contract.
//
// Attribution: the A2 graph now comes from the MIT cpugrad PNAM model.
// GPU shared-weight layout / split MR-STFT step adapted from Bolt's
// core/gpu_a2.h (GPL-3.0, by the Bolt authors). The native trainer also
// follows the nam-cpu-trainer paths (GPL-3.0, Mike Oliphant).
// The CPU conditioner MLP follows Bolt's
// core/hypernet.h and ParaNAM's fast_cpu_model.py and remains GPL.
// Standalone hidden activation math is imported from the MIT compute backend.
// Standalone ParaNAM MR-STFT, waveform coefficients, fixed-order Adam, FIR,
// parameter packing and GPU Adam session are provided by the MIT compute backend.
// The GPL-derived Eigen Adam and trainer orchestration remain here.
//
// Build flavours (CMake defines):
//   PNAM_CPUGRAD_NO_GPU    no Vulkan SDK: GPU entry points report that
//                          clearly instead of pretending to run.
//   PNAM_CPUGRAD_NO_GRAPH  no cpugrad graph: only the host-side pieces
//                          (conditioners, losses, MR-STFT, Adam) build.
//                          Used for syntax/host testing; never shipped.
#include "engine.h"
#include "metadata_metrics.h"
#include "export_finalization.h"
#include "export_weight_compaction.h"
#include "training_dataset.h"
#include "training_validation.h"
#include "training_audio.h"
#include "static_initialization.h"
#include "hyper_initialization.h"
#include "training_state.h"
#include "training_buffers.h"
#include "training_batch_plan.h"
#include "training_model_layout.h"
#include "training_session.h"
#include "training_telemetry.h"
#include "training_files.h"
#include "training_control.h"
#include "training_progress.h"
#include "checkpoint_npz.h"
#include "training_checkpoint.h"
#include "ConditionerActivation.h"
#include "DirectTrainableFir.h"
#include "PnamWaveformLoss.h"
#include "PnamGradientAccumulator.h"
#include "PnamTrainingPolicy.h"
#include "PnamAdam.h"
#include "PnamBatchMrStft.h"
#include "FftTrainableFir.h"
#include "TrainingParameterGroup.h"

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

static_assert(PNAM_COEFFS == cpugrad::pnam::kLossCoefficientCount);
static_assert(int(PNAM_LOSS_MSE) == int(cpugrad::pnam::Loss_MSE));
static_assert(int(PNAM_LOSS_SEGMENT_ESR) == int(cpugrad::pnam::Loss_SEGMENT_ESR));
static_assert(int(PNAM_LOSS_DUAL_FILE_ESR) == int(cpugrad::pnam::Loss_DUAL_FILE_ESR));
static_assert(int(PNAM_LOSS_DUAL_FILE_ESR_LEVEL) == int(cpugrad::pnam::Loss_DUAL_FILE_ESR_LEVEL));

namespace {

thread_local std::string g_error;
// Internal TLS, not function-local under dllexport (clang-cl rejects that).
thread_local std::string g_finalized_export;
thread_local std::string g_compacted_export;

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

using cpugrad::pnam::waveform_gradient;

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

using cpugrad::pnam::scheduled_count;
using cpugrad::pnam::native_batch_coefficients;
using cpugrad::pnam::count_nonfinite;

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

PNAM_PUBLIC int pnam_a2_initialize_packed_v1(uint64_t seed, int ir_taps,
    float* lite, size_t lite_count, float* full, size_t full_count,
    size_t* inactive_lite, size_t* inactive_full) {
    return guard([&] {
        require(lite && full && inactive_lite && inactive_full, "Null A2 initialization destination");
        require(ir_taps == 0 || (ir_taps >= 2 && ir_taps <= 8192), "Invalid FIR taps");
        const size_t tail = ir_taps ? size_t(ir_taps-1) : 0;
        require(lite_count == pnam::initialization::count(3)+tail &&
                full_count == pnam::initialization::count(8)+tail, "Invalid A2 initialization size");
        pnam::initialization::packed_a2(seed, lite, full, ir_taps, inactive_lite, inactive_full);
        return PNAM_OK;
    });
}

PNAM_PUBLIC const char* pnam_a2_hyper_layout_v1(int channels) {
    const char* result=nullptr;
    guard([&] {
        require(channels==3 || channels==8, "Invalid HyperA2 channels");
        static const std::array<std::string,2> layouts{
            pnam::initialization::hyper_layout(3),pnam::initialization::hyper_layout(8)};
        result=layouts[channels==8].c_str();
        return PNAM_OK;
    });
    return result;
}
PNAM_PUBLIC int pnam_a2_initialize_hyper_v1(uint64_t seed, uint64_t skip, int channels,
    int input_dim, const int* hidden, size_t hidden_count,
    const float* coefficients, size_t coefficient_count, const int* targets,
    size_t target_count,float* result,size_t result_count,uint64_t* next_draw) {
    return guard([&] {
        require(next_draw, "Null HyperA2 RNG cursor");
        *next_draw=pnam::initialization::hyper_a2(seed,skip,channels,input_dim,
            hidden,hidden_count,coefficients,coefficient_count,targets,target_count,result,result_count);
        return PNAM_OK;
    });
}

PNAM_PUBLIC int pnam_a2_initialize_hyper_v2(uint64_t seed, uint64_t skip, int channels,
    int input_dim, const int* hidden, size_t hidden_count,
    const float* coefficients, size_t coefficient_count, const int* targets,
    size_t target_count,float* result,size_t result_count,uint64_t* next_draw) {
    return guard([&] {
        require(next_draw, "Null HyperA2 RNG cursor");
        *next_draw=pnam::initialization::hyper_a2(seed,skip,channels,input_dim,
            hidden,hidden_count,coefficients,coefficient_count,targets,target_count,result,result_count,true);
        return PNAM_OK;
    });
}

PNAM_PUBLIC int pnam_a2_initialize_film_v1(uint64_t seed,int input_dim,int neural,
    const float* coefficients,size_t coefficient_count,float* result,size_t result_count) {
    return guard([&] {
        require(neural==0 || neural==1, "Invalid FiLMA2 conditioning");
        pnam::initialization::film_a2(seed,input_dim,neural!=0,
            coefficients,coefficient_count,result,result_count);
        return PNAM_OK;
    });
}

PNAM_PUBLIC const char* pnam_a2_initial_config_v1(int channels, int activation) {
    const char* result = nullptr;
    guard([&] {
        require(channels == 3 || channels == 8, "Invalid A2 initialization channels");
        require(activation == PNAM_ACT_LEAKY_RELU || activation == PNAM_ACT_FAST_TANH,
                "Invalid A2 initialization activation");
        static const std::array<std::string,4> configs{
            pnam::initialization::export_config(3,false), pnam::initialization::export_config(3,true),
            pnam::initialization::export_config(8,false), pnam::initialization::export_config(8,true)};
        result = configs[(channels == 8 ? 2 : 0) + activation].c_str();
        return PNAM_OK;
    });
    return result;
}

// NAM-compatible metadata metrics (no Python, SciPy or data-loader dependency).
PNAM_PUBLIC int pnam_export_finalize_v1(const char* payload_json,const char* request_json,const char** out) {
    return guard([&]{
        require(payload_json&&request_json&&out,"Missing export finalization arguments");
        *out=nullptr;
        using namespace pnam::export_finalization;
        auto payload=finalize(Json::parse(payload_json),Json::parse(request_json),date_now());
        pnam::export_weight_compaction::compact(payload);
        g_finalized_export=payload.dump();
        *out=g_finalized_export.c_str();
        return PNAM_OK;
    });
}

PNAM_PUBLIC int pnam_export_compact_v1(const char* payload_json,const char** out) {
    return guard([&]{
        require(payload_json&&out,"Missing export compaction arguments");
        *out=nullptr;
        auto payload=pnam::export_weight_compaction::Json::parse(payload_json);
        pnam::export_weight_compaction::compact(payload);
        g_compacted_export=payload.dump();
        *out=g_compacted_export.c_str();
        return PNAM_OK;
    });
}

struct PnamTrainingCapture : pnam::training_dataset::Capture {
    using Capture::Capture;
};
PNAM_PUBLIC PnamTrainingCapture* pnam_training_capture_create_v1(const float* input,const float* target,
    size_t count,int rate,size_t context,const char* row_json,const char* params_json) {
    PnamTrainingCapture* result=nullptr;
    guard([&]{
        require(row_json&&params_json,"Missing capture metadata");
        using pnam::training_dataset::Json;
        result=new PnamTrainingCapture(input,target,count,rate,context,Json::parse(row_json),Json::parse(params_json));
        return PNAM_OK;
    });
    return result;
}
PNAM_PUBLIC int pnam_training_capture_load_v1(const char* input_path,const char* target_path,
    int rate,size_t context,const char* row_json,const char* params_json,PnamTrainingCapture** out){
    if(out)*out=nullptr;
    return guard([&]{
        require(out&&row_json&&params_json&&rate>0,"Invalid capture file arguments");
        try{
            namespace audio=pnam::training_audio;
            audio::Wave input(audio::path(input_path)),target(audio::path(target_path));
            require(input.rate()==rate&&target.rate()==rate&&input.channels()==1&&target.channels()==1&&
                    input.count()==target.count(),
                    "Fast CPU requires matching mono capture files at the project sample rate");
            auto x=input.read<float>(0,input.count()),y=target.read<float>(0,target.count());
            *out=new PnamTrainingCapture(x.data(),y.data(),x.size(),rate,context,audio::Json::parse(row_json),audio::Json::parse(params_json));
            return PNAM_OK;
        }catch(const pnam::training_audio::Unsupported& e){g_error=e.what();return PNAM_AUDIO_UNSUPPORTED;}
    });
}
PNAM_PUBLIC int pnam_training_audio_info_v1(const char* audio_path,int* rate,int* channels,uint64_t* frames){
    return guard([&]{
        require(rate&&channels&&frames,"Missing audio info output");
        try{
            pnam::training_audio::Wave audio(pnam::training_audio::path(audio_path));
            *rate=audio.rate();*channels=audio.channels();*frames=audio.count();return PNAM_OK;
        }catch(const pnam::training_audio::Unsupported& e){g_error=e.what();return PNAM_AUDIO_UNSUPPORTED;}
    });
}
PNAM_PUBLIC int pnam_training_pre_blip_noise_v1(const char* capture_path,int rate,double* out){
    return guard([&]{
        require(out,"Missing pre-blip noise output");
        try{
            *out=pnam::training_audio::pre_blip_noise(pnam::training_audio::path(capture_path),rate);
            return PNAM_OK;
        }catch(const pnam::training_audio::Unsupported& e){g_error=e.what();return PNAM_AUDIO_UNSUPPORTED;}
    });
}
PNAM_PUBLIC void pnam_training_capture_destroy_v1(PnamTrainingCapture* capture){delete capture;}
PNAM_PUBLIC int pnam_training_capture_views_v1(PnamTrainingCapture* capture,float** x,float** y,
    size_t* count,float** params,size_t* params_count){
    return guard([&]{
        require(capture&&x&&y&&count&&params&&params_count,"Missing capture view");
        *x=capture->x.data();*y=capture->y.data();*count=capture->x.size();
        *params=capture->params.data();*params_count=capture->params.size();return PNAM_OK;
    });
}
PNAM_PUBLIC int pnam_training_audio_power_v1(const float* data,size_t count,int square32,double* out){
    return guard([&]{
        require(out&&(square32==0||square32==1),"Invalid audio power arguments");
        *out=pnam::training_dataset::power(data,count,square32!=0);return PNAM_OK;
    });
}
PNAM_PUBLIC int pnam_training_audio_normalization_v1(const float* data,size_t count,const double* saved,double* out){
    return guard([&]{require(out,"Missing normalization output");
        *out=pnam::training_dataset::normalization(data,count,saved);return PNAM_OK;});
}
PNAM_PUBLIC int pnam_training_audio_scale_v1(float* data,size_t count,double factor){
    return guard([&]{pnam::training_dataset::scale(data,count,factor);return PNAM_OK;});
}
PNAM_PUBLIC int pnam_training_window_counts_v1(size_t length,size_t context,size_t frames,size_t* train,size_t* validation){
    return guard([&]{require(train&&validation,"Missing window counts");
        pnam::training_dataset::window_counts(length,context,frames,*train,*validation);return PNAM_OK;});
}
PNAM_PUBLIC int pnam_training_corpus_energies_v1(const float* const* targets,const size_t* lengths,
    const uint8_t* mute,size_t count,int segment,double coefficient,double floor_db,double* out){
    return guard([&]{pnam::training_dataset::corpus_energies(targets,lengths,mute,count,segment,coefficient,floor_db,out);
        return PNAM_OK;});
}
PNAM_PUBLIC int pnam_training_loss_scales_v1(const float* target,size_t count,const char* settings,
    int synthetic,const double* noise,int modern,double* out){
    return guard([&]{require(target&&count&&settings&&out&&(synthetic==0||synthetic==1)&&(modern==0||modern==1),
        "Invalid capture loss scale arguments");
        pnam::training_dataset::loss_scales(target,count,pnam::training_dataset::Json::parse(settings),
            synthetic!=0,noise,modern!=0,out);return PNAM_OK;});
}
PNAM_PUBLIC int pnam_training_esr_reduce_v1(const double* pairs,size_t count,double denominator,double* out){
    return guard([&]{pnam::training_dataset::esr_reduce(pairs,count,denominator,out);return PNAM_OK;});
}
struct PnamValidationPlan : pnam::training_validation::Plan {using Plan::Plan;};
PNAM_PUBLIC PnamValidationPlan* pnam_validation_create_v1(const float* const* inputs,const float* const* targets,
    const size_t* lengths,const uint8_t* exclude,size_t count,size_t context,size_t frames){
    PnamValidationPlan* result=nullptr;
    guard([&]{result=new PnamValidationPlan(inputs,targets,lengths,exclude,count,context,frames);return PNAM_OK;});
    return result;
}
PNAM_PUBLIC void pnam_validation_destroy_v1(PnamValidationPlan* p){delete p;}
PNAM_PUBLIC int pnam_validation_counts_v1(PnamValidationPlan* p,size_t* rows,size_t* windows){
    return guard([&]{require(p&&rows&&windows,"Missing validation counts");*rows=p->rows.size();*windows=p->total;return PNAM_OK;});
}
PNAM_PUBLIC int pnam_validation_row_v1(PnamValidationPlan* p,size_t row,size_t* source,size_t* first,size_t* count){
    return guard([&]{require(p&&row<p->rows.size()&&source&&first&&count,"Invalid validation row");
        const auto& r=p->rows[row];*source=r.source;*first=r.first;*count=r.count;return PNAM_OK;});
}
PNAM_PUBLIC int pnam_validation_group_v1(PnamValidationPlan* p,size_t limit,int per_capture,size_t* first,size_t* count){
    return guard([&]{require(p&&first&&count&&(per_capture==0||per_capture==1),"Invalid validation group");
        *first=p->cursor;*count=p->group(limit,per_capture!=0);return PNAM_OK;});
}
PNAM_PUBLIC int pnam_validation_windows_v1(PnamValidationPlan* p,size_t first,size_t count,
    size_t* rows,size_t* offsets,size_t* frames){
    return guard([&]{require(p&&rows&&offsets&&frames&&first<=p->total&&count<=p->total-first,"Invalid validation windows");
        for(size_t i=0;i<count;++i){const auto w=p->window(first+i);rows[i]=w.row;offsets[i]=w.start;frames[i]=w.frames;}
        return PNAM_OK;});
}
PNAM_PUBLIC int pnam_validation_submit_v1(PnamValidationPlan* p,size_t first,const double* errors,size_t count){
    return guard([&]{require(p!=nullptr,"Missing validation plan");p->submit(first,errors,count);return PNAM_OK;});
}
PNAM_PUBLIC int pnam_validation_scores_v1(PnamValidationPlan* p,size_t first,size_t capacity,double* scores,size_t* copied){
    return guard([&]{require(p&&copied&&first<=p->completed&&(capacity==0||scores),"Invalid validation score view");
        *copied=std::min(capacity,p->completed-first);
        for(size_t i=0;i<*copied;++i){scores[2*i]=p->scores[first+i][0];scores[2*i+1]=p->scores[first+i][1];}
        return PNAM_OK;});
}
PNAM_PUBLIC int pnam_validation_mean_v1(PnamValidationPlan* p,double* out){
    return guard([&]{require(p!=nullptr,"Missing validation plan");p->mean(out);return PNAM_OK;});
}
PNAM_PUBLIC int pnam_validation_sse_v1(const float* prediction,const float* target,size_t count,int wide,double* out){
    return guard([&]{require(out&&(wide==0||wide==1),"Invalid validation SSE arguments");
        *out=pnam::training_validation::squared_error(prediction,target,count,wide!=0);return PNAM_OK;});
}
PNAM_PUBLIC int pnam_metadata_loudness(const float* response, size_t count,
                                      size_t stimulus_count, double* db) {
    return guard([&]{
        require(db, "missing metadata loudness output");
        *db = pnam_metadata::loudness(response, count, stimulus_count);
        return PNAM_OK;
    });
}
PNAM_PUBLIC int pnam_metadata_gain(const double* levels, double* gain) {
    return guard([&]{
        require(gain, "missing metadata gain output");
        *gain = pnam_metadata::gain(levels);
        return PNAM_OK;
    });
}

PNAM_PUBLIC int pnam_a2_metadata(const float* weights, size_t weight_count,
        int channels, float scale, int activation, int ir_taps,
        const float* stimulus, size_t count, double* loudness, double* gain) {
    return guard([&]() -> int {
        require(weights && stimulus && loudness && gain && count >= pnam_metadata::bursts,
                "invalid A2 metadata arguments");
        require((activation == PNAM_ACT_LEAKY_RELU || activation == PNAM_ACT_FAST_TANH)
                && (ir_taps == 0 || (ir_taps >= 2 && ir_taps <= 8192))
                && isFinite(scale), "invalid A2 metadata topology");
        require(channels == 3 || channels == 8 || channels == 16,
                "invalid A2 metadata width");
        const size_t tail = ir_taps ? size_t(ir_taps - 1) : 0;
        const size_t expected = 179u * size_t(channels) * channels + 86u * channels + 1u;
        require(weight_count == expected + tail, "invalid A2 metadata weight count");
        const size_t context = PNAM_RECEPTIVE_FIELD + tail;
        require(count <= std::numeric_limits<size_t>::max() - context,
                "A2 metadata stimulus too long");
        for (size_t i = 0; i < count; ++i)
            require(isFinite(stimulus[i]), "nonfinite A2 metadata stimulus");
        for (size_t i = 0; i < weight_count; ++i)
            require(isFinite(weights[i]), "nonfinite A2 metadata weights");

        // Bounded graph sizes. Each chunk has its original causal context;
        // the FIR uses the same fixed first tap and native FFT as training.
        constexpr size_t block = 4096;
        using Kernel = std::unique_ptr<PnamA2Kernel, decltype(&a2_destroy)>;
        using Fir = std::unique_ptr<PnamFirFft, decltype(&pnam_fir_fft_destroy)>;
        struct Window {
            Kernel graph{nullptr, a2_destroy};
            Fir fir{nullptr, pnam_fir_fft_destroy};
            std::vector<float> raw;
        };
        std::map<size_t, Window> windows;
        std::vector<float> padded(count + context, 0.f), response(count);
        std::array<double, pnam_metadata::sweep_points> levels{};
        for (size_t i = 0; i < levels.size(); ++i) {
            const float amplitude = float(double(i) / 10.);
            for (size_t j = 0; j < count; ++j) padded[context + j] = amplitude * stimulus[j];
            for (size_t pos = 0; pos < count;) {
                const size_t n = std::min(block, count - pos);
                auto& w = windows[n];
                if (!w.graph) {
                    w.graph.reset(pnam_a2_create_ex(channels, int(n + tail), scale, activation, 0, 1));
                    if (!w.graph) return PNAM_ERR;
                    require(a2_count(w.graph.get()) == expected, "A2 metadata topology count mismatch");
                    if (tail) {
                        w.fir.reset(pnam_fir_fft_create(n, size_t(ir_taps)));
                        if (!w.fir) return PNAM_ERR;
                        w.raw.resize(n + tail);
                    }
                }
                const int status = a2_forward(w.graph.get(), weights, padded.data() + pos,
                                              tail ? w.raw.data() : response.data() + pos);
                if (status != PNAM_OK) return status;
                if (tail) {
                    const int fir_status = pnam_fir_fft_forward(w.fir.get(), w.raw.data(),
                                                                weights + expected, response.data() + pos);
                    if (fir_status != PNAM_OK) return fir_status;
                }
                pos += n;
            }
            levels[i] = pnam_metadata::loudness(response.data(), response.size(), count);
        }
        *loudness = levels.back();
        *gain = pnam_metadata::gain(levels.data());
        return PNAM_OK;
    });
}

PNAM_PUBLIC double pnam_grad_norm_sq(const float* g, size_t n, size_t* nonfinite_count) { return cpugrad::pnam::grad_norm_sq(g,n,nonfinite_count); }

PNAM_PUBLIC double pnam_clip_scale(double norm_sq, double clip_val) { return cpugrad::pnam::clip_scale(norm_sq,clip_val); }

// Adam/AdamW, same float operations as native/fast_cpu/adam.cpp (which
// mirrors optimize() in fast_cpu_training.py bit for bit). No FMA
// contraction: CMake must compile this file's adam loop with
// -ffp-contract=off / /fp:precise, as it does for adam.cpp.
PNAM_PUBLIC void adam_update(float* w, const float* g, float* m, float* v, size_t n,
                             double scale, int wide, int mode, float decay, float shrink,
                             float step_size, float bias2) {
    cpugrad::pnam::adam_update(w,g,m,v,n,scale,wide,mode,decay,shrink,step_size,bias2);
}


PNAM_PUBLIC int pnam_adam_grouped(float* const* weights, const float* const* grads,
        float* const* moments, float* const* variances, const size_t* sizes,
        const double* rates, size_t groups, size_t step, double decay,
        double clip, int use_clip, int wide_when_clipped, int adamw, int validate) {
    return guard([&]{
        if (!cpugrad::pnam::adam_grouped(weights, grads, moments, variances, sizes, rates,
                groups, step, decay, clip, use_clip, wide_when_clipped, adamw, validate))
            return fail("non-finite gradient", PNAM_ERR_NONFINITE);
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
    return guard([&]{
        cpugrad::pnam::waveform_coefficients(targets, batch, frames, settings, energies, synthetic, coeffs);
        return PNAM_OK;
    });
}

PNAM_PUBLIC int pnam_capture_loss_scales(const float* target, int frames,
                                         int rms_normalization, double rms_exponent,
                                         int snr_weighted, double noise_power,
                                         int synthetic, int synthetic_mute_reference_rms,
                                         double* out) {
    return guard([&]{
        cpugrad::pnam::capture_loss_scales(target, frames, rms_normalization, rms_exponent,
            snr_weighted, noise_power, synthetic, synthetic_mute_reference_rms, out);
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
                + (l+2<widths.size()?cpugrad::conditioner::learnedCount(slope):0);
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
                if (const int n=cpugrad::conditioner::learnedCount(slope); n) {
                    auto& deriv=inputs[layers+l];
                    auto& dp=inputs[2*layers+l];
                    deriv.resize(outN); dp.resize(size_t(outN)*n);
                    for(int i=0;i<outN;++i) {
                        auto r=cpugrad::conditioner::learned(y[i],slope,params+pos);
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
                        auto [value,gradient]=cpugrad::conditioner::fixed(y[i],slope);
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
                + (l+1<layers?cpugrad::conditioner::learnedCount(slope):0);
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
            if (const int n=cpugrad::conditioner::learnedCount(slope); n) {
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
        require(cpugrad::conditioner::validCode(slope), "hyper: invalid conditioner activation code");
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
// Evaluation uses the same scalar forwardRow as training, but never changes
// lastParams or rows (a snapshot may also carry a pending backward tape).
PNAM_PUBLIC int pnam_hyper_predict_rows_v1(PnamHyper* h,const float* params,size_t param_count,
    const float* controls,size_t rows,size_t control_width,float* weights,size_t weight_count) {
    return guard([&] {
        require(h && params && param_count == h->paramCount() && rows && weights,
                "hyper prediction: invalid parameters or rows");
        require(control_width == size_t(h->mlp.inputCount()) &&
                (!control_width || (controls && rows <= SIZE_MAX/control_width)),
                "hyper prediction: invalid control width");
        require(h->count > 0 && rows <= SIZE_MAX/size_t(h->count) &&
                weight_count == rows*size_t(h->count), "hyper prediction: invalid output size");
        PnamHyper::Row scratch;
        for(size_t i=0;i<rows;++i)
            h->forwardRow(params,control_width ? controls+i*control_width : nullptr,
                          scratch,weights+i*size_t(h->count));
        return PNAM_OK;
    });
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
        require(cpugrad::conditioner::validCode(slope), "film: invalid conditioner activation code");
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
PNAM_PUBLIC int pnam_film_predict_rows_v1(PnamFilm* f,const float* params,size_t param_count,
    const float* controls,size_t rows,size_t control_width,float* lite,size_t lite_count,
    float* full,size_t full_count) {
    return guard([&] {
        require(f && params && param_count == f->paramCount() && rows && controls && full,
                "film prediction: invalid parameters or rows");
        require(control_width && control_width == size_t(f->mlp.inputCount()) &&
                rows <= SIZE_MAX/control_width, "film prediction: invalid control width");
        require(f->fullCount > 0 && rows <= SIZE_MAX/size_t(f->fullCount) &&
                full_count == rows*size_t(f->fullCount), "film prediction: invalid Full output size");
        require(f->liteCount >= 0 && (!f->liteCount || (lite && rows <= SIZE_MAX/size_t(f->liteCount))) &&
                lite_count == rows*size_t(f->liteCount), "film prediction: invalid Lite output size");
        PnamFilm::Row scratch;
        for(size_t i=0;i<rows;++i)
            f->forwardRow(params,controls+i*control_width,scratch,
                          f->liteCount ? lite+i*size_t(f->liteCount) : nullptr,full+i*size_t(f->fullCount));
        return PNAM_OK;
    });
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

using cpugrad::pnam::SpectralResolution;
using cpugrad::pnam::SpectralCacheImpl;
using cpugrad::pnam::kResolutions;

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
        std::vector<Entry> validationKernels;
        size_t validationFrameSize=0;
        int validationTail=0;
        void PinThread() {}
        PnamA2Kernel* validationKernel(int channels,int frames,float scale,int activation,size_t normal){
            if(validationFrameSize!=normal){
                validationKernels.clear();validationFrameSize=normal;validationTail=0;
            }
            if(size_t(frames)!=normal&&validationTail!=frames){
                validationKernels.erase(std::remove_if(validationKernels.begin(),validationKernels.end(),
                    [&](const Entry& e){return size_t(e.frames)!=normal;}),validationKernels.end());
                validationTail=frames;
            }
            for(auto& e:validationKernels)if(e.channels==channels&&e.frames==frames&&e.scale==scale&&e.activation==activation)
                return e.kernel.get();
            std::unique_ptr<PnamA2Kernel,decltype(&a2_destroy)> kernel(
                pnam_a2_create_ex(channels,frames,scale,activation,0,0),a2_destroy);
            if(!kernel)return nullptr;
            validationKernels.push_back({channels,frames,activation,scale,std::move(kernel)});
            return validationKernels.back().kernel.get();
        }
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

PNAM_PUBLIC int pnam_cpu_pool_validation_v1(PnamCpuPool* pool,PnamValidationPlan* plan,
    size_t first,size_t count,const float* const* lite,const float* const* full,
    const int* channels,const float* scales,int activation,int active_mask,double* errors){
    return pnam_cpu_pool_validation_v2(pool,plan,first,count,lite,full,channels,scales,activation,active_mask,0,nullptr,errors);
}
PNAM_PUBLIC int pnam_cpu_pool_validation_v2(PnamCpuPool* pool,PnamValidationPlan* plan,
    size_t first,size_t count,const float* const* lite,const float* const* full,
    const int* channels,const float* scales,int activation,int active_mask,int taps,const uint8_t* fft_flags,double* errors){
#ifndef PNAM_CPUGRAD_NO_GRAPH
    return guard([&]{
        require(pool&&plan&&channels&&scales&&errors&&count&&first==plan->cursor&&count<=plan->total-first&&
                (taps==0||(taps>=2&&taps<=8192&&fft_flags))&&
                plan->context==PNAM_RECEPTIVE_FIELD+size_t(taps?taps-1:0)&&active_mask>0&&active_mask<=3&&
                (!(active_mask&1)||lite)&&(!(active_mask&2)||full)&&
                (activation==PNAM_ACT_LEAKY_RELU||activation==PNAM_ACT_FAST_TANH),
                "Invalid native CPU validation block");
        const size_t tail=taps?size_t(taps-1):0;
        std::atomic<size_t> next{0};std::atomic<bool> failed{false};
        pool->pool->Run([&](PnamCpuPool::Worker& worker,size_t){
            std::vector<float> prediction,raw;
            std::unique_ptr<PnamFirFft,decltype(&pnam_fir_fft_destroy)> fir(nullptr,pnam_fir_fft_destroy);
            size_t fir_frames=0;
            for(;;){
                const size_t i=next.fetch_add(1,std::memory_order_relaxed);
                if(i>=count||failed.load(std::memory_order_relaxed))break;
                try{
                    const auto w=plan->window(first+i);
                    const auto& row=plan->rows[w.row];
                    require(w.frames<=size_t(INT32_MAX)-tail,"Validation window too long");
                    if(tail)raw.resize(w.frames+tail);
                    prediction.resize(w.frames);
                    for(int side=0;side<2;++side)if(active_mask&(1<<side)){
                        const auto* weights=(side?full:lite)[w.row];
                        require(weights,"Missing validation weights");
                        auto* k=worker.validationKernel(channels[side],int(w.frames+tail),scales[side],activation,plan->frames+tail);
                        if(!k||a2_forward(k,weights,row.input+w.start,tail?raw.data():prediction.data())!=PNAM_OK)
                            throw std::runtime_error("Native CPU validation forward failed");
                        if(tail){
                            const float* coeff=weights+a2_count(k);
                            if(fft_flags[i]){
                                if(!fir||fir_frames!=w.frames){
                                    fir.reset(pnam_fir_fft_create(w.frames,size_t(taps)));fir_frames=w.frames;
                                }
                                if(!fir||pnam_fir_fft_forward(fir.get(),raw.data(),coeff,prediction.data())!=PNAM_OK)
                                    throw std::runtime_error("Native CPU validation FIR failed");
                            }else cpugrad::DirectFirForward(raw.data(),coeff,tail,w.frames,prediction.data());
                        }
                        errors[2*i+side]=pnam::training_validation::squared_error(
                            prediction.data(),row.target+w.start,w.frames,false);
                    }
                    if(active_mask!=3)errors[2*i+(active_mask==1?1:0)]=errors[2*i+(active_mask==1?0:1)];
                }catch(...){failed.store(true,std::memory_order_relaxed);}
            }
        });
        if(failed.load())return fail("Native CPU validation forward failed");
        return PNAM_OK;
    });
#else
    (void)pool;(void)plan;(void)first;(void)count;(void)lite;(void)full;(void)channels;(void)scales;
    (void)activation;(void)active_mask;(void)taps;(void)fft_flags;(void)errors;
    return fail("built without the cpugrad graph");
#endif
}
PNAM_PUBLIC int pnam_cpu_validation_run_v1(PnamCpuPool* pool,PnamValidationPlan* plan,
    size_t limit,const float* const* lite,const float* const* full,const int* channels,
    const float* scales,int activation,int mask,int taps,int full_fft,const uint8_t* partial_fft,
    PnamValidationEventV1 event,void* user,int* finished,double* mean){
    if(finished)*finished=0;
    return guard([&]{
        require(plan&&pool&&(full_fft==0||full_fft==1)&&(!taps||partial_fft),
                "Invalid CPU validation split");
        std::vector<uint8_t> flags;
        return pnam::training_validation::run(*plan,limit,false,
            [&](size_t first,size_t count,double* errors){
                if(taps){
                    flags.resize(count);
                    for(size_t i=0;i<count;++i){
                        const auto w=plan->window(first+i);
                        flags[i]=w.frames==plan->frames?uint8_t(full_fft):partial_fft[w.row];
                    }
                }
                return pnam_cpu_pool_validation_v2(pool,plan,first,count,lite,full,channels,scales,
                    activation,mask,taps,taps?flags.data():nullptr,errors);
            },
            [&](int type,size_t index,size_t total,const double* score){
                return event?event(type,index,total,score,user):0;
            },finished,mean);
    });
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

using cpugrad::pnam::level_gradient;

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
    virtual void backwardSaved(const float* error, float* gradient) = 0;
    virtual void mixedSpectral(const float* inputs,const float* prediction,const float* target,float* gradient) = 0;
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
    bool perWindow;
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
            std::shared_ptr<gpugrad::GpuTrainingContext> shared = {}, unsigned slot = 0, bool windowWeights = false)
        : options(options_), batch(batch_), frames(options_.frames),
          irTail(irTaps ? irTaps - 1 : 0), perWindow(windowWeights), rawFrames(size_t(frames) + irTail),
          inLen(rawFrames + PNAM_RECEPTIVE_FIELD), weightCount(probeCount()),
          model(activationType(activation)),
          contextOwner(shared ? std::move(shared) : std::make_shared<gpugrad::GpuTrainingContext>(
                  device, batch_, (2 * weightCount + 4096)*(windowWeights?batch_:1),
                  arenaFloats(batch_, frames, irTail, weightCount) + (windowWeights?21*weightCount*size_t(batch_-1):0),windowWeights)),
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
        if(perWindow){require(!irTail,"per-window GPU graph requires host FIR");context.SetWindowParameters();}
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
        for(int w=0;w<(perWindow?batch:1);++w){
            size_t next = 0;
            for (const auto& block : blocks())
                for (size_t i = 0; i < block.weights.count; i++)
                    block.weights.host[w*block.weights.windowStride+i] = weights[size_t(w)*weightCount+weightMap[next++]];
        }
        context.ParametersChanged();
        if (irTail) std::copy_n(weights + weightCount, irTail, pendingTail.begin());
    }
    void readGradient(float* gradient) {
        for(int w=0;w<(perWindow?batch:1);++w){
            size_t next = 0;
            for (const auto& block : blocks())
                for (size_t i = 0; i < block.dWeights.count; i++)
                    gradient[size_t(w)*weightCount+weightMap[next++]] = block.dWeights.host[w*block.dWeights.windowStride+i];
        }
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

    void mixedSpectral(const float* inputs,const float* prediction,const float* target,float* gradient) override {
        require(perWindow && !irTail,"mixed spectral requires independent weights");
        uploadData(inputs,target);
        context.Upload(scratch,prediction);
        context.Begin();
        dOutput.SetZero();
        float co[PNAM_COEFFS]{};co[3]=co[6]=1.f;
        setMrStftTerm(co);
        if(!spectralReady){mrStft->EnableConvergence();spectralReady=true;}
        mrStft->Record(lossOffsets(),0,scratch,dOutput,lossShift(),batch,1.0/batch,useFullSpectra());
        context.Submit();
        context.Download(dOutput,gradient);
    }
    void backwardSaved(const float* error,float* gradient) override {
        context.Upload(dOutput, error);
        backwardFromDOutput(gradient);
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
#include "GpuAdamSession.h"
#include "GpuConditioner.h"
namespace {

using gpugrad::GpuAdamSession;


}  // namespace
#endif

struct PNAM_HIDDEN PnamGpuEngine {
    PnamGpuOptions options{};
    std::string deviceName, driverName;
#ifndef PNAM_CPUGRAD_NO_GPU
    std::unique_ptr<gpugrad::GpuDevice> device;
    std::vector<std::unique_ptr<GpuSideBase>> sides;
    std::vector<std::unique_ptr<GpuSideBase>> windowSides;
    std::vector<bool> windowUnavailable;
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
GpuSideBase* windowSideAt(PnamGpuEngine* e,int side) {
    (void)sideAt(e,side);
    if(e->windowSides.size()<e->sides.size()){
        e->windowSides.resize(e->sides.size());e->windowUnavailable.resize(e->sides.size());
    }
    const auto [channels,activation,taps]=e->sideConfig[side];
    if(taps || e->windowUnavailable[side])return nullptr;
    if(!e->windowSides[side]){
        try{
            if(channels==3)e->windowSides[side]=std::make_unique<GpuSide<3>>(
                *e->device,e->options,e->options.batch,e->sideHeadScale[side],activation,0,
                std::shared_ptr<gpugrad::GpuTrainingContext>{},0,true);
            else e->windowSides[side]=std::make_unique<GpuSide<8>>(
                *e->device,e->options,e->options.batch,e->sideHeadScale[side],activation,0,
                std::shared_ptr<gpugrad::GpuTrainingContext>{},0,true);
            sideAt(e,side).copyTuningTo(*e->windowSides[side]);
        }catch(const std::exception&){e->windowSides[side].reset();e->windowUnavailable[side]=true;}
    }
    return e->windowSides[side].get();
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
        const size_t count = sideAt(e,side).count();
        const size_t inLen = sideInputLength(e, side);
        if(auto* graph=windowSideAt(e,side))graph->forward(weights_batch,inputs,outputs);
        else {
            auto& single=singleSideAt(e,side);
            for (int w=0;w<e->options.batch;++w)
                single.forward(weights_batch+size_t(w)*count,inputs+size_t(w)*inLen,outputs+size_t(w)*e->options.frames);
        }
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
        if(auto* graph=windowSideAt(e,side)){
            // Replay forward: the public API permits other submissions between calls.
            graph->backward(e->forwards.at(side).weights.data(),e->forwards.at(side).inputs.data(),error,gradient_batch);
            return finishStepStatus(e,gradient_batch,size_t(e->options.batch)*graph->count(),nullptr,nullptr,nullptr);
        }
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

PNAM_PUBLIC int pnam_gpu_validation_v1(PnamValidationPlan* plan,size_t first,size_t count,
    PnamGpuEngine* const* engines,const int* slots,size_t partitions,const float* const* lite,
    const float* const* full,int mask,int prediction,const int64_t* resident_bases,
    size_t resident_samples,int taps,int fft_ir,double* errors){
#ifndef PNAM_CPUGRAD_NO_GPU
    return guard([&]{
        require(plan&&engines&&slots&&partitions&&partitions<=256&&count&&first==plan->cursor&&
                count<=plan->total-first&&mask>0&&mask<=3&&errors&&
                (!(mask&1)||lite)&&(!(mask&2)||full)&&(prediction==0||prediction==1)&&
                (taps==0||(taps>=2&&taps<=8192))&&(fft_ir==0||fft_ir==1)&&
                (!prediction||(partitions==1&&taps==0)),"Invalid GPU validation block");
        const size_t tail=taps?size_t(taps-1):0;
        require(plan->frames<=size_t(INT32_MAX)-tail,"Invalid GPU validation frame count");
        const size_t raw_frames=plan->frames+tail;
        require(plan->context==PNAM_RECEPTIVE_FIELD+tail,"Invalid GPU validation context");
        const size_t in_len=plan->context+plan->frames;
        size_t batch=0;
        bool shared=false;
        for(int s=0;s<2;++s)if(mask&(1<<s)){
            size_t total=0;
            for(size_t p=0;p<partitions;++p){
                const size_t j=s*partitions+p;auto* e=engines[j];
                require(e&&e->options.batch>0&&size_t(e->options.frames)==raw_frames&&
                        slots[j]>=0&&slots[j]<int(e->sides.size())&&
                        sideInputLength(e,slots[j])==in_len,"Invalid GPU validation engine geometry");
                total+=size_t(e->options.batch);
                for(size_t q=0;q<j;++q)if((mask&(1<<(q/partitions)))&&engines[q]==e){
                    require(q/partitions!=size_t(s)&&partitions==1&&slots[q]!=slots[j],
                            "GPU validation engines overlap");
                    shared=true;
                }
            }
            require(!batch||batch==total,"GPU validation partition batch mismatch");batch=total;
        }
        // Each side keeps exactly the former batch boundaries; full legacy
        // batches use native MSE*frames, partial ones use float32 host SSE.
        auto run_side=[&](int side,size_t begin,size_t end){
            const float* const* weights=side?full:lite;
            std::unique_ptr<PnamFirFft,decltype(&pnam_fir_fft_destroy)> fir(nullptr,pnam_fir_fft_destroy);
            for(size_t start=begin;start<end;start+=batch){
                const size_t n=std::min(batch,end-start);
                std::vector<pnam::training_validation::Window> windows;
                windows.reserve(n);
                for(size_t k=0;k<n;++k)windows.push_back(plan->window(first+start+k));
                if(prediction)for(const auto& w:windows)
                    require(w.row==windows.front().row,"GPU prediction batch crosses captures");
                bool full_batch=!prediction&&!tail&&n==batch;
                if(full_batch)for(const auto& w:windows)if(w.frames!=plan->frames)full_batch=false;
                // Keep partition dispatch parallel, but perform the host FIR
                // and ordered SSE after the independent device calls finish.
                struct Part{
                    PnamGpuEngine* e;int slot;size_t offset,capacity,valid,base;
                    std::vector<float> inputs,weights,targets,output;std::vector<double> mse;
                    std::vector<uint32_t> starts;
                };
                std::vector<Part> parts;parts.reserve(partitions);
                size_t offset=0;
                for(size_t p=0;p<partitions;++p){
                    const size_t j=side*partitions+p;auto* e=engines[j];
                    const size_t capacity=size_t(e->options.batch),valid=offset<n?std::min(capacity,n-offset):0;
                    const size_t base=sideAt(e,slots[j]).count();
                    Part part{e,slots[j],offset,capacity,valid,base};
                    part.output.resize(capacity*raw_frames);
                    if(prediction){
                        const auto row=windows.front().row;
                        const int64_t resident=resident_bases?resident_bases[row]:-1;
                        bool use_resident=resident>=0&&uint64_t(resident)<=resident_samples;
                        if(use_resident){
                            for(const auto& w:windows){
                                if(w.start>resident_samples-size_t(resident)||
                                   in_len>resident_samples-size_t(resident)-w.start||
                                   uint64_t(resident)+w.start>UINT32_MAX){use_resident=false;break;}
                            }
                        }
                        if(use_resident){
                            for(const auto& w:windows)part.starts.push_back(uint32_t(uint64_t(resident)+w.start));
                            part.starts.resize(capacity,part.starts.back());
                        }
                        require(weights[row]!=nullptr,"Missing GPU validation weights");
                        part.weights.assign(weights[row],weights[row]+base);
                    }else{
                        part.weights.resize(capacity*base,0.f);
                        if(full_batch){part.targets.resize(capacity*plan->frames);part.mse.resize(capacity*2);}
                        for(size_t k=0;k<valid;++k){
                            const auto& w=windows[offset+k];
                            require(weights[w.row]!=nullptr,"Missing GPU validation weights");
                            std::copy_n(weights[w.row],base,part.weights.data()+k*base);
                            if(full_batch)std::copy_n(plan->rows[w.row].target+w.start,plan->frames,
                                                    part.targets.data()+k*plan->frames);
                        }
                    }
                    if(part.starts.empty()){
                        part.inputs.resize(capacity*in_len,0.f);
                        for(size_t k=0;k<valid;++k){
                            const auto& w=windows[offset+k];const auto& r=plan->rows[w.row];
                            std::copy_n(r.input+w.start,w.frames+plan->context,part.inputs.data()+k*in_len);
                        }
                    }
                    parts.push_back(std::move(part));offset+=capacity;
                }
                auto dispatch=[&](Part& p){
                    const int rc=prediction?pnam_gpu_predict(p.e,p.slot,p.weights.data(),
                        p.starts.empty()?p.inputs.data():nullptr,p.starts.empty()?nullptr:p.starts.data(),p.output.data()):
                        pnam_gpu_forward_per_window(p.e,p.slot,p.weights.data(),p.inputs.data(),
                            full_batch?p.targets.data():nullptr,p.output.data(),full_batch?p.mse.data():nullptr);
                    if(rc!=PNAM_OK)throw std::runtime_error(pnam_last_error());
                };
                if(parts.size()==1)dispatch(parts[0]);
                else{
                    std::vector<std::future<void>> tasks;
                    for(auto& p:parts)tasks.emplace_back(std::async(std::launch::async,[&dispatch,p=&p]{dispatch(*p);}));
                    for(auto& task:tasks)task.get();
                }
                std::vector<float> filtered(tail?plan->frames:0);
                for(auto& p:parts)for(size_t k=0;k<p.valid;++k){
                    const auto& w=windows[p.offset+k];const auto& row=plan->rows[w.row];
                    double value;
                    if(full_batch)value=p.mse[k*2]*double(plan->frames);
                    else{
                        const float* pred=p.output.data()+k*raw_frames;
                        if(tail){
                            const float* coeff=weights[w.row]+p.base;
                            if(fft_ir){
                                if(!fir)fir.reset(pnam_fir_fft_create(plan->frames,size_t(taps)));
                                if(!fir||pnam_fir_fft_forward(fir.get(),pred,coeff,filtered.data())!=PNAM_OK)
                                    throw std::runtime_error("Native GPU validation FIR failed");
                            }else cpugrad::DirectFirForward(pred,coeff,tail,plan->frames,filtered.data());
                            pred=filtered.data();
                        }
                        value=pnam::training_validation::squared_error(pred,row.target+w.start,w.frames,prediction!=0);
                    }
                    errors[2*(start+p.offset+k)+side]=value;
                }
            }
        };
        // Shared packed handles must never be called concurrently. Dedicated
        // prediction retains its original Lite-then-Full side ordering.
        if(mask==3&&!prediction&&!shared){
            auto full_task=std::async(std::launch::async,[&]{run_side(1,0,count);});
            run_side(0,0,count);full_task.get();
        }else if(prediction){
            for(size_t start=0;start<count;start+=batch)
                for(int side=0;side<2;++side)if(mask&(1<<side))run_side(side,start,std::min(count,start+batch));
        }else{
            for(int side=1;side>=0;--side)if(mask&(1<<side))run_side(side,0,count);
        }
        if(mask!=3)for(size_t k=0;k<count;++k)
            errors[2*k+(mask==1?1:0)]=errors[2*k+(mask==1?0:1)];
        return PNAM_OK;
    });
#else
    (void)plan;(void)first;(void)count;(void)engines;(void)slots;(void)partitions;(void)lite;(void)full;
    (void)mask;(void)prediction;(void)resident_bases;(void)resident_samples;(void)taps;(void)fft_ir;(void)errors;
    return fail("built without gpugrad/Vulkan");
#endif
}

PNAM_PUBLIC int pnam_gpu_validation_run_v1(PnamValidationPlan* plan,size_t limit,
    PnamGpuEngine* const* engines,const int* slots,size_t partitions,const float* const* lite,
    const float* const* full,int mask,int prediction,const int64_t* resident_bases,
    size_t resident_samples,int taps,int fft_ir,PnamValidationEventV1 event,void* user,int* finished,double* mean){
    if(finished)*finished=0;
    return guard([&]{
        require(plan&&(prediction==0||prediction==1),"Invalid GPU validation split");
        return pnam::training_validation::run(*plan,limit,prediction!=0,
            [&](size_t first,size_t count,double* errors){
                return pnam_gpu_validation_v1(plan,first,count,engines,slots,partitions,lite,full,
                    mask,prediction,resident_bases,resident_samples,taps,fft_ir,errors);
            },
            [&](int type,size_t index,size_t total,const double* score){
                return event?event(type,index,total,score,user):0;
            },finished,mean);
    });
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
struct PnamFirFft : cpugrad::pnam::FftTrainableFir {
    using FftTrainableFir::FftTrainableFir;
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

using PnamTrainingGroup = cpugrad::pnam::TrainingParameterGroup;

struct HostTrainingPolicy {
    std::vector<float*> shadows;
    std::vector<size_t> groups;
    size_t* updates=nullptr;
    double* typical=nullptr;
    size_t* seen=nullptr;
    double decay=0.;
};
struct PnamHostParametric {
    HostTrainingPolicy policy;
    std::vector<float> mixedLevels;
    bool gradientsOnly=false;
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
        if((exceptional || p->gradientsOnly) && p->residentOptimizer)p->leaveResident();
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
        if(p->gradientsOnly)return PNAM_OK;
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
struct PnamCheckpointReader {
    pnam::checkpoint::Reader impl;
    explicit PnamCheckpointReader(const char* path):impl(path){}
};
PNAM_PUBLIC int pnam_checkpoint_write_v1(const char* path,const PnamCheckpointEntryV1* entries,size_t count) {
    return guard([&] {pnam::checkpoint::write_archive(path,entries,count);return PNAM_OK;});
}
PNAM_PUBLIC PnamCheckpointReader* pnam_checkpoint_open_v1(const char* path) {
    PnamCheckpointReader* result=nullptr;
    guard([&] {result=new PnamCheckpointReader(path);return PNAM_OK;});
    return result;
}
PNAM_PUBLIC void pnam_checkpoint_close_v1(PnamCheckpointReader* reader) {delete reader;}
PNAM_PUBLIC size_t pnam_checkpoint_count_v1(const PnamCheckpointReader* reader) {
    return reader?reader->impl.count():0;
}
PNAM_PUBLIC int pnam_checkpoint_info_v1(const PnamCheckpointReader* reader,size_t index,PnamCheckpointEntryV1* entry) {
    return guard([&] {
        require(reader&&entry,"Missing checkpoint reader or entry");
        const auto& m=reader->impl.entry(index);
        *entry={m.name.c_str(),m.dtype.c_str(),m.shape.data(),m.shape.size(),int(m.fortran),nullptr,size_t(m.size)};
        return PNAM_OK;
    });
}
PNAM_PUBLIC int pnam_checkpoint_read_v1(PnamCheckpointReader* reader,size_t index,void* data,size_t bytes) {
    return guard([&] {require(reader,"Missing checkpoint reader");reader->impl.read_field(index,data,bytes);return PNAM_OK;});
}

PNAM_PUBLIC int pnam_checkpoint_write_atomic_v1(const char* path,const PnamCheckpointEntryV1* entries,size_t count) {
    return guard([&] {pnam::checkpoint::write_atomic(path,entries,count);return PNAM_OK;});
}
PNAM_PUBLIC int pnam_checkpoint_replace_field_v1(const char* path,const PnamCheckpointEntryV1* entry) {
    return guard([&] {require(entry,"Missing replacement checkpoint field");pnam::checkpoint::replace_field(path,*entry);return PNAM_OK;});
}
PNAM_PUBLIC int pnam_training_checkpoint_write_v1(const char* path,
    const PnamTrainingCheckpointClocksV1* clocks,const PnamTrainingCheckpointBlockV1* blocks,
    size_t count,const PnamCheckpointEntryV1* metadata,size_t metadata_count,int initial) {
    return guard([&] {
        require(clocks&&(initial==0||initial==1),"Invalid training checkpoint clocks");
        pnam::checkpoint::write_training(path,*clocks,blocks,count,metadata,metadata_count,initial!=0);return PNAM_OK;
    });
}
PNAM_PUBLIC int pnam_training_checkpoint_clocks_v1(PnamCheckpointReader* reader,PnamTrainingCheckpointClocksV1* clocks) {
    return guard([&] {require(reader&&clocks,"Missing checkpoint clocks destination");
        *clocks=pnam::checkpoint::read_clocks(reader->impl);return PNAM_OK;});
}
PNAM_PUBLIC int pnam_training_checkpoint_restore_v1(PnamCheckpointReader* reader,
    const PnamTrainingCheckpointBlockV1* blocks,size_t count) {
    return guard([&] {require(reader,"Missing checkpoint reader");
        pnam::checkpoint::restore_training(reader->impl,blocks,count);return PNAM_OK;});
}
PNAM_PUBLIC int pnam_training_checkpoint_inactive_v1(PnamCheckpointReader* reader,uint64_t step,int64_t* clocks,size_t count) {
    return guard([&] {require(reader,"Missing checkpoint reader");
        pnam::checkpoint::inactive(reader->impl,step,clocks,count);return PNAM_OK;});
}
PNAM_PUBLIC int pnam_training_checkpoint_guard_v1(PnamCheckpointReader* reader,double* typical,uint64_t* seen,size_t count) {
    return guard([&] {require(reader,"Missing checkpoint reader");
        pnam::checkpoint::guard_state(reader->impl,typical,seen,count);return PNAM_OK;});
}

struct PnamTrainingSession : pnam::training_session::Session {
    using Session::Session;
};
PNAM_PUBLIC PnamTrainingSession* pnam_training_session_create_v1(uint64_t epoch,uint64_t step,uint64_t schedule,int modern) {
    PnamTrainingSession* result=nullptr;
    guard([&] {require(modern==0||modern==1,"Invalid training clock policy");
        result=new PnamTrainingSession(epoch,step,schedule,modern!=0);return PNAM_OK;});
    return result;
}
PNAM_PUBLIC void pnam_training_session_destroy_v1(PnamTrainingSession* s) {delete s;}
PNAM_PUBLIC int pnam_training_session_begin_v1(PnamTrainingSession* s,uint64_t epoch,uint64_t batches) {
    return guard([&] {require(s!=nullptr,"Missing training session");s->begin(epoch,batches);return PNAM_OK;});
}
PNAM_PUBLIC int pnam_training_session_progress_v1(PnamTrainingSession* s,uint64_t done,uint64_t count,uint64_t rejected,PnamTrainingSessionClocksV1* clocks) {
    return guard([&] {require(s&&clocks,"Missing training session or clocks");s->progress(done,count,rejected);*clocks=s->live;return PNAM_OK;});
}
PNAM_PUBLIC int pnam_training_session_finish_v1(PnamTrainingSession* s,PnamTrainingSessionClocksV1* clocks) {
    return guard([&] {require(s&&clocks,"Missing training session or clocks");s->finish();*clocks=s->live;return PNAM_OK;});
}
PNAM_PUBLIC int pnam_training_session_commit_v1(PnamTrainingSession* s,uint64_t epoch,uint64_t step,uint64_t schedule) {
    return guard([&] {require(s!=nullptr,"Missing training session");s->commit(epoch,step,schedule);return PNAM_OK;});
}
PNAM_PUBLIC int pnam_training_selection_v1(const PnamTrainingCandidateV1* items,size_t count,int method,double alpha,int append,size_t* indices,size_t* retained) {
    return guard([&] {require(indices&&retained&&(append==0||append==1),"Invalid checkpoint selection destination");
        const auto result=pnam::training_session::selection(items,count,method,alpha,append!=0);
        std::copy(result.begin(),result.end(),indices);*retained=result.size();return PNAM_OK;});
}

struct PnamTrainingTelemetry : pnam::training_telemetry::Telemetry {using Telemetry::Telemetry;};
PNAM_PUBLIC PnamTrainingTelemetry* pnam_training_telemetry_create_v1(uint64_t batches,double seconds,
    const double* validations,size_t nv,const PnamTrainingHistoryRowV1* rows,size_t nr) {
    PnamTrainingTelemetry* result=nullptr;
    guard([&] {result=new PnamTrainingTelemetry(batches,seconds,validations,nv,rows,nr);return PNAM_OK;});return result;
}
PNAM_PUBLIC void pnam_training_telemetry_destroy_v1(PnamTrainingTelemetry* t) {delete t;}
PNAM_PUBLIC int pnam_training_telemetry_record_v1(PnamTrainingTelemetry* t,uint64_t count,double seconds) {
    return guard([&] {require(t!=nullptr,"Missing telemetry");t->record(count,seconds);return PNAM_OK;});
}
PNAM_PUBLIC int pnam_training_telemetry_validation_v1(PnamTrainingTelemetry* t,double seconds) {
    return guard([&] {require(t!=nullptr,"Missing telemetry");t->record_validation(seconds);return PNAM_OK;});
}
PNAM_PUBLIC int pnam_training_telemetry_timing_v1(const PnamTrainingTelemetry* t,uint64_t remaining,uint64_t passes,PnamTrainingTimingV1* out) {
    return guard([&] {require(t&&out,"Missing timing destination");*out=t->timing(remaining,passes);return PNAM_OK;});
}
PNAM_PUBLIC size_t pnam_training_telemetry_validation_count_v1(const PnamTrainingTelemetry* t) {return t?t->validation.size():0;}
PNAM_PUBLIC int pnam_training_telemetry_validations_v1(const PnamTrainingTelemetry* t,double* out,size_t n) {
    return guard([&] {require(t&&n==t->validation.size()&&(!n||out),"Invalid validation destination");if(n)std::copy(t->validation.begin(),t->validation.end(),out);return PNAM_OK;});
}
PNAM_PUBLIC int pnam_training_telemetry_append_v1(PnamTrainingTelemetry* t,uint64_t epoch,double full,double lite,double tf,double tl) {
    return guard([&] {require(t!=nullptr,"Missing telemetry");t->append(epoch,full,lite,tf,tl);return PNAM_OK;});
}
PNAM_PUBLIC int pnam_training_telemetry_late_v1(PnamTrainingTelemetry* t,int side,uint64_t epoch,double value,int* changed) {
    return guard([&] {require(t&&changed,"Missing telemetry destination");*changed=int(t->late(side,epoch,value));return PNAM_OK;});
}
PNAM_PUBLIC size_t pnam_training_telemetry_history_count_v1(const PnamTrainingTelemetry* t) {return t?t->history.size():0;}
PNAM_PUBLIC int pnam_training_telemetry_history_v1(const PnamTrainingTelemetry* t,PnamTrainingHistoryRowV1* out,size_t n,double* best_train) {
    return guard([&] {require(t&&best_train&&n==t->history.size()&&(!n||out),"Invalid history destination");if(n)std::copy(t->history.begin(),t->history.end(),out);*best_train=t->best();return PNAM_OK;});
}
PNAM_PUBLIC int pnam_training_telemetry_due_v1(uint64_t every,uint64_t epoch,uint64_t last,int method,int* due) {
    return guard([&] {require(due,"Missing evaluation cadence destination");*due=int(pnam::training_telemetry::due(every,epoch,last,method));return PNAM_OK;});
}

PNAM_PUBLIC int pnam_training_file_write_v1(const char* path,const char* data,size_t bytes) {
    return guard([&] {pnam::training_files::write(path,data,bytes);return PNAM_OK;});
}
PNAM_PUBLIC int pnam_training_file_candidate_v1(const char* directory,uint64_t epoch,const char* data,size_t bytes) {
    return guard([&] {pnam::training_files::save_candidate(directory,epoch,data,bytes);return PNAM_OK;});
}
PNAM_PUBLIC int pnam_training_file_publish_v1(const char* directory,const char* destination,uint64_t full,uint64_t lite) {
    return guard([&] {pnam::training_files::publish(directory,destination,full,lite);return PNAM_OK;});
}
PNAM_PUBLIC int pnam_training_file_prune_v1(const char* directory,const uint64_t* retained,size_t count) {
    return guard([&] {pnam::training_files::prune(directory,retained,count);return PNAM_OK;});
}
PNAM_PUBLIC int pnam_training_file_late_v1(const char* directory,uint64_t epoch,int side,double value) {
    return guard([&] {pnam::training_files::late_train(directory,epoch,side,value);return PNAM_OK;});
}

PNAM_PUBLIC PnamTrainingProgress* pnam_training_progress_create_v1(const char* path,const char* initial,double origin) {
    PnamTrainingProgress* result=nullptr;
    guard([&]{result=pnam::training_progress::create(path,initial,origin);return PNAM_OK;});return result;
}
PNAM_PUBLIC void pnam_training_progress_destroy_v1(PnamTrainingProgress* p){pnam::training_progress::destroy(p);}
PNAM_PUBLIC int pnam_training_progress_start_v1(PnamTrainingProgress* p){return guard([&]{pnam::training_progress::start(p);return PNAM_OK;});}
PNAM_PUBLIC int pnam_training_progress_update_v1(PnamTrainingProgress* p,const char* changes){return guard([&]{pnam::training_progress::update(p,changes);return PNAM_OK;});}
PNAM_PUBLIC int pnam_training_progress_get_v1(PnamTrainingProgress* p,const char* key,const char** out){return guard([&]{require(out,"Missing progress destination");*out=pnam::training_progress::get(p,key);return PNAM_OK;});}
PNAM_PUBLIC int pnam_training_progress_warning_v1(PnamTrainingProgress* p,const char** out){return guard([&]{require(out,"Missing progress warning destination");*out=pnam::training_progress::warning(p);return PNAM_OK;});}
PNAM_PUBLIC int pnam_training_progress_stop_v1(PnamTrainingProgress* p,int flush){return guard([&]{require(flush==0||flush==1,"Invalid progress flush flag");pnam::training_progress::stop(p,flush!=0);return PNAM_OK;});}

PNAM_PUBLIC PnamTrainingControl* pnam_training_control_create_v1(const char* job,int static_members) {
    PnamTrainingControl* result=nullptr;
    guard([&] {require(static_members==0||static_members==1,"Invalid training member mode");result=pnam::training_control::create(job,static_members!=0);return PNAM_OK;});return result;
}
PNAM_PUBLIC void pnam_training_control_destroy_v1(PnamTrainingControl* c){pnam::training_control::destroy(c);}
PNAM_PUBLIC int pnam_training_control_decide_v1(PnamTrainingControl* c,const PnamTrainingSession* s,uint64_t member,int stage,uint64_t limit,const char* command_json,const char* holds_json,PnamTrainingControlDecisionV1* out) {
    return guard([&] {require(out&&(stage==0||stage==3||s),"Missing training control decision or session");
        *out=pnam::training_control::decide(c,member,stage,s&&s->waiting,s?s->live.epoch:0,limit,command_json,holds_json);return PNAM_OK;});
}
PNAM_PUBLIC int pnam_training_control_epoch_target_v1(PnamTrainingControl* c,uint64_t fallback,uint64_t* target) {
    return guard([&] {require(target,"Missing epoch target destination");*target=pnam::training_control::epoch_target(c,fallback);return PNAM_OK;});
}
PNAM_PUBLIC int pnam_training_control_export_request_v1(PnamTrainingControl* c,const char** path) {
    return guard([&] {require(path,"Missing export request destination");*path=pnam::training_control::export_request(c);return PNAM_OK;});
}
PNAM_PUBLIC int pnam_training_control_export_result_v1(PnamTrainingControl* c,int ok,const char* error) {
    return guard([&] {require(ok==0||ok==1,"Invalid export result status");pnam::training_control::export_result(c,ok!=0,error);return PNAM_OK;});
}

PNAM_PUBLIC int pnam_training_rates_v1(int kind,double base,double factor,uint64_t stride,
    uint64_t epoch,uint64_t first_update,uint64_t epochs,uint64_t steps,double warmup,
    double* out,size_t count) {
    return guard([&] {pnam::training_state::rates(kind,base,factor,stride,epoch,
        first_update,epochs,steps,warmup,out,count);return PNAM_OK;});
}
PNAM_PUBLIC int pnam_training_validate_weights_v1(const float* weights,size_t count) {
    return guard([&] {pnam::training_state::validate_weights(weights,count);return PNAM_OK;});
}
PNAM_PUBLIC int pnam_training_validate_adam_v1(const float* weights,const float* first,
    const float* second,size_t count) {
    return guard([&] {pnam::training_state::validate_adam(weights,first,second,count);return PNAM_OK;});
}
PNAM_PUBLIC int pnam_training_average_v1(float* average,const float* weights,size_t count,double rate) {
    return guard([&] {pnam::training_state::average(average,weights,count,rate);return PNAM_OK;});
}



PNAM_PUBLIC PnamTrainingModelLayout* pnam_training_model_layout_create_v1(const char* template_json) {
    PnamTrainingModelLayout* result=nullptr;
    guard([&]{result=pnam::training_model_layout::create(template_json);return PNAM_OK;});return result;
}
PNAM_PUBLIC PnamTrainingModelLayout* pnam_training_model_layout_clone_v1(const PnamTrainingModelLayout* p) {
    PnamTrainingModelLayout* result=nullptr;
    guard([&]{result=pnam::training_model_layout::clone(p);return PNAM_OK;});return result;
}
PNAM_PUBLIC void pnam_training_model_layout_destroy_v1(PnamTrainingModelLayout* p){pnam::training_model_layout::destroy(p);}
PNAM_PUBLIC int pnam_training_model_layout_info_v1(PnamTrainingModelLayout* p,const char** out) {
    return guard([&]{require(out,"Missing model layout info destination");*out=pnam::training_model_layout::info(p);return PNAM_OK;});
}
PNAM_PUBLIC int pnam_training_model_layout_export_v1(PnamTrainingModelLayout* p,const char** out) {
    return guard([&]{require(out,"Missing model export destination");*out=pnam::training_model_layout::export_model(p);return PNAM_OK;});
}
PNAM_PUBLIC int pnam_training_model_layout_storage_v1(PnamTrainingModelLayout* p,size_t side,float** data,size_t* count) {
    return guard([&]{require(data,"Missing model layout storage destination");*data=pnam::training_model_layout::storage(p,side,count);return PNAM_OK;});
}

struct PnamTrainingBuffers : pnam::training_buffers::Buffers {
    using Buffers::Buffers;
};
PNAM_PUBLIC PnamTrainingBuffers* pnam_training_buffers_create_v1(const float* const* weights,const size_t* sizes,size_t count,int mode,uint64_t epochs,int step_ema) {
    PnamTrainingBuffers* result=nullptr;
    guard([&]{require(step_ema==0||step_ema==1,"Invalid step EMA flag");
        result=new PnamTrainingBuffers(weights,sizes,count,mode,epochs,step_ema!=0);return PNAM_OK;});return result;
}
PNAM_PUBLIC void pnam_training_buffers_destroy_v1(PnamTrainingBuffers* b){delete b;}
PNAM_PUBLIC int pnam_training_buffers_slot_v1(PnamTrainingBuffers* b,size_t index,int kind,float** out) {
    return guard([&]{require(b&&out,"Missing training buffer slot");*out=b->slot(index,kind);return PNAM_OK;});
}
PNAM_PUBLIC int pnam_training_buffers_info_v1(PnamTrainingBuffers* b,size_t** clock,uint64_t* start,int* initialized) {
    return guard([&]{require(b&&clock&&start&&initialized,"Missing training buffer info");*clock=&b->count;*start=b->start;*initialized=int(b->initialized);return PNAM_OK;});
}
PNAM_PUBLIC int pnam_training_buffers_restore_v1(PnamTrainingBuffers* b,uint64_t count,uint64_t limit) {
    return guard([&]{require(b!=nullptr,"Missing training buffers");b->restore(count,limit);return PNAM_OK;});
}
PNAM_PUBLIC int pnam_training_buffers_initialize_step_v1(PnamTrainingBuffers* b) {
    return guard([&]{require(b!=nullptr,"Missing training buffers");b->initialize_step();return PNAM_OK;});
}
PNAM_PUBLIC int pnam_training_buffers_update_v1(PnamTrainingBuffers* b,uint64_t epoch) {
    return guard([&]{require(b!=nullptr,"Missing training buffers");b->update(epoch);return PNAM_OK;});
}

PNAM_PUBLIC int pnam_training_buffers_policy_configure_v1(PnamTrainingBuffers* b,
    const size_t* groups,size_t tensors,unsigned mask,int restrict_groups,size_t inactive_count,
    const size_t* counts,const size_t* spans,size_t span_count,int guard_enabled) {
    return guard([&]{require(b&&(restrict_groups==0||restrict_groups==1)&&(guard_enabled==0||guard_enabled==1),
        "Invalid optimizer policy flags");
        b->configure_policy(groups,tensors,mask,restrict_groups!=0,inactive_count,counts,spans,span_count,guard_enabled!=0);
        return PNAM_OK;});
}
PNAM_PUBLIC int pnam_training_buffers_policy_state_v1(PnamTrainingBuffers* b,
    int64_t** inactive,size_t* inactive_count,double** typical,size_t** seen,
    const size_t** views,size_t* view_count,int* masked) {
    return guard([&]{require(b&&b->policy_initialized&&inactive&&inactive_count&&typical&&seen&&views&&view_count&&masked,
        "Missing optimizer policy state");
        *inactive=b->inactive_steps.empty()?nullptr:b->inactive_steps.data();
        *inactive_count=b->inactive_steps.size();
        *typical=b->guard_enabled?b->guard_typical.data():nullptr;
        *seen=b->guard_enabled?b->guard_seen.data():nullptr;
        *views=b->views.empty()?nullptr:b->views.data();*view_count=b->views.size()/3;
        *masked=int(b->masked);return PNAM_OK;});
}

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
    HostTrainingPolicy policy;
    std::vector<float> mixedLevels;
    bool gradientsOnly=false;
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
        if(p->gradientsOnly)return PNAM_OK;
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
#ifndef PNAM_CPUGRAD_NO_GRAPH
struct MixedCaptureRow {
    size_t capture, start, count;
    PnamHyper::Row hyper[2];
    PnamFilm::Row film;
    std::vector<float> weights[2], gradients[2];
};
static std::vector<MixedCaptureRow> mixedRows(const size_t* captures,size_t count){
    std::vector<MixedCaptureRow> rows;
    for(size_t start=0;start<count;){
        size_t end=start+1;
        while(end<count && captures[end]==captures[start])++end;
        MixedCaptureRow row;row.capture=captures[start];row.start=start;row.count=end-start;
        rows.push_back(std::move(row));start=end;
    }
    return rows;
}
struct MixedLoss {
    size_t count,frames;
    std::vector<float> target,coeff,spectralCoeff,level;
    bool spectral=false;
    template<class Session> MixedLoss(Session* p, const std::vector<MixedCaptureRow>& rows,
            const uint32_t* positions,size_t n,size_t frames_):count(n),frames(frames_),
            target(n*frames),coeff(n*PNAM_COEFFS),spectralCoeff(n*PNAM_COEFFS,0.f),level(n,1.f){
        for(const auto& row:rows){
            const auto& c=p->captures.at(row.capture);
            require(c.valid,"invalid mixed capture");
            const float* t;
            if constexpr(std::is_same_v<Session,PnamHostCpu>) t=c.target;
#ifndef PNAM_CPUGRAD_NO_GPU
            else t=c.hostTarget?c.hostTarget:c.fallbackTarget;
#endif
            require(t,"missing native mixed target");
            for(size_t j=0;j<row.count;++j){
                const size_t w=row.start+j;
                require(positions[w]<=c.maxStart,"mixed window outside capture");
                std::copy_n(t+positions[w],frames,target.data()+w*frames);
            }
            auto* co=coeff.data()+row.start*PNAM_COEFFS;
            native_batch_coefficients(c.baseCoeffs.data(),co,row.count,size_t(p->batch),frames,
                c.dynamicLoss,c.floorDbfs,c.levelWeight,t,positions+row.start);
            for(size_t j=0;j<row.count;++j){
                const size_t w=row.start+j;
                auto* wave=coeff.data()+w*PNAM_COEFFS;
                auto* spec=spectralCoeff.data()+w*PNAM_COEFFS;
                level[w]=p->mixedLevels.at(row.capture);
                spec[3]=wave[3];spec[6]=wave[6];
                spectral=spectral || wave[3]!=0.f;
                wave[3]=0.f;
                wave[6]*=float(row.count)/float(count);
            }
        }
    }
    int gradient(PnamCpuPool* pool,const float* pred,PnamSpectral* const* states,bool convergence,float* grad){
        int rc=pnam_cpu_pool_loss(pool,pred,target.data(),coeff.data(),count,frames,nullptr,convergence,grad);
        if(rc!=PNAM_OK || !spectral)return rc;
        std::vector<float> x(count*frames),y(count*frames),g(count*frames);
        for(size_t w=0;w<count;++w)for(size_t j=0;j<frames;++j){
            const auto k=w*frames+j;x[k]=pred[k]*level[w];y[k]=target[k]*level[w];
        }
        rc=pnam_cpu_pool_loss(pool,x.data(),y.data(),spectralCoeff.data(),count,frames,states,convergence,g.data());
        if(rc!=PNAM_OK)return rc;
        for(size_t w=0;w<count;++w)for(size_t j=0;j<frames;++j)
            grad[w*frames+j]+=level[w]*g[w*frames+j];
        return PNAM_OK;
    }
};
template<class Session> static void mixedCondition(Session* p,std::vector<MixedCaptureRow>& rows,unsigned mask,bool film){
    for(int s=0;s<2;++s)if(film?s==0:bool(mask&(1u<<s)))p->groups[s].gather();
    for(auto& row:rows){
        for(int s=0;s<2;++s)if(mask&(1u<<s)){
            row.weights[s].resize(p->gradients[s].size());
            row.gradients[s].resize(p->gradients[s].size());
        }
        const auto& c=p->captures.at(row.capture);
        if(film)p->film->forwardRow(p->groups[0].data(),c.controls.data(),row.film,
            row.weights[0].empty()?nullptr:row.weights[0].data(),row.weights[1].empty()?nullptr:row.weights[1].data());
        else for(int s=0;s<2;++s)if(mask&(1u<<s)){
            if(p->hyper[s])p->hyper[s]->forwardRow(p->groups[s].data(),c.controls.data(),row.hyper[s],row.weights[s].data());
            else std::copy_n(p->groups[s].data(),row.weights[s].size(),row.weights[s].data());
        }
    }
}
template<class Session> static void mixedConditionBackward(Session* p,std::vector<MixedCaptureRow>& rows,
        unsigned mask,bool film,cpugrad::pnam::GradientAccumulator& acc){
    for(auto& row:rows){
        for(auto& group:p->groups)if(group.bound)std::fill(group.gradient.begin(),group.gradient.end(),0.f);
        if(film)p->film->backwardRow(p->groups[0].data(),row.film,
            row.gradients[0].empty()?nullptr:row.gradients[0].data(),
            row.gradients[1].empty()?nullptr:row.gradients[1].data(),p->groups[0].gradient.data());
        else for(int s=0;s<2;++s)if(p->groups[s].bound){
            if(mask&(1u<<s)){
                if(p->hyper[s])p->hyper[s]->backwardRow(p->groups[s].data(),row.hyper[s],row.gradients[s].data(),p->groups[s].gradient.data());
                else std::copy(row.gradients[s].begin(),row.gradients[s].end(),p->groups[s].gradient.begin());
            }else std::fill(p->groups[s].gradient.begin(),p->groups[s].gradient.end(),0.f);
        }
        acc.add(p->gradPtrs,1.f);
    }
}
static int mixedWhole(PnamHostCpu* p,const size_t* captures,const uint32_t* positions,size_t count,
        cpugrad::pnam::GradientAccumulator& acc){
    auto rows=mixedRows(captures,count);
    MixedLoss loss(p,rows,positions,count,p->frames);
    mixedCondition(p,rows,p->mask,p->mode==2);
    const size_t frames=p->frames;
    if(loss.spectral)p->ensureSpectral(count);
    std::vector<PnamA2Kernel*> kernels;
    std::vector<const float*> weights,inputs,errors;
    std::vector<float*> outputs,grads;
    std::vector<std::vector<float>> prediction(2),error(2),gradRows(2);
    for(int s:{1,0})if(p->mask&(1u<<s)){
        prediction[s].resize(count*frames);error[s].resize(count*frames);
        gradRows[s].resize(count*p->acousticCount(s));
        for(auto& row:rows)for(size_t j=0;j<row.count;++j){
            const size_t w=row.start+j;
            kernels.push_back(p->kernel(s,1,w));
            weights.push_back(row.weights[s].data());
            inputs.push_back(p->captures[row.capture].input+positions[w]);
            outputs.push_back(prediction[s].data()+w*frames);
            errors.push_back(error[s].data()+w*frames);
            grads.push_back(gradRows[s].data()+w*p->acousticCount(s));
        }
    }
    int rc=pnam_cpu_pool_run(p->pool.get(),kernels.data(),weights.data(),inputs.data(),outputs.data(),kernels.size(),0);
    if(rc!=PNAM_OK)return rc;
    for(int s:{1,0})if(p->mask&(1u<<s)){
        rc=loss.gradient(p->pool.get(),prediction[s].data(),loss.spectral?p->spectralPtrs.data():nullptr,p->convergence,error[s].data());
        if(rc!=PNAM_OK)return rc;
    }
    rc=pnam_cpu_pool_run(p->pool.get(),kernels.data(),nullptr,errors.data(),grads.data(),kernels.size(),1);
    if(rc!=PNAM_OK)return rc;
    for(int s:{1,0})if(p->mask&(1u<<s))for(auto& row:rows)
        for(size_t w=row.start;w<row.start+row.count;++w)
            for(size_t j=0;j<row.gradients[s].size();++j)
                row.gradients[s][j]+=gradRows[s][w*row.gradients[s].size()+j];
    mixedConditionBackward(p,rows,p->mask,p->mode==2,acc);
    return PNAM_OK;
}
#ifndef PNAM_CPUGRAD_NO_GPU
static int mixedWhole(PnamHostParametric* p,const size_t* captures,const uint32_t* positions,size_t count,
        cpugrad::pnam::GradientAccumulator& acc){
    auto rows=mixedRows(captures,count);
    MixedLoss loss(p,rows,positions,count,p->frames);
    mixedCondition(p,rows,p->mask,bool(p->film));
    if(!p->irPool)p->irPool.reset(pnam_cpu_pool_create(size_t(p->batchWorkers)));
    require(bool(p->irPool),"native mixed loss pool");
    if(loss.spectral)while(p->irSpectral.size()<count){
        auto* state=mrstft_create_floor(int(p->frames),0,p->batchFloor);
        require(state,"native mixed spectral state");
        p->irSpectral.emplace_back(state,mrstft_destroy);
        require(!p->batchResidual || mrstft_enable_residual(state)==PNAM_OK,"native mixed residual state");
        p->irSpectralPtrs.push_back(state);
    }
    const size_t frames=p->frames,in=frames+PNAM_RECEPTIVE_FIELD;
    std::vector<float> input(count*in);
    for(const auto& row:rows){
        const auto& c=p->captures[row.capture];
        const float* x=c.hostInput?c.hostInput:c.fallbackInput;
        require(x,"missing native mixed input");
        for(size_t w=row.start;w<row.start+row.count;++w)
            std::copy_n(x+positions[w],in,input.data()+w*in);
    }
    for(int s:{1,0})if(p->mask&(1u<<s)){
        const size_t n=p->gradients[s].size();
        std::vector<float> weights(count*n),prediction(count*frames),error(count*frames),gradient(count*n);
        for(const auto& row:rows)for(size_t w=row.start;w<row.start+row.count;++w)
            std::copy_n(row.weights[s].data(),n,weights.data()+w*n);
        struct Run{PnamGpuEngine* engine;int slot;size_t offset,valid,capacity;GpuSideBase* graph;
            std::vector<float> x,w,y,d,g;};
        std::vector<Run> runs;
        const auto add=[&](PnamGpuEngine* engine,int slot,size_t offset,size_t capacity){
            if(offset>=count)return;
            Run r{engine,slot,offset,std::min(capacity,count-offset),capacity,windowSideAt(engine,slot)};
            r.x.resize(capacity*in);r.w.resize(capacity*n);r.y.resize(capacity*frames);
            r.d.resize(capacity*frames);r.g.resize(capacity*n);
            std::copy_n(input.data()+offset*in,r.valid*in,r.x.data());
            std::copy_n(weights.data()+offset*n,r.valid*n,r.w.data());
            runs.push_back(std::move(r));
        };
        if(p->split){for(auto& part:p->parts)if(part.side==s)add(part.engine,part.nativeSide,part.offset,part.batch);}
        else {auto* e=p->conditionerEngine(s);add(e,e->packed?s:0,0,p->batch);}
        require(!runs.empty(),"native mixed GPU partition");
        for(auto& r:runs){
            if(r.graph)r.graph->forward(r.w.data(),r.x.data(),r.y.data());
            else {auto& one=singleSideAt(r.engine,r.slot);
                for(size_t w=0;w<r.valid;++w)one.forward(r.w.data()+w*n,r.x.data()+w*in,r.y.data()+w*frames);}
            std::copy_n(r.y.data(),r.valid*frames,prediction.data()+r.offset*frames);
        }
        int rc;
        if(loss.spectral && !p->hostIr && runs.size()==1 && runs[0].graph && runs[0].capacity==count){
            // The MRSTFT sees normalized audio for every window together.
            // Apply capture weights and normalization's adjoint afterwards.
            rc=pnam_cpu_pool_loss(p->irPool.get(),prediction.data(),loss.target.data(),loss.coeff.data(),
                    count,frames,nullptr,p->convergence,error.data());
            if(rc!=PNAM_OK)return rc;
            std::vector<float> x(count*frames),y(count*frames),g(count*frames);
            for(size_t w=0;w<count;++w)for(size_t j=0;j<frames;++j){
                const size_t k=w*frames+j;x[k]=prediction[k]*loss.level[w];y[k]=loss.target[k]*loss.level[w];
            }
            runs[0].graph->mixedSpectral(runs[0].x.data(),x.data(),y.data(),g.data());
            for(size_t w=0;w<count;++w){
                const auto* co=loss.spectralCoeff.data()+w*PNAM_COEFFS;
                const float scale=co[3]*co[6]*loss.level[w];
                for(size_t j=0;j<frames;++j)error[w*frames+j]+=scale*g[w*frames+j];
            }
        }else rc=loss.gradient(p->irPool.get(),prediction.data(),loss.spectral?p->irSpectralPtrs.data():nullptr,p->convergence,error.data());
        if(rc!=PNAM_OK)return rc;
        for(auto& r:runs){
            std::copy_n(error.data()+r.offset*frames,r.valid*frames,r.d.data());
            if(r.graph)r.graph->backwardSaved(r.d.data(),r.g.data());
            else {auto& one=singleSideAt(r.engine,r.slot);
                for(size_t w=0;w<r.valid;++w)one.backward(r.w.data()+w*n,r.x.data()+w*in,r.d.data()+w*frames,r.g.data()+w*n);}
            std::copy_n(r.g.data(),r.valid*n,gradient.data()+r.offset*n);
        }
        for(auto& row:rows)for(size_t w=row.start;w<row.start+row.count;++w)
            for(size_t j=0;j<n;++j)row.gradients[s][j]+=gradient[w*n+j];
    }
    mixedConditionBackward(p,rows,p->mask,bool(p->film),acc);
    return PNAM_OK;
}
#endif
#endif
template<class Session, class Step> static int mixedBatch(Session* p, const size_t* captures,
        const uint32_t* positions, size_t count, size_t step, double audioRate,
        double hyperRate, double decay, double clip, int useClip, int adamw, Step run) {
    require(p && captures && positions && count && count<=size_t(p->batch) && step,
            "invalid mixed native batch");
    cpugrad::pnam::GradientAccumulator accumulator(p->sizes);
    struct Reset {Session* p; ~Reset(){p->gradientsOnly=false;}} reset{p};
    p->gradientsOnly=true;
    // Keep the established capture-local loss and gradient accumulation.
    // The per-window graph/global spectral objective is not equivalent to
    // this recipe and has produced divergent FP16 training. Do not select
    // it implicitly even if an older client supplies mixedLevels.
    // All capture groups contribute to exactly one optimizer update.
    for(size_t start=0;start<count;){
        size_t end=start+1;
        while(end<count && captures[end]==captures[start])++end;
        int rc=run(captures[start],positions+start,end-start);
        if(rc!=PNAM_OK)return rc;
        accumulator.add(p->gradPtrs,float(end-start)/float(count));
        start=end;
    }
    auto& policy=p->policy;
    if(policy.seen){
        if(!cpugrad::pnam::adaptive_clip(accumulator.mutable_pointers(),p->sizes,policy.groups,
                 policy.typical,policy.seen,clip,useClip))return PNAM_ERR_NONFINITE;
        useClip=0;
    }
    const auto gradients=accumulator.pointers();
    for(size_t i=0;i<p->rates.size();++i)p->rates[i]=p->baseRate[i]?audioRate:hyperRate;
    const int rc=pnam_adam_grouped(p->params.data(),gradients.data(),p->moments.data(),p->variances.data(),
        p->sizes.data(),p->rates.data(),p->sizes.size(),step,decay,clip,useClip,p->wide,adamw,1);
    if(rc==PNAM_OK && policy.updates){
        for(size_t i=0;i<p->sizes.size();++i)
            cpugrad::pnam::ema_update(policy.shadows[i],p->params[i],p->sizes[i],policy.decay,*policy.updates);
        ++*policy.updates;
    }
    return rc;
}
template<class Session> static void bindTrainingPolicy(Session* p,
        const size_t* live,const size_t* shadow,const size_t* sizes,const size_t* groups,size_t count,
        size_t stepsPerEpoch,size_t* updates,double* typical,size_t* seen){
    HostTrainingPolicy policy;
    policy.updates=updates;policy.typical=typical;policy.seen=seen;
    policy.decay=cpugrad::pnam::ema_decay(stepsPerEpoch);
    for(size_t i=0;i<p->sizes.size();++i){
        const auto address=reinterpret_cast<uintptr_t>(p->params[i]);
        size_t j=0;
        for(;j<count;++j){
            if(address<live[j] || (address-live[j])%sizeof(float))continue;
            const size_t offset=(address-live[j])/sizeof(float);
            if(offset<=sizes[j] && p->sizes[i]<=sizes[j]-offset){
                require(groups[j]<2,"invalid training policy group");
                policy.groups.push_back(groups[j]);
                if(updates){require(shadow[j],"missing EMA buffer");
                    policy.shadows.push_back(reinterpret_cast<float*>(shadow[j])+offset);}
                break;
            }
        }
        require(j<count,"training policy optimizer view not found");
    }
    p->policy=std::move(policy);
}
extern "C" {
PNAM_PUBLIC int pnam_host_mixed_levels(PnamHostParametric* gpu,PnamHostCpu* cpu,const float* levels,size_t count){
    return guard([&]{
        require(bool(gpu)!=bool(cpu) && levels && count,"invalid mixed capture levels");
        for(size_t i=0;i<count;++i)require(std::isfinite(levels[i]) && levels[i]>0.f,"invalid mixed level");
        auto& dst=gpu?gpu->mixedLevels:cpu->mixedLevels;
        dst.assign(levels,levels+count);return PNAM_OK;
    });
}
PNAM_PUBLIC int pnam_host_training_policy(PnamHostParametric* gpu,PnamHostCpu* cpu,
        const size_t* live,const size_t* shadow,const size_t* sizes,const size_t* groups,size_t count,
        size_t stepsPerEpoch,size_t* updates,double* typical,size_t* seen){
    return guard([&]{
        require(bool(gpu)!=bool(cpu) && live && sizes && groups && count && stepsPerEpoch &&
            (!updates || shadow) && bool(typical)==bool(seen),"invalid training policy");
#if !defined(PNAM_CPUGRAD_NO_GPU) && !defined(PNAM_CPUGRAD_NO_GRAPH)
        if(gpu){bindTrainingPolicy(gpu,live,shadow,sizes,groups,count,stepsPerEpoch,updates,typical,seen);return PNAM_OK;}
#endif
#ifndef PNAM_CPUGRAD_NO_GRAPH
        if(cpu){bindTrainingPolicy(cpu,live,shadow,sizes,groups,count,stepsPerEpoch,updates,typical,seen);return PNAM_OK;}
#endif
        return fail("native training policy unavailable");
    });
}
PNAM_PUBLIC int pnam_host_mixed_step(PnamHostParametric* gpu,PnamHostCpu* cpu,const size_t* captures,
        const uint32_t* positions,size_t count,size_t step,double audioRate,double hyperRate,
        double decay,double clip,int useClip,int adamw){
    return guard([&]()->int{
        require(bool(gpu)!=bool(cpu),"invalid mixed training session");
#if !defined(PNAM_CPUGRAD_NO_GPU) && !defined(PNAM_CPUGRAD_NO_GRAPH)
        if(gpu){
            require(!gpu->residentOptimizer && !gpu->deviceAdam,"mixed batch requires host optimizer");
            return mixedBatch(gpu,captures,positions,count,step,audioRate,hyperRate,decay,clip,useClip,adamw,
                [&](size_t c,const uint32_t* pos,size_t n){return pnam_host_parametric_step(gpu,c,pos,n,step,audioRate,hyperRate,decay,clip,adamw);});
        }
#endif
#ifndef PNAM_CPUGRAD_NO_GRAPH
        if(cpu)return mixedBatch(cpu,captures,positions,count,step,audioRate,hyperRate,decay,clip,useClip,adamw,
            [&](size_t c,const uint32_t* pos,size_t n){return pnam_host_cpu_step(cpu,c,pos,n,step,audioRate,hyperRate,decay,clip,useClip,adamw);});
#endif
        return fail("mixed native training unavailable");
    });
}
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

PNAM_PUBLIC int pnam_training_batch_plan_seeded_v1(const size_t* lengths,size_t captures,
    const uint8_t* synthetic,size_t batch,int drop_last,size_t combinations,
    const uint32_t* entropy,size_t entropy_count,size_t capacity,
    size_t* permutation,size_t* indices,size_t* counts,size_t* total) {
    return guard([&]{
        require(drop_last==0||drop_last==1,"Invalid drop-last policy");
        pnam::training_batch_plan::Random rng(entropy,entropy_count);
        pnam::training_batch_plan::plan(lengths,captures,synthetic,batch,drop_last!=0,combinations,
            rng,capacity,permutation,indices,counts,total);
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
