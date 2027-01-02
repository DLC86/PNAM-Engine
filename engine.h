// SPDX-License-Identifier: GPL-3.0-only
// ParaNAM cpugrad/gpugrad backend: C ABI.
//
// One library covering static and parametric (HyperA2 / FiLM) A2 training on
// the CPU (cpugrad graph) and on a Vulkan GPU (gpugrad graph), for every
// advanced training option family ParaNAM exposes. Where gpugrad has no
// kernel for an option (per-window weights/coefficients, RMS level loss,
// trainable IR), the engine composes the missing piece from gpugrad's split
// MR-STFT norms, elementwise kernels and host code instead of refusing it;
// see engine.cpp for the exact paths and their costs.
//
// Conventions used throughout:
//  - Weights are flat float32 in .nam order, excluding head_scale (Lite
//    C=3: 1870, Full C=8: 12145). With a trainable IR of T taps the IR tail
//    (T-1 values, first tap fixed at 1) is appended after the A2 weights.
//  - A window's input is frames + PNAM_RECEPTIVE_FIELD (+ T-1 with IR)
//    samples; its output/target is frames samples.
//  - Loss coefficients are (batch, 8) float32, the vk_a2_step layout:
//      [0] waveform error factor      dOut += c0 * (pred - target)
//      [1] pre-emphasised error factor (dual-file ESR)
//      [2] pre-emphasis coefficient
//      [3] MR-STFT weight (spectral convergence + log magnitude, mean over
//          the batch and the 3 resolutions; 0 disables the spectral term)
//      [4] RMS level factor (dual_file_esr_level; 0 disables)
//      [5] target level in dB (10*log10(mean(target^2) + 1e-14))
//      [6] factor of the whole gradient (multiplies [0], [1], [3], [4])
//      [7] unused, must be finite
//    pnam_waveform_coefficients() builds [0,1,2,4,5] from the loss settings
//    exactly as paranam/fast_cpu_loss.py does; the caller fills [3] and [6].
//  - Status returns: 0 ok, PNAM_ERR (-1) failure (see pnam_last_error()),
//    PNAM_ERR_NONFINITE (-2) gradient/output was non-finite while the
//    non-finite check was enabled (the gradient is still written),
//    PNAM_ERR_INVALID (-3) invalid argument. Nothing fails silently.
//  - Handles are not thread-safe; use one handle per thread (the legacy CPU
//    kernels and spectral states are built for that, as in fast_cpu).
#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32)
#define PNAM_PUBLIC __declspec(dllexport)
#else
#define PNAM_PUBLIC __attribute__((visibility("default")))
#endif

#define PNAM_RECEPTIVE_FIELD 6346
#define PNAM_COEFFS 8
#define PNAM_OK 0
#define PNAM_ERR (-1)
#define PNAM_ERR_NONFINITE (-2)
#define PNAM_ERR_INVALID (-3)

// Activation of the A2 layers.
enum { PNAM_ACT_LEAKY_RELU = 0, PNAM_ACT_FAST_TANH = 1 };
// Waveform loss modes (paranam/fast_cpu_loss.py waveform_loss).
enum {
    PNAM_LOSS_MSE = 0,
    PNAM_LOSS_SEGMENT_ESR = 1,
    PNAM_LOSS_DUAL_FILE_ESR = 2,
    PNAM_LOSS_DUAL_FILE_ESR_LEVEL = 3
};

// "paranam-cpugrad 1" plus the backend build flavour. Never NULL.
PNAM_PUBLIC const char* pnam_cpugrad_version(void);
// Thread-local message for the last failing call on this thread ("" if none).
PNAM_PUBLIC const char* pnam_last_error(void);
// Bitmask of compiled-in capabilities: 1 CPU graph, 2 GPU (gpugrad),
// 4 per-window GPU path, 8 conditioner, 16 trainable IR, 32 direct GPU MR-STFT,
// 64 residual GPU MR-STFT, 128 fixed-order packed/FP16 GPU training.
PNAM_PUBLIC uint32_t pnam_capabilities(void);
// 1 when this build links gpugrad (Vulkan GPU backend), 0 for a CPU-only
// build (PNAM_CPUGRAD_NO_GPU). The Kaggle/Colab cloud probe uses it to
// refuse a CPU-only DSO for a GPU job; equivalent to capabilities bit 2.
PNAM_PUBLIC int pnam_cpugrad_has_gpu(void);

// Initialize canonical packed Lite/Full A2 in .nam trainable weight order
// (excluding head_scale), with optional zero FIR tail. Seed is frozen by the
// caller. Each inactive array has three offsets: start of final residual
// weight, start of its bias, and one-past-end of its bias.
PNAM_PUBLIC int pnam_a2_initialize_packed_v1(uint64_t seed, int ir_taps,
    float* lite, size_t lite_count, float* full, size_t full_count,
    size_t* inactive_lite, size_t* inactive_full);

// Canonical A2 parameter names, shapes and export offsets (JSON array).
PNAM_PUBLIC const char* pnam_a2_hyper_layout_v1(int channels);
// Generate an independent canonical HyperA2 branch. First branch uses skip=0;
// next branch uses returned next_draw. Target triples: out, rest, rank (0 full).
// Buffer contains base (no head_scale), trainable conditioner, fixed anchor.
PNAM_PUBLIC int pnam_a2_initialize_hyper_v1(uint64_t seed, uint64_t skip, int channels,
    int input_dim, const int* hidden, size_t hidden_count,
    const float* coefficients, size_t coefficient_count,
    const int* targets, size_t target_count,
    float* result, size_t result_count, uint64_t* next_draw);
// v2 uses the pinned PyTorch 2.10 CPU AVX2-compatible anchor stream.
PNAM_PUBLIC int pnam_a2_initialize_hyper_v2(uint64_t seed, uint64_t skip, int channels,
    int input_dim, const int* hidden, size_t hidden_count,
    const float* coefficients, size_t coefficient_count,
    const int* targets, size_t target_count,
    float* result, size_t result_count, uint64_t* next_draw);

// FiLMA2 shared Full base (no head_scale), trainable conditioner and zero anchor.
// The Lite branch is a prefix of each Full tensor, never independent weights.
PNAM_PUBLIC int pnam_a2_initialize_film_v1(uint64_t seed,int input_dim,int neural,
    const float* coefficients,size_t coefficient_count,float* result,size_t result_count);

// Canonical A2 WaveNet export config JSON (NAM schema 0.7.0).
// Returned string has library lifetime; NULL on invalid arguments.
PNAM_PUBLIC const char* pnam_a2_initial_config_v1(int channels, int activation);

// Export metadata, same 48 kHz seven-burst K-weighted convention as NAM.
// response is float32 mono; align its end with stimulus_count; silence -> -inf.
// gain takes 11 dB levels measured at input gains 0, 0.1, ..., 1.0.
// Return status, not a loudness sentinel, on invalid/nonfinite data.
/* Finalize a packed native A2 export using already measured branch metrics.
 * request_json contains advanced_training, measured (two entries, inactive
 * slots null), optional capture and train_scores, and intermediate. Input
 * weights are never modified; the published copy uses lossless float32
 * decimal compaction. The returned UTF-8 JSON is borrowed until the
 * next call on the same thread. */
PNAM_PUBLIC int pnam_export_finalize_v1(const char* payload_json,const char* request_json,const char** out);
/* Compact model weight arrays recursively, preserving integer weights,
 * non-float32 doubles, metadata and config numbers. Same borrowed UTF-8
 * lifetime as the finalizer. */
PNAM_PUBLIC int pnam_export_compact_v1(const char* payload_json,const char** out);
/* Native preparation of decoded mono training audio. The owned capture
 * retains stable mutable float32 x/y and control views until destroy.
 * row_json uses the frozen row's crop, delay, compensation and controls;
 * params_json is the serialized neural control order. */
typedef struct PnamTrainingCapture PnamTrainingCapture;
PNAM_PUBLIC PnamTrainingCapture* pnam_training_capture_create_v1(const float* input,const float* target,
    size_t count,int rate,size_t context,const char* row_json,const char* params_json);
/* Native uncompressed WAV file preparation; 1 requests the migration
 * adapter's legacy decoder for an unsupported container/codec. Negative
 * status means invalid/read failure, and *out is NULL on either failure. */
#define PNAM_AUDIO_UNSUPPORTED 1
PNAM_PUBLIC int pnam_training_capture_load_v1(const char* input_path,const char* target_path,
    int rate,size_t context,const char* row_json,const char* params_json,PnamTrainingCapture** out);
/* Read WAV metadata without decoding samples. */
PNAM_PUBLIC int pnam_training_audio_info_v1(const char* audio_path,int* rate,int* channels,uint64_t* frames);
/* Resolve the saved raw manifest and measure pre-blip noise at its actual
 * timing, including aligned multi-pass averaging. Same unsupported status
 * for raw formats outside the classic integer PCM reference path. */
PNAM_PUBLIC int pnam_training_pre_blip_noise_v1(const char* capture_path,int rate,double* out);
PNAM_PUBLIC void pnam_training_capture_destroy_v1(PnamTrainingCapture* capture);
PNAM_PUBLIC int pnam_training_capture_views_v1(PnamTrainingCapture* capture,float** x,float** y,
    size_t* count,float** params,size_t* params_count);
PNAM_PUBLIC int pnam_training_audio_power_v1(const float* data,size_t count,int square32,double* out);
PNAM_PUBLIC int pnam_training_audio_normalization_v1(const float* data,size_t count,const double* saved,double* out);
PNAM_PUBLIC int pnam_training_audio_scale_v1(float* data,size_t count,double factor);
PNAM_PUBLIC int pnam_training_window_counts_v1(size_t length,size_t context,size_t frames,size_t* train,size_t* validation);
/* Corpus loss energies: interleaved raw/pre-emphasized doubles per
 * capture. segment=1 produces mute-reference energies only (real rows
 * zero). PCM targets and lengths are borrowed only during this call. */
PNAM_PUBLIC int pnam_training_corpus_energies_v1(const float* const* targets,const size_t* lengths,
    const uint8_t* mute,size_t count,int segment,double coefficient,double floor_db,double* out);
/* Waveform and spectral scales; nullable noise is an unavailable
 * measurement. modern=0 applies legacy MSE RMS normalization only. */
PNAM_PUBLIC int pnam_training_loss_scales_v1(const float* target,size_t count,const char* settings,
    int synthetic,const double* noise,int modern,double* out);
/* Interleaved Lite/Full error pairs; divide ordered sums by capture
 * power, or by capture count when aggregating a split. */
PNAM_PUBLIC int pnam_training_esr_reduce_v1(const double* pairs,size_t count,double denominator,double* out);
/* Ordered validation split plan. Borrowed x/y arrays must remain valid
 * until destroy. Row indices are compacted; source identifies the original
 * capture. Results are submitted only at the current cursor. */
typedef struct PnamValidationPlan PnamValidationPlan;
PNAM_PUBLIC PnamValidationPlan* pnam_validation_create_v1(const float* const* inputs,const float* const* targets,
    const size_t* lengths,const uint8_t* exclude,size_t count,size_t context,size_t frames);
PNAM_PUBLIC void pnam_validation_destroy_v1(PnamValidationPlan* plan);
PNAM_PUBLIC int pnam_validation_counts_v1(PnamValidationPlan* plan,size_t* rows,size_t* windows);
PNAM_PUBLIC int pnam_validation_row_v1(PnamValidationPlan* plan,size_t row,size_t* source,size_t* first,size_t* count);
PNAM_PUBLIC int pnam_validation_group_v1(PnamValidationPlan* plan,size_t limit,int per_capture,size_t* first,size_t* count);
PNAM_PUBLIC int pnam_validation_windows_v1(PnamValidationPlan* plan,size_t first,size_t count,
    size_t* rows,size_t* offsets,size_t* frames);
PNAM_PUBLIC int pnam_validation_submit_v1(PnamValidationPlan* plan,size_t first,const double* errors,size_t count);
PNAM_PUBLIC int pnam_validation_scores_v1(PnamValidationPlan* plan,size_t first,size_t capacity,
    double* scores,size_t* copied);
PNAM_PUBLIC int pnam_validation_mean_v1(PnamValidationPlan* plan,double* out);
PNAM_PUBLIC int pnam_validation_sse_v1(const float* prediction,const float* target,size_t count,int wide,double* out);
/* Whole-split runner notifications, on the calling thread only:
 * 0: poll cancellation before each group (index=completed windows);
 * 1: completed capture (index=original source, score[2] borrowed);
 * 2: progress after a group (index=completed windows).
 * total is total windows except for event 1 (total selected captures).
 * Return nonzero to stop; stopped runs return PNAM_OK, finished=0.
 * A callback must not re-enter or mutate the active plan/backend.
 */
typedef int (*PnamValidationEventV1)(int event,size_t index,size_t total,const double* score,void* user);
PNAM_PUBLIC int pnam_metadata_loudness(const float* response, size_t count,
                                      size_t stimulus_count, double* db);
PNAM_PUBLIC int pnam_metadata_gain(const double* levels, double* gain);
// Complete static A2 or already conditioned A2 metadata. weights exclude
// head_scale, include optional fixed-first-tap FIR tail. No resampling:
// same stimulus samples and zero padding as the NAM exporter.
PNAM_PUBLIC int pnam_a2_metadata(const float* weights, size_t weight_count,
        int channels, float scale, int activation, int ir_taps,
        const float* stimulus, size_t count, double* loudness, double* gain);

// ---------------------------------------------------------------------------
// Legacy CPU ABI: same symbols and semantics as native/fast_cpu/engine.cpp
// (plus adam.cpp), but the A2 runs on the cpugrad pnam graph. Existing
// Python (fast_cpu_model.Kernel / Spectral / SpectralCache) can load this
// library unchanged.
// ---------------------------------------------------------------------------
typedef struct PnamA2Kernel PnamA2Kernel;
typedef struct PnamCpuPool PnamCpuPool;
typedef struct PnamSpectral PnamSpectral;
typedef struct PnamSpectralCache PnamSpectralCache;

// channels 3 (Lite), 8 (Full) or 16 (experimental forward/backward only).
PNAM_PUBLIC PnamA2Kernel* a2_create(int channels, int frames, float scale);
PNAM_PUBLIC PnamA2Kernel* a2_create_activation(int channels, int frames, float scale, int fastTanh);
// Extended: activation PNAM_ACT_*, trainable IR taps (0 or 2..8192; frames is
// then the post-IR output length and the weight vector gains taps-1 tail
// values), deterministic (fixed summation order; the CPU graph already is,
// this also disables any future parallel path inside the handle).
PNAM_PUBLIC PnamA2Kernel* pnam_a2_create_ex(int channels, int frames, float scale,
                                            int activation, int ir_taps, int deterministic);
PNAM_PUBLIC void a2_destroy(PnamA2Kernel* k);
// Weight count including the IR tail when present.
PNAM_PUBLIC size_t a2_count(PnamA2Kernel* k);
PNAM_PUBLIC int a2_forward(PnamA2Kernel* k, const float* weights, const float* input, float* output);
PNAM_PUBLIC int a2_backward(PnamA2Kernel* k, const float* error, float* result);
// factor multiplies (pred - target) into the output gradient.
/* Dispatch independent A2 forward/backward tasks using a persistent native
 * worker pool. Graph handles must be distinct and output arrays correctly
 * sized according to each handle, as for individual a2_forward/backward. */
PNAM_PUBLIC PnamCpuPool* pnam_cpu_pool_create(size_t workers);
PNAM_PUBLIC void pnam_cpu_pool_destroy(PnamCpuPool* pool);
PNAM_PUBLIC int pnam_cpu_pool_run(PnamCpuPool* pool, PnamA2Kernel* const* kernels,
    const float* const* weights, const float* const* inputs, float* const* outputs,
    size_t count, int backward);
PNAM_PUBLIC int a2_mse(PnamA2Kernel* k, const float* weights, const float* input,
                       const float* target, float factor, float* gradient);


/* MSE uses native per-worker cached graphs, not one graph per batch window. */
PNAM_PUBLIC int pnam_cpu_pool_mse(PnamCpuPool* pool, const int* channels, const int* frames,
    const float* scales, int activation, const float* const* weights, const float* const* inputs,
    const float* const* targets, float* const* outputs, size_t count, double multiplier);
/* Full CPU waveform/MRSTFT gradient for a batch. Spectral states are owned
 * by the native spectral cache and must be distinct for each window. */
/* Native cached-graph evaluation of a plan block, no IR tail. Weight
 * pointer tables index compacted rows, one shared vector per active side.
 * Output contains Lite/Full pairs in plan order; inactive sides mirror. */
PNAM_PUBLIC int pnam_cpu_pool_validation_v1(PnamCpuPool* pool,PnamValidationPlan* plan,
    size_t first,size_t count,const float* const* lite,const float* const* full,
    const int* channels,const float* scales,int activation,int active_mask,double* errors);
/* Extended validation supports a shared causal IR with a fixed first tap.
 * fft_flags has one entry per window when taps are nonzero. */
PNAM_PUBLIC int pnam_cpu_pool_validation_v2(PnamCpuPool* pool,PnamValidationPlan* plan,
    size_t first,size_t count,const float* const* lite,const float* const* full,
    const int* channels,const float* scales,int activation,int active_mask,int taps,
    const uint8_t* fft_flags,double* errors);
/* Execute every group and reduce its ESR in native order. For trainable IR
 * partial_fft indexes compact rows; full_fft applies to complete windows.
 * Callback is nullable. On successful completion mean[2] is populated. */
PNAM_PUBLIC int pnam_cpu_validation_run_v1(PnamCpuPool* pool,PnamValidationPlan* plan,
    size_t limit,const float* const* lite,const float* const* full,const int* channels,
    const float* scales,int activation,int active_mask,int taps,int full_fft,const uint8_t* partial_fft,
    PnamValidationEventV1 event,void* user,int* finished,double* mean);
PNAM_PUBLIC int pnam_cpu_pool_loss(PnamCpuPool* pool, const float* predictions,
    const float* targets, const float* coefficients, size_t count, size_t frames,
    PnamSpectral* const* spectral, int spectral_convergence, float* gradients);

// Whole-batch CPU step with the full loss (waveform + level + MR-STFT):
// weights is (batch, count) per-window (parametric) or, when shared != 0, one
// (count) vector. inputs (batch, frames+6346+ir_tail), targets (batch,
// frames), coeffs (batch, 8). gradient_summed (count) and/or
// gradient_per_window (batch, count); either may be NULL, not both.
// mrstft_floor_dbfs -300 disables the floor; mrstft_residual selects the
// residual-FFT formulation; mrstft_spectral_convergence=0 drops the
// spectral-convergence term (log-magnitude MR-STFT only).
// check_nonfinite returns PNAM_ERR_NONFINITE.
// stats (nullable, 4 doubles): waveform MSE mean, MR-STFT loss mean
// (SC + log magnitude, unweighted), gradient squared norm (summed vector),
// non-finite count in the summed gradient.
PNAM_PUBLIC int pnam_a2_step_batch(PnamA2Kernel* k, const float* weights, int shared,
                                   const float* inputs, const float* targets,
                                   const float* coeffs, int batch,
                                   float mrstft_floor_dbfs, int mrstft_residual,
                                   int mrstft_spectral_convergence,
                                   int check_nonfinite,
                                   float* gradient_summed, float* gradient_per_window,
                                   double* stats);

// One window's MR-STFT state (batch norms are combined by the caller, as in
// fast_cpu). fast selects the float32 FFT path instead of double precision.
PNAM_PUBLIC PnamSpectral* mrstft_create(int samples, int fast);
PNAM_PUBLIC PnamSpectral* mrstft_create_floor(int samples, int fast, float floorDbfs);
PNAM_PUBLIC void mrstft_destroy(PnamSpectral* s);
PNAM_PUBLIC int mrstft_enable_residual(PnamSpectral* s);
PNAM_PUBLIC PnamSpectralCache* mrstft_cache_create(size_t budget);
PNAM_PUBLIC void mrstft_cache_destroy(PnamSpectralCache* cache);
PNAM_PUBLIC void mrstft_set_cache(PnamSpectral* s, PnamSpectralCache* cache);
PNAM_PUBLIC void mrstft_cache_stats(PnamSpectralCache* cache, size_t* out /*[4]*/);
// sums: error and target energy per resolution (6 doubles), resolutions in
// fast_cpu order (1024/120/600, 2048/240/1200, 512/50/240).
PNAM_PUBLIC int mrstft_forward(PnamSpectral* s, const float* pred, const float* target, double* sums);
// norms: batch error/target norms per resolution (6 doubles); sizes: batch
// element count per resolution (3 doubles). Adds the unaveraged (over
// resolutions) gradient into grad.
PNAM_PUBLIC int mrstft_backward(PnamSpectral* s, const double* norms, const double* sizes, float* grad);
PNAM_PUBLIC int mrstft_count(PnamSpectral* s, int resolution);

// Adam/AdamW update, bit-identical to native/fast_cpu/adam.cpp.
/* Grouped Adam and AdamW, including coupled weight decay and the legacy
 * NumPy-compatible scalar update; computes one global clip norm. */
PNAM_PUBLIC int pnam_adam_grouped(float* const* weights, const float* const* grads,
    float* const* moments, float* const* variances, const size_t* sizes,
    const double* rates, size_t groups, size_t step, double decay,
    double clip, int use_clip, int wide_when_clipped, int adamw, int validate);
PNAM_PUBLIC int pnam_adam_eigen(float* const* weights, const float* const* grads,
        float* const* moments, float* const* variances, const size_t* sizes,
        const double* rates, size_t groups, size_t step, double decay, double clip);
PNAM_PUBLIC void adam_update(float* w, const float* g, float* m, float* v, size_t n,
                             double scale, int wide, int mode, float decay, float shrink,
                             float step_size, float bias2);
// Gradient clipping + non-finite check helpers: squared norm (double,
// fixed order) and the clip scale min(1, clip / (norm + 1e-6)) style factor
// the caller passes to adam_update; nonfinite_count may be NULL.
PNAM_PUBLIC double pnam_grad_norm_sq(const float* g, size_t n, size_t* nonfinite_count);
PNAM_PUBLIC double pnam_clip_scale(double norm_sq, double clip_val);

// ---------------------------------------------------------------------------
// Loss coefficients and capture scales (paranam/fast_cpu_loss.py semantics).
// ---------------------------------------------------------------------------
typedef struct {
    int mode;                    // PNAM_LOSS_*
    double dual_raw_weight;      // dual modes
    double dual_pre_emphasis;    // dual modes
    double segment_esr_min_rms_db;
    double rms_level_weight;     // level mode
    double waveform_scale;       // capture_loss_scales()[0] * reduction etc.
    double dual_waveform_scale;  // waveform_loss_scale setting (dual modes; 1 = default)
    double rms_level_min_rms_dbfs;  // level eligibility floor (e.g. -58)
} PnamLossSettings;

// Fills coeffs (batch, 8): [0,1,2,4,5] from the settings, [3]=0, [6]=1,
// [7]=0. energies (nullable, batch*2 doubles: raw and pre-emphasised target
// mean power per window, already file-floored) is required for dual modes;
// synthetic (nullable, batch bytes) forces plain MSE for those windows.
PNAM_PUBLIC int pnam_waveform_coefficients(const float* targets, int batch, int frames,
                                           const PnamLossSettings* settings,
                                           const double* energies,
                                           const uint8_t* synthetic, float* coeffs);
// capture_loss_scales(): RMS normalisation + SNR reliability weighting.
// noise_power < 0 means unavailable. out[0] waveform scale, out[1] spectral.
PNAM_PUBLIC int pnam_capture_loss_scales(const float* target, int frames,
                                         int rms_normalization, double rms_exponent,
                                         int snr_weighted, double noise_power,
                                         int synthetic, int synthetic_mute_reference_rms,
                                         double* out /*[2]*/);

// ---------------------------------------------------------------------------
// Conditioners (parametric): HyperA2 branches and FiLM, on the CPU.
// Parameters are one flat vector the caller owns (Adam state stays outside):
//   Hyper: [base (count), W0, b0, W1, b1, ...] with W row-major (out, in).
//   FiLM:  [base_full (12145), W0, b0, ...] likewise.
// The anchor (Hyper) is fixed and passed at creation. Forward caches its
// activations inside the handle for the matching backward; batch variants
// cache per row. One handle per thread.
// ---------------------------------------------------------------------------
typedef struct PnamHyper PnamHyper;
typedef struct PnamFilm PnamFilm;

// One delta target: full (mode 0: count values at offset) or low-rank
// (mode 1: delta = u (out x rank) @ v (rank x rest) added at offset,
// count == out*rest). Targets are consumed in order from the MLP output.
typedef struct {
    int mode;
    int offset;
    int count;
    int out;
    int rank;
    int rest;
} PnamHyperTarget;

// widths: num_widths entries [controls, hidden..., mlp_outputs]; a static
// branch is num_widths == 0 (base only). Nonnegative slope = legacy LeakyReLU
// (0 = ReLU); -1..-8 = SiLU, Softplus, GELU(tanh), Tanh, Fasttanh, Mish, ELU, Sine.
// -9..-14 = learned PReLU, Swish, Softplus, adaptive Tanh, rational, spline.
// Hidden activation coefficients immediately follow each hidden bias (1,1,1,2,3,5).
// anchor: mlp_outputs values (nullable when static).
PNAM_PUBLIC PnamHyper* pnam_hyper_create(int count, const int* widths, int num_widths,
                                         float slope, const float* anchor,
                                         const PnamHyperTarget* targets, int num_targets);
PNAM_PUBLIC int pnam_hyper_enable_eigen(PnamHyper* h);
PNAM_PUBLIC void pnam_hyper_destroy(PnamHyper* h);
PNAM_PUBLIC size_t pnam_hyper_param_count(PnamHyper* h);
PNAM_PUBLIC size_t pnam_hyper_output_count(PnamHyper* h);  // MLP outputs
// params -> weights (count). Batch: controls (batch, widths[0]),
// weights (batch, count).
PNAM_PUBLIC int pnam_hyper_forward(PnamHyper* h, const float* params,
                                   const float* controls, float* weights);
PNAM_PUBLIC int pnam_hyper_forward_batch(PnamHyper* h, const float* params,
                                         const float* controls, int batch, float* weights);
// Evaluation-only prediction of an ordered row-major controls matrix. The
// caller owns all buffers; sizes are element counts, not bytes. No training
// tape is replaced, and scratch storage is bounded to one conditioner row.
// The caller must not update parameters or use the session concurrently.
PNAM_PUBLIC int pnam_hyper_predict_rows_v1(PnamHyper* h,const float* params,size_t param_count,
    const float* controls,size_t rows,size_t control_width,float* weights,size_t weight_count);
// Gradient of the weights (count, or batch*count summed over rows) ->
// gradient of params (param_count). After the matching forward.
PNAM_PUBLIC int pnam_hyper_backward(PnamHyper* h, const float* grad_weights, float* grad_params);
PNAM_PUBLIC int pnam_hyper_backward_batch(PnamHyper* h, const float* grad_weights, int batch,
                                          float* grad_params);

// FiLM: one conditioner producing gamma/beta coefficients for the Full
// weights; Lite weights are a subset (lite_index) of the modulated Full
// vector. gamma_index/gamma_slot: weight w[i] *= 1 + coeff[slot];
// beta_index/beta_slot: w[i] += coeff[slot]. A single-layer widths
// ([controls, coeffs]) is linear FiLM; hidden layers make it neural.
// Nonnegative slope = legacy LeakyReLU (0 = ReLU); -1..-8 = SiLU, Softplus, GELU(tanh), Tanh, Fasttanh, Mish, ELU, Sine.
PNAM_PUBLIC PnamFilm* pnam_film_create(int full_count, int lite_count, const int* lite_index,
                                       const int* widths, int num_widths, float slope,
                                       const int* gamma_index, const int* gamma_slot, int num_gamma,
                                       const int* beta_index, const int* beta_slot, int num_beta);
PNAM_PUBLIC void pnam_film_destroy(PnamFilm* f);
PNAM_PUBLIC size_t pnam_film_param_count(PnamFilm* f);
PNAM_PUBLIC int pnam_film_forward(PnamFilm* f, const float* params, const float* controls,
                                  float* lite_weights /*nullable*/, float* full_weights /*nullable*/);
PNAM_PUBLIC int pnam_film_forward_batch(PnamFilm* f, const float* params, const float* controls,
                                        int batch, float* lite_weights, float* full_weights);
// Same evaluation-only contract as HyperA2. Both output matrices are
// row-major and use the exact scalar FiLM modulation/gather path.
PNAM_PUBLIC int pnam_film_predict_rows_v1(PnamFilm* f,const float* params,size_t param_count,
    const float* controls,size_t rows,size_t control_width,float* lite,size_t lite_count,
    float* full,size_t full_count);
// Either gradient may be NULL (single-flavor training).
PNAM_PUBLIC int pnam_film_backward(PnamFilm* f, const float* grad_lite, const float* grad_full,
                                   float* grad_params);
PNAM_PUBLIC int pnam_film_backward_batch(PnamFilm* f, const float* grad_lite,
                                         const float* grad_full, int batch, float* grad_params);

// ---------------------------------------------------------------------------
// GPU engine (gpugrad). One engine = one Vulkan device, a fixed batch and
// frame count, and one or two sides (Lite/Full, or a single flavor). Sides
// are added before first use; each side has its own shared weight vector.
// Multi-GPU: create one engine per device_index and use the split
// begin/finish step, exchanging the 6 MR-STFT norms between devices.
// ---------------------------------------------------------------------------
typedef struct PnamGpuEngine PnamGpuEngine;

typedef struct {
    uint32_t struct_size;   // sizeof(PnamGpuOptions), for versioning
    int batch;
    int frames;
    int half;               // 16-bit activations/gradients (fp16/bf16)
    int device_index;       // -1 = gpugrad's default pick
    int deterministic;      // fixed reduction order; respects half storage
    int check_nonfinite;    // PNAM_ERR_NONFINITE on non-finite gradient
    float mrstft_floor_dbfs;  // -300 = no floor
    int mrstft_residual;    // select residual FFT for the spectral loss
    int mrstft_spectral_convergence;  // 0 = log-magnitude only; older
                            // struct_size without this field means 1
                            // (the historical loss).
    int transfer_queue;     // request a separate transfer queue when available
    int disable_recording_reuse;
} PnamGpuOptions;

PNAM_PUBLIC PnamGpuEngine* pnam_gpu_create(int batch, int frames, int half, int device_index);
PNAM_PUBLIC PnamGpuEngine* pnam_gpu_create_ex(const PnamGpuOptions* options);
PNAM_PUBLIC void pnam_gpu_destroy(PnamGpuEngine* e);
PNAM_PUBLIC const char* pnam_gpu_device_name(PnamGpuEngine* e);
PNAM_PUBLIC const char* pnam_gpu_driver_name(PnamGpuEngine* e);
// Conservative per-side ceiling for an additional persistent training-data buffer.
PNAM_PUBLIC size_t pnam_gpu_data_budget(PnamGpuEngine* e, int side);
// Enable returns 1 when supported, 0 when an independent upload queue or
// memory is unavailable. The producer queues one batch per slot; the
// consumer selects it for the matching streamed step and then releases it.
PNAM_PUBLIC int pnam_gpu_enable_prefetch(PnamGpuEngine* e, int side);
PNAM_PUBLIC int pnam_gpu_prefetch(PnamGpuEngine* e, int side, int slot,
                                  const float* inputs, const float* targets);
PNAM_PUBLIC int pnam_gpu_select_prefetch(PnamGpuEngine* e, int side, int slot);
PNAM_PUBLIC int pnam_gpu_release_prefetch(PnamGpuEngine* e, int side, int slot);

// Optional device-side Adam for arbitrary parameter blocks. The ordinary
// cpugrad step and host optimizer remain available; callers create this only
// for compatible training jobs. State is block-major [m, v] and can be copied
// to/from the host at checkpoint boundaries.
PNAM_PUBLIC int pnam_gpu_adam_create(PnamGpuEngine* e, size_t block_count,
                                     const size_t* block_sizes,
                                     const float* learning_rate_scales);
PNAM_PUBLIC int pnam_gpu_adam_update(PnamGpuEngine* e, const float* weights,
                                     const float* gradients,
                                     const float* learning_rate_scales,
                                     size_t timestep, float learning_rate,
                                     float gradient_scale, float weight_decay,
                                     float* updated_weights);
PNAM_PUBLIC int pnam_gpu_adam_set_state(PnamGpuEngine* e, const float* state);
PNAM_PUBLIC int pnam_gpu_adam_get_state(PnamGpuEngine* e, float* state);
// Optional asynchronous update. Finish it before using the same device
// handle for another computation or reading the optimizer state.
PNAM_PUBLIC int pnam_gpu_adam_start(PnamGpuEngine* e, const float* weights,
                                    const float* gradients, const float* learning_rate_scales,
                                    size_t timestep, float learning_rate,
                                    float gradient_scale, float weight_decay);
PNAM_PUBLIC int pnam_gpu_adam_finish(PnamGpuEngine* e, float* updated_weights);
// Explicit optimizer mode: 0 = coupled Adam, 1 = decoupled AdamW.
PNAM_PUBLIC int pnam_gpu_adam_update_mode(PnamGpuEngine* e, const float* weights,
                                         const float* gradients, const float* learning_rate_scales,
                                         size_t timestep, float learning_rate,
                                         float gradient_scale, float weight_decay, int adamw,
                                         float* updated_weights);
PNAM_PUBLIC int pnam_gpu_adam_start_mode(PnamGpuEngine* e, const float* weights,
                                        const float* gradients, const float* learning_rate_scales,
                                        size_t timestep, float learning_rate,
                                        float gradient_scale, float weight_decay, int adamw);

// Optional GPU conditioner beside the ordinary cpugrad A2 path. One
// conditioner can be attached to each engine handle; it uses the same
// selected Vulkan device and leaves CPU conditioner/optimizer paths intact.
// Select the independent conditioner session on a packed acoustic handle.
PNAM_PUBLIC int pnam_gpu_select_conditioner(PnamGpuEngine* e, int side);
PNAM_PUBLIC int pnam_gpu_hyper_create(PnamGpuEngine* e, int count,
                                      const int* widths, int num_widths, float slope,
                                      const float* anchor, const PnamHyperTarget* targets,
                                      int num_targets);
PNAM_PUBLIC int pnam_gpu_film_create(PnamGpuEngine* e, int count,
                                     const int* widths, int num_widths, float slope,
                                     const int* gamma_index, const int* gamma_slot, int num_gamma,
                                     const int* beta_index, const int* beta_slot, int num_beta);
PNAM_PUBLIC int pnam_gpu_conditioner_forward(PnamGpuEngine* e, const float* base,
                                             const float* conditioner_params,
                                             const float* controls, float* weights);
PNAM_PUBLIC int pnam_gpu_conditioner_backward(PnamGpuEngine* e,
                                              const float* gradient_weights,
                                              float* gradient_base,
                                              float* gradient_params);

// Set before the next step. Zero selects the device's default gradient limit.
PNAM_PUBLIC int pnam_gpu_resident_shared_supported();
PNAM_PUBLIC int pnam_gpu_resident_init(PnamGpuEngine* e, int side, int liteSide,
    const uint32_t* liteMap, const float* base, const float* net,
    const float* baseMoments, const float* netMoments);
PNAM_PUBLIC int pnam_gpu_resident_prepare(PnamGpuEngine* e, const float* controls,
    const float* inputs, const float* targets, const float* coeffs,
    const uint32_t* offsets, double* normSq);
PNAM_PUBLIC int pnam_gpu_resident_update(PnamGpuEngine* e, size_t step,
    float learningRate, float netRate, float decay, float gradientScale, int adamw);
PNAM_PUBLIC int pnam_gpu_resident_sync(PnamGpuEngine* e, float* base, float* net,
    float* baseMoments, float* netMoments);

PNAM_PUBLIC int pnam_gpu_arithmetic_modes(PnamGpuEngine* e, int side);
PNAM_PUBLIC int pnam_gpu_arithmetic(PnamGpuEngine* e, int side, unsigned mode);
PNAM_PUBLIC int pnam_gpu_ir_mode(PnamGpuEngine* e, int side, int enabled);
PNAM_PUBLIC int pnam_gpu_step_options(PnamGpuEngine* e, int side, int level, int reuse);
PNAM_PUBLIC int pnam_gpu_tuning(PnamGpuEngine* e, int side, int uniform, uint32_t max_sums);
// Optional timestamp profiling. A negative time means timestamps are unavailable.
PNAM_PUBLIC int pnam_gpu_profile(PnamGpuEngine* e, int side, int enabled);
PNAM_PUBLIC double pnam_gpu_weight_grad_us(PnamGpuEngine* e, int side);
// Name remains valid until kernel times are cleared. NULL marks the end.
PNAM_PUBLIC const char* pnam_gpu_kernel_time(PnamGpuEngine* e, int side, size_t index,
                                             double* us, size_t* count);
PNAM_PUBLIC int pnam_gpu_clear_kernel_times(PnamGpuEngine* e, int side);

// Adds a side; returns its index (>= 0) or PNAM_ERR. channels 3 or 8
// (16 is CPU-only). ir_taps 0 or 2..8192.
PNAM_PUBLIC int pnam_gpu_add_side(PnamGpuEngine* e, int channels, float head_scale,
                                  int activation, int ir_taps);
// Packed Lite+Full on a single shared Vulkan training context.
PNAM_PUBLIC int pnam_gpu_add_packed(PnamGpuEngine* e, float lite_scale, float full_scale, int activation);
// Evaluation-only prediction: separate offsets/recording, no training forward state.
PNAM_PUBLIC int pnam_gpu_predict(PnamGpuEngine* e, int side, const float* weights,
        const float* inputs, const uint32_t* starts, float* outputs);
/* Execute an ordered validation block using two tables of existing GPU
 * engine/side handles, each with partitions entries. No model or audio
 * uploads are retained by the validation caller. resident_bases indexes
 * compacted plan rows, negative means nonresident. Prediction mode is
 * single-device, no IR and one capture per native batch. */
PNAM_PUBLIC int pnam_gpu_validation_v1(PnamValidationPlan* plan,size_t first,size_t count,
    PnamGpuEngine* const* engines,const int* slots,size_t partitions,
    const float* const* lite,const float* const* full,int active_mask,int prediction,
    const int64_t* resident_bases,size_t resident_samples,int taps,int fft_ir,double* errors);
PNAM_PUBLIC int pnam_gpu_validation_run_v1(PnamValidationPlan* plan,size_t limit,
    PnamGpuEngine* const* engines,const int* slots,size_t partitions,
    const float* const* lite,const float* const* full,int active_mask,int prediction,
    const int64_t* resident_bases,size_t resident_samples,int taps,int fft_ir,
    PnamValidationEventV1 event,void* user,int* finished,double* mean);
PNAM_PUBLIC int pnam_gpu_set_packed_cache_limit(PnamGpuEngine* e, size_t count);
PNAM_PUBLIC size_t pnam_gpu_packed_recording_count(PnamGpuEngine* e);
// [step count, write ms, record ms, submit/wait ms, GPU timestamp ms, read ms, reused count].
PNAM_PUBLIC int pnam_gpu_step_times(PnamGpuEngine* e, int side, double* totals, int reset);
PNAM_PUBLIC int pnam_gpu_packed_step(PnamGpuEngine* e, const float* lite_weights,
        const float* full_weights, const float* inputs, const float* targets,
        const uint32_t* offsets, const float* coeffs, float* lite_gradient, float* full_gradient);
PNAM_PUBLIC size_t pnam_gpu_side_count(PnamGpuEngine* e, int side);  // incl. IR tail
PNAM_PUBLIC int pnam_gpu_side_channels(PnamGpuEngine* e, int side);

// Shared 1-D weights for a side (count values, .nam order + IR tail).
// The step/forward calls below take weights explicitly, or NULL to use the
// vector stored here.
PNAM_PUBLIC int pnam_gpu_set_weights(PnamGpuEngine* e, int side, const float* weights);

// Forward for validation / checkpoint selection: shared weights, inputs
// (batch, frames+6346+ir_tail) -> outputs (batch, frames). errors
// (nullable, batch*2 doubles): per-window MSE and target mean power, the
// inputs of ESR / checkpoint selection. Per-window weights variant below.
PNAM_PUBLIC int pnam_gpu_forward(PnamGpuEngine* e, int side, const float* weights,
                                 const float* inputs, const float* targets /*nullable*/,
                                 float* outputs, double* errors);
PNAM_PUBLIC int pnam_gpu_forward_per_window(PnamGpuEngine* e, int side, const float* weights_batch,
                                            const float* inputs, const float* targets,
                                            float* outputs, double* errors);
// Backward of the last shared forward: error (batch, frames) -> summed
// gradient (count). Per-window: gradient (batch, count).
PNAM_PUBLIC int pnam_gpu_backward(PnamGpuEngine* e, int side, const float* error, float* gradient);
PNAM_PUBLIC int pnam_gpu_backward_per_window(PnamGpuEngine* e, int side, const float* error,
                                             float* gradient_batch);

// Fused step, shared weights, homogeneous coefficients (all rows equal in
// [0,1,2,3,4,6]; [5] may differ per window for the level loss). One GPU
// submission when neither level loss nor IR is active. stats as in
// pnam_a2_step_batch (nullable).
PNAM_PUBLIC int pnam_gpu_step(PnamGpuEngine* e, int side, const float* weights,
                              const float* inputs, const float* targets, const float* coeffs,
                              float* gradient, double* stats);
// Upload one packed resident audio array, then train from offsets[batch,2]
// (input base, target base) without copying windows on each step.
PNAM_PUBLIC int pnam_gpu_set_training_data(PnamGpuEngine* e, int side,
                                           const float* data, size_t count);
// Optional target spectra cache. Returns the number of cached windows, or
// a negative error. Cache usage can be switched without reuploading audio.
PNAM_PUBLIC int pnam_gpu_set_training_data_cached(PnamGpuEngine* e, int side,
                                                   const float* data, size_t count,
                                                   const uint32_t* target_offsets, size_t num_offsets);
// FP16 samples occupy two per data word; rounded FP32 samples are used only for CPU target FFTs.
PNAM_PUBLIC int pnam_gpu_set_training_data_fp16(PnamGpuEngine* e, int side, const float* rounded,
    const uint16_t* data, size_t count, const uint32_t* target_offsets, size_t num_offsets);
PNAM_PUBLIC int pnam_gpu_use_target_spectra(PnamGpuEngine* e, int side, int enabled);
PNAM_PUBLIC int pnam_gpu_step_resident(PnamGpuEngine* e, int side, const float* weights,
                                       const uint32_t* offsets, const float* coeffs,
                                       float* gradient);
// Fused step, per-window weights (batch, count) and arbitrary per-window
// coefficients (parametric / FiLM / mixed captures): correct for every
// option combination via gpugrad's split MR-STFT norms over batch-1
// sub-engines; identical rows collapse to the shared fast path.
// gradient_summed and/or gradient_per_window, as in pnam_a2_step_batch.
PNAM_PUBLIC int pnam_gpu_step_per_window(PnamGpuEngine* e, int side, const float* weights_batch,
                                         const float* inputs, const float* targets,
                                         const float* coeffs, float* gradient_summed,
                                         float* gradient_per_window, double* stats);

// Split step for multi-GPU (and for callers combining norms themselves):
// begin runs forward + waveform/level + MR-STFT spectra/norms for this
// engine's share of total_batch windows and writes its 6 local norms
// (error/target per resolution, gpugrad order 2048, 1024, 512);
// finish takes the global norms (sqrt of summed squares across shares)
// and runs the spectral gradient + backward. Coefficients must already be
// scaled for total_batch. Shared weights, homogeneous coefficients.
PNAM_PUBLIC int pnam_gpu_step_begin(PnamGpuEngine* e, int side, const float* weights,
                                    const float* inputs, const float* targets,
                                    const float* coeffs, int total_batch, float* norms /*[6]*/);
PNAM_PUBLIC int pnam_gpu_step_begin_resident(PnamGpuEngine* e, int side, const float* weights,
                                             const uint32_t* offsets, const float* coeffs,
                                             int total_batch, float* norms /*[6]*/);
PNAM_PUBLIC int pnam_gpu_step_finish(PnamGpuEngine* e, int side, const float* global_norms /*[6]*/,
                                     float* gradient, double* stats);


/* Fully native host conditioner + GPU acoustic gradient + host Adam update.
 * The bound parameter and moment arrays must outlive the session. Capture
 * offsets refer to the attached resident audio (before receptive-field shift).
 * No changes to the linked arrays occur on a rejected/nonfinite gradient. */
typedef struct PnamHostParametric PnamHostParametric;
PNAM_PUBLIC PnamHostParametric* pnam_host_parametric_create(PnamGpuEngine* engine,
    const PnamHyper* lite, const PnamHyper* full, const PnamFilm* film, unsigned mask);
PNAM_PUBLIC PnamHostParametric* pnam_host_parametric_create_split(PnamGpuEngine* const* engines,
    const int* sides,size_t count,size_t batch,const PnamHyper* lite,const PnamHyper* full,
    const PnamFilm* film,unsigned mask,int wide_when_clipped,
    int ir_tail,int host_ir,int fft_ir,float floor,int residual,int convergence,int workers);
// Select already-initialized GPU optimization state; this session borrows it.
PNAM_PUBLIC int pnam_host_parametric_options(PnamHostParametric* session, int resident, int conditioner, int adam, int async);
PNAM_PUBLIC int pnam_host_parametric_prefetch_options(PnamHostParametric* session,int host,int device);
PNAM_PUBLIC int pnam_host_parametric_activation_options(PnamHostParametric* session,int reuse);
// Optional host capture access for short and dynamically normalized batches.
PNAM_PUBLIC int pnam_host_parametric_batch_options(PnamHostParametric* session,float floor,int residual,int convergence,int workers);
PNAM_PUBLIC int pnam_host_parametric_capture_batch(PnamHostParametric* session,size_t index,const float* input,const float* target,
    int dynamic_loss,double floor_dbfs,double level_weight);
PNAM_PUBLIC int pnam_host_parametric_resident_active(PnamHostParametric* session);
PNAM_PUBLIC void pnam_host_parametric_destroy(PnamHostParametric* session);
PNAM_PUBLIC int pnam_host_parametric_bind(PnamHostParametric* session, int group,
    float* const* params, float* const* moments, float* const* variances, const size_t* sizes, size_t count);
/* Optional contiguous shared parameter storage. Must outlive the session and
 * match the concatenated arrays of the bound group exactly. */
PNAM_PUBLIC int pnam_host_parametric_contiguous(PnamHostParametric* session, int group,
    const float* data, size_t count);
PNAM_PUBLIC int pnam_host_parametric_capture(PnamHostParametric* session, size_t index,
    uint32_t input, uint32_t target, uint32_t max_start, const float* controls, size_t control_count, const float* coeffs);
/* Streamed capture: buffers are borrowed from the host dataset for the
 * session lifetime. The native step gathers exact scheduled windows. */
PNAM_PUBLIC int pnam_host_parametric_capture_host(PnamHostParametric* session, size_t index,
    const float* input, const float* target, uint32_t max_start, const float* controls,
    size_t control_count, const float* coefficients);
PNAM_PUBLIC int pnam_host_parametric_step(PnamHostParametric* session, size_t capture,
    const uint32_t* positions, size_t count, size_t step, double audio_rate, double hyper_rate,
    double decay, double clip, int adamw);
/* Run a Bolt-style sampled round, using the session's persistent MT19937.
 * seconds == 0 executes exactly one step. completed counts successful steps. */
PNAM_PUBLIC int pnam_host_parametric_sampled(PnamHostParametric* session,
    size_t first_step, size_t captures, uint32_t windows, uint32_t stride,
    double seconds, double audio_rate, double hyper_rate, double decay, double clip,
    int adamw, size_t* completed);
/* Native NumPy-compatible checkpoint archive (ZIP STORE + NPY).
 * Exact dtype/shape/order and byte contents; no pickle and no compression.
 * The writer writes to the given path: use a sibling temporary path followed
 * by an atomic replacement of the durable checkpoint. ZIP32 (<4 GiB).
 * On read, entry metadata remains valid until close; data is copied with CRC
 * verification by read. One reader per thread. UTF-8 filesystem paths. */
typedef struct PnamCheckpointEntryV1 {
    const char* name;
    const char* dtype;
    const uint64_t* shape;
    size_t ndim;
    int fortran_order;
    const void* data;
    size_t data_bytes;
} PnamCheckpointEntryV1;
typedef struct PnamCheckpointReader PnamCheckpointReader;
PNAM_PUBLIC int pnam_checkpoint_write_v1(const char* path,const PnamCheckpointEntryV1* entries,size_t count);
PNAM_PUBLIC PnamCheckpointReader* pnam_checkpoint_open_v1(const char* path);
PNAM_PUBLIC void pnam_checkpoint_close_v1(PnamCheckpointReader* reader);
PNAM_PUBLIC size_t pnam_checkpoint_count_v1(const PnamCheckpointReader* reader);
PNAM_PUBLIC int pnam_checkpoint_info_v1(const PnamCheckpointReader* reader,size_t index,PnamCheckpointEntryV1* entry);
PNAM_PUBLIC int pnam_checkpoint_read_v1(PnamCheckpointReader* reader,size_t index,void* data,size_t bytes);
/* Atomic checkpoint transactions and typed training state. The original
 * archive ABI remains available for legacy clients. Atomic writes replace only
 * after successful close; update preserves every other field byte-for-byte. */
PNAM_PUBLIC int pnam_checkpoint_write_atomic_v1(const char* path,const PnamCheckpointEntryV1* entries,size_t count);
PNAM_PUBLIC int pnam_checkpoint_replace_field_v1(const char* path,const PnamCheckpointEntryV1* entry);
typedef struct PnamTrainingCheckpointBlockV1 {
    const uint64_t* shape;
    size_t ndim;
    size_t count;
    float* weights;
    float* first;
    float* second;
    float* average;
} PnamTrainingCheckpointBlockV1;
enum { PNAM_CKPT_SCHEDULE=1, PNAM_CKPT_AVERAGE=2, PNAM_CKPT_LITE_BEST=4 };
typedef struct PnamTrainingCheckpointClocksV1 {
    uint64_t epoch, step, schedule_step, average_count;
    double best, lite_best;
    unsigned flags;
} PnamTrainingCheckpointClocksV1;
// The metadata array contains optional non-tensor fields only. An initial
// checkpoint can omit first/second pointers; native code supplies zero moments.
PNAM_PUBLIC int pnam_training_checkpoint_write_v1(const char* path,
    const PnamTrainingCheckpointClocksV1* clocks,const PnamTrainingCheckpointBlockV1* blocks,
    size_t count,const PnamCheckpointEntryV1* metadata,size_t metadata_count,int initial);
PNAM_PUBLIC int pnam_training_checkpoint_clocks_v1(PnamCheckpointReader* reader,PnamTrainingCheckpointClocksV1* clocks);
// Validate all requested raw/averaged tensors before copying to any destination.
PNAM_PUBLIC int pnam_training_checkpoint_restore_v1(PnamCheckpointReader* reader,
    const PnamTrainingCheckpointBlockV1* blocks,size_t count);
PNAM_PUBLIC int pnam_training_checkpoint_inactive_v1(PnamCheckpointReader* reader,
    uint64_t step,int64_t* clocks,size_t count);
PNAM_PUBLIC int pnam_training_checkpoint_guard_v1(PnamCheckpointReader* reader,
    double* typical,uint64_t* seen,size_t count);
/* Live session clocks, separate from the pending validation/checkpoint snapshot.
 * One coordinator owns this handle; destroy it on interruption or completion.
 * All operations are transactional on invalid input. */
typedef struct PnamTrainingSession PnamTrainingSession;
typedef struct PnamTrainingSessionClocksV1 {
    uint64_t epoch,step,schedule_step,committed_epoch;
} PnamTrainingSessionClocksV1;
PNAM_PUBLIC PnamTrainingSession* pnam_training_session_create_v1(uint64_t epoch,uint64_t step,uint64_t schedule_step,int modern);
PNAM_PUBLIC void pnam_training_session_destroy_v1(PnamTrainingSession* session);
PNAM_PUBLIC int pnam_training_session_begin_v1(PnamTrainingSession* session,uint64_t epoch,uint64_t batches);
PNAM_PUBLIC int pnam_training_session_progress_v1(PnamTrainingSession* session,uint64_t done,uint64_t count,uint64_t rejected,PnamTrainingSessionClocksV1* clocks);
PNAM_PUBLIC int pnam_training_session_finish_v1(PnamTrainingSession* session,PnamTrainingSessionClocksV1* clocks);
PNAM_PUBLIC int pnam_training_session_commit_v1(PnamTrainingSession* session,uint64_t epoch,uint64_t step,uint64_t schedule_step);
/* Native checkpoint selection; candidates in chronological insertion order.
 * append=1 returns retained indices after adding the final candidate;
 * append=0 returns the selected index. Output capacity must be >= count. */
typedef struct PnamTrainingCandidateV1 {uint64_t epoch;double validation,train;} PnamTrainingCandidateV1;
PNAM_PUBLIC int pnam_training_selection_v1(const PnamTrainingCandidateV1* items,size_t count,int method,double alpha,int append,size_t* indices,size_t* retained);
/* Native telemetry: batch durations are passed per completed block, not per
 * iteration; restored history rows retain an opaque source index for legacy
 * JSON fields. NaN marks missing Train ESR and timing values. */
typedef struct PnamTrainingTelemetry PnamTrainingTelemetry;
typedef struct PnamTrainingHistoryRowV1 {
    uint64_t epoch,source_index;
    double full,lite,mean,train_full,train_lite;
} PnamTrainingHistoryRowV1;
typedef struct PnamTrainingTimingV1 {uint64_t batches;double seconds,rate,eta;} PnamTrainingTimingV1;
PNAM_PUBLIC PnamTrainingTelemetry* pnam_training_telemetry_create_v1(uint64_t batches,double seconds,
    const double* validations,size_t validation_count,const PnamTrainingHistoryRowV1* rows,size_t row_count);
PNAM_PUBLIC void pnam_training_telemetry_destroy_v1(PnamTrainingTelemetry* t);
PNAM_PUBLIC int pnam_training_telemetry_record_v1(PnamTrainingTelemetry* t,uint64_t count,double seconds);
PNAM_PUBLIC int pnam_training_telemetry_validation_v1(PnamTrainingTelemetry* t,double seconds);
PNAM_PUBLIC int pnam_training_telemetry_timing_v1(const PnamTrainingTelemetry* t,uint64_t remaining,uint64_t passes,PnamTrainingTimingV1* out);
PNAM_PUBLIC size_t pnam_training_telemetry_validation_count_v1(const PnamTrainingTelemetry* t);
PNAM_PUBLIC int pnam_training_telemetry_validations_v1(const PnamTrainingTelemetry* t,double* out,size_t count);
PNAM_PUBLIC int pnam_training_telemetry_append_v1(PnamTrainingTelemetry* t,uint64_t epoch,double full,double lite,double tf,double tl);
PNAM_PUBLIC int pnam_training_telemetry_late_v1(PnamTrainingTelemetry* t,int side,uint64_t epoch,double value,int* changed);
PNAM_PUBLIC size_t pnam_training_telemetry_history_count_v1(const PnamTrainingTelemetry* t);
PNAM_PUBLIC int pnam_training_telemetry_history_v1(const PnamTrainingTelemetry* t,PnamTrainingHistoryRowV1* out,size_t count,double* best_train);
PNAM_PUBLIC int pnam_training_telemetry_due_v1(uint64_t every,uint64_t epoch,uint64_t last,int method,int* due);
/* Worker file transactions. JSON byte input is already serialized by the caller.
 * publish reconstructs the best model from selected epoch snapshots; prune is
 * called only after the resume checkpoint and best model are durable. */
PNAM_PUBLIC int pnam_training_file_write_v1(const char* path,const char* data,size_t bytes);
PNAM_PUBLIC int pnam_training_file_candidate_v1(const char* directory,uint64_t epoch,const char* data,size_t bytes);
PNAM_PUBLIC int pnam_training_file_publish_v1(const char* directory,const char* destination,uint64_t full,uint64_t lite);
PNAM_PUBLIC int pnam_training_file_prune_v1(const char* directory,const uint64_t* retained,size_t count);
PNAM_PUBLIC int pnam_training_file_late_v1(const char* directory,uint64_t epoch,int side,double value);
/* Worker control protocol. A decision is latched for the current safe point.
 * Stage: 0 preparation/foreground validation, 1 batch, 2 epoch boundary,
 * 3 between members. Action: 0 none, 1 pause, 2 stop, 3 switch_device.
 * At a safe point drain requests completion of the native pending snapshot
 * before reporting interruption. The current incomplete epoch is not committed.
 * For static jobs callers may supply recovery-validated command/holds JSON. */
typedef struct PnamTrainingControl PnamTrainingControl;
typedef struct PnamTrainingControlDecisionV1 {int action,drain,interrupt,switch_device;} PnamTrainingControlDecisionV1;
PNAM_PUBLIC PnamTrainingControl* pnam_training_control_create_v1(const char* job,int static_members);
PNAM_PUBLIC void pnam_training_control_destroy_v1(PnamTrainingControl* control);
PNAM_PUBLIC int pnam_training_control_decide_v1(PnamTrainingControl* control,const PnamTrainingSession* session,
    uint64_t member,int stage,uint64_t limit,const char* command_json,const char* holds_json,PnamTrainingControlDecisionV1* decision);
PNAM_PUBLIC int pnam_training_control_epoch_target_v1(PnamTrainingControl* control,uint64_t fallback,uint64_t* target);
/* Export path is owned by the control until the next request or destruction.
 * Null means no unacknowledged request. Result refers to the captured ID, even
 * if the UI atomically publishes a newer request during export. */
PNAM_PUBLIC int pnam_training_control_export_request_v1(PnamTrainingControl* control,const char** path);
PNAM_PUBLIC int pnam_training_control_export_result_v1(PnamTrainingControl* control,int ok,const char* error);
/* Versioned training-state primitives. Scheduler IDs 0 constant, 1 epoch
 * exponential, 2 update exponential, 3 duration exponential, 4 cosine.
 * steps=0 selects the historical epoch-based duration recipe. Otherwise
 * epochs*steps is the planned number of attempted updates, not Adam's clock. */
PNAM_PUBLIC int pnam_training_rates_v1(int kind,double base,double factor,uint64_t stride,
    uint64_t epoch,uint64_t first_update,uint64_t epochs,uint64_t steps,double warmup,
    double* out,size_t count);
PNAM_PUBLIC int pnam_training_validate_weights_v1(const float* weights,size_t count);
PNAM_PUBLIC int pnam_training_validate_adam_v1(const float* weights,const float* first,
    const float* second,size_t count);
PNAM_PUBLIC int pnam_training_average_v1(float* average,const float* weights,size_t count,double rate);
// Owns two frozen training-side allocations. JSON describes the original
// tensor order and stable offsets; head scale and fixed anchor are excluded
// from Adam. Returned storage and metadata live until destroy.
typedef struct PnamTrainingModelLayout PnamTrainingModelLayout;
PNAM_PUBLIC PnamTrainingModelLayout* pnam_training_model_layout_create_v1(const char* template_json);
PNAM_PUBLIC PnamTrainingModelLayout* pnam_training_model_layout_clone_v1(const PnamTrainingModelLayout* layout);
PNAM_PUBLIC void pnam_training_model_layout_destroy_v1(PnamTrainingModelLayout* layout);
PNAM_PUBLIC int pnam_training_model_layout_info_v1(PnamTrainingModelLayout* layout,const char** json);
// JSON export is owned by the layout until the next export or destruction.
PNAM_PUBLIC int pnam_training_model_layout_export_v1(PnamTrainingModelLayout* layout,const char** json);
PNAM_PUBLIC int pnam_training_model_layout_storage_v1(PnamTrainingModelLayout* layout,size_t side,float** data,size_t* count);

// Live model weights are borrowed; the caller must keep them alive and stable.
// Mode: 0 off, 1 EMA, 2 SWA. Slots: 0 first moment, 1 second moment, 2 average.
// Moment slots are zero-initialized; average slots appear only after seeding/restore.
// All returned pointers remain valid until destroy; serialize accesses with training.
// The clock pointer is writable by native step EMA only.
typedef struct PnamTrainingBuffers PnamTrainingBuffers;
PNAM_PUBLIC PnamTrainingBuffers* pnam_training_buffers_create_v1(const float* const* weights,
    const size_t* sizes,size_t count,int mode,uint64_t epochs,int step_ema);
PNAM_PUBLIC void pnam_training_buffers_destroy_v1(PnamTrainingBuffers* buffers);
PNAM_PUBLIC int pnam_training_buffers_slot_v1(PnamTrainingBuffers* buffers,size_t index,int kind,float** out);
PNAM_PUBLIC int pnam_training_buffers_info_v1(PnamTrainingBuffers* buffers,size_t** clock,uint64_t* start,int* initialized);
PNAM_PUBLIC int pnam_training_buffers_restore_v1(PnamTrainingBuffers* buffers,uint64_t count,uint64_t limit);
PNAM_PUBLIC int pnam_training_buffers_initialize_step_v1(PnamTrainingBuffers* buffers);
PNAM_PUBLIC int pnam_training_buffers_update_v1(PnamTrainingBuffers* buffers,uint64_t epoch);

// Configure once. Group mask restricts independent Full/Lite groups only.
// counts has one entry per tensor when inactive_count is nonzero; spans are
// sorted [start,end) pairs. The returned views are read-only triples
// (global tensor, flat offset, length). Mutable clocks and guard slots are
// owned by the arena and remain valid until destroy; serialize with training.
PNAM_PUBLIC int pnam_training_buffers_policy_configure_v1(PnamTrainingBuffers* b,
    const size_t* groups,size_t tensors,unsigned mask,int restrict_groups,size_t inactive_count,
    const size_t* counts,const size_t* spans,size_t span_count,int guard_enabled);
PNAM_PUBLIC int pnam_training_buffers_policy_state_v1(PnamTrainingBuffers* b,
    int64_t** inactive,size_t* inactive_count,double** typical,size_t** seen,
    const size_t** views,size_t* view_count,int* masked);

/* C++ allocation for shared parameters and moments. Caller must retain an
 * owner for the lifetime of every non-owning view, then destroy exactly once. */
PNAM_PUBLIC float* pnam_training_storage_create(size_t count);
PNAM_PUBLIC void pnam_training_storage_destroy(float* data);

/* Execute scheduled homogeneous resident batches, preserving exact input order.
 * Stop after the time budget (at least one step); completed includes skipped
 * nonfinite gradients, while Adam's update number advances only on success. */
PNAM_PUBLIC int pnam_host_parametric_run_schedule(PnamHostParametric* session,
    const size_t* captures, const uint32_t* positions, const double* rates,
    size_t batches, size_t first_step, double seconds, double decay,
    double clip, int adamw, size_t* completed, size_t* skipped);


typedef struct PnamHostCpu PnamHostCpu;
/* Full native CPU training session; capture buffers and checkpoint views
 * are retained by the caller. Mode is 0 static, 1 HyperA2, 2 FiLM. */
typedef struct PnamFirFft PnamFirFft;
PNAM_PUBLIC PnamFirFft* pnam_fir_fft_create(size_t frames, size_t taps);
PNAM_PUBLIC void pnam_fir_fft_destroy(PnamFirFft* session);
PNAM_PUBLIC int pnam_fir_fft_forward(PnamFirFft* session,const float* raw,const float* tail,float* output);
PNAM_PUBLIC int pnam_fir_fft_backward(PnamFirFft* session,const float* gradient,float* raw_gradient,float* tail_gradient);
PNAM_PUBLIC PnamHostCpu* pnam_host_cpu_create(int frames, int batch, int workers,
    const int* channels, const float* scales, int activation, int mode,
    const PnamHyper* lite, const PnamHyper* full, const PnamFilm* film,
    int reuse, int fast_fft, float floor_dbfs, int residual, int convergence,
    size_t spectral_cache_budget, int check_nonfinite, int wide_when_clipped);
PNAM_PUBLIC int pnam_host_cpu_options(PnamHostCpu* session,int deterministic,int ir_taps,int fft_ir);
PNAM_PUBLIC void pnam_host_cpu_destroy(PnamHostCpu* session);
PNAM_PUBLIC int pnam_host_cpu_bind(PnamHostCpu* session, int group,
    float* const* params, float* const* moments, float* const* variances,
    const size_t* sizes, size_t count, const float* contiguous);
PNAM_PUBLIC int pnam_host_cpu_capture(PnamHostCpu* session, size_t index,
    const float* input, const float* target, size_t max_start,
    const float* controls, size_t control_count, const float* coefficients);
PNAM_PUBLIC int pnam_host_cpu_capture_ex(PnamHostCpu* session, size_t index,
    const float* input, const float* target, size_t max_start,
    const float* controls, size_t control_count, const float* coefficients,
    int dynamic_loss, double floor_dbfs, double level_weight);
PNAM_PUBLIC int pnam_host_cpu_step(PnamHostCpu* session, size_t capture,
    const uint32_t* positions, size_t count, size_t step, double audio_rate,
    double hyper_rate, double decay, double clip, int use_clip, int adamw);

/* The host supplies its checkpoint-compatible RNG, not the batch policy.
 * permutation contains the shuffled window indices, starts/counts the
 * shuffled batches. The caller allocates all arrays (max sum(lengths)).
 * A shuffle callback may report failure; its borrowed buffer is valid only
 * during that call. */
typedef int (*PnamTrainingShuffle)(size_t*, size_t, void*);
PNAM_PUBLIC int pnam_training_batch_plan(const size_t* lengths, size_t captures,
    size_t batch, int drop_last, PnamTrainingShuffle shuffle, void* context,
    size_t* permutation, size_t* starts, size_t* counts, size_t* total);
/* Seeded native planner. Entropy is a nonempty array of little-endian uint32
 * words (zero is one zero word). Synthetic flags are per capture. Capacity
 * is the length of EACH output array, at least sum(lengths). permutation is
 * the independently shuffled per-capture order (legacy mutable chunks);
 * indices is the concatenated final batches, counts has *total entries.
 * All indices refer to the caller's original flattened windows. */
PNAM_PUBLIC int pnam_training_batch_plan_seeded_v1(const size_t* lengths,size_t captures,
    const uint8_t* synthetic,size_t batch,int drop_last,size_t combinations,
    const uint32_t* entropy,size_t entropy_count,size_t capacity,
    size_t* permutation,size_t* indices,size_t* counts,size_t* total);
/* Callback returns 1 to proceed, 0 to stop, or <0 on host error.
 * Loop return 1 denotes an orderly interruption, 0 normal completion. */
typedef int (*PnamTrainingEpochCallback)(size_t, void*);
PNAM_PUBLIC int pnam_training_epoch_loop(size_t start, PnamTrainingEpochCallback should_run,
    PnamTrainingEpochCallback execute, void* context);
/* The C++ dispatcher owns the per-epoch batch cursor. Native-compatible runs
 * execute without entering the host; other batches invoke the fallback.
 * The poll callback runs before the first block and at most every 250 ms.
 * Fallback must write accepted=0 or 1. Native completion reports wall time,
 * completed (including skips), and skipped. A null session is CPU/fallback.
 * Nonresident captures are marked SIZE_MAX. */
typedef int (*PnamTrainingPoll)(size_t, void*);
typedef int (*PnamTrainingFallback)(size_t, size_t*, void*);
typedef int (*PnamTrainingNativeProgress)(size_t, size_t, size_t, double, void*);
// Optional native optimizer masks, legacy scheduler policy and profiling.
// Consecutive groups of windows may reference different captures. One Adam update.
PNAM_PUBLIC int pnam_host_mixed_levels(PnamHostParametric* gpu,PnamHostCpu* cpu,const float* levels,size_t count);
PNAM_PUBLIC int pnam_host_training_policy(PnamHostParametric* gpu,PnamHostCpu* cpu,
    const size_t* live,const size_t* shadow,const size_t* sizes,const size_t* groups,size_t count,
    size_t stepsPerEpoch,size_t* updates,double* typical,size_t* seen);
PNAM_PUBLIC int pnam_host_mixed_step(PnamHostParametric* gpu,PnamHostCpu* cpu,const size_t* captures,
        const uint32_t* positions,size_t count,size_t step,double audioRate,double hyperRate,
        double decay,double clip,int use_clip,int adamw);
PNAM_PUBLIC int pnam_host_training_views(PnamHostParametric* gpu,PnamHostCpu* cpu,const size_t* indices,
    const size_t* offsets,const size_t* lengths,size_t count);
PNAM_PUBLIC int pnam_host_training_options(PnamHostParametric* gpu,PnamHostCpu* cpu,
    int legacy_clock,int strict_finite,int profiling,unsigned mask,int clip_zero,int scalar_arithmetic);
PNAM_PUBLIC int pnam_host_cpu_times(PnamHostCpu* session,double* totals,int reset);
PNAM_PUBLIC const char* pnam_host_gpu_profile_at(PnamHostParametric* session,size_t index,double* total_ms,size_t* batches);
PNAM_PUBLIC void pnam_host_gpu_profile_reset(PnamHostParametric* session);
PNAM_PUBLIC int pnam_training_batch_loop(PnamHostParametric* session, PnamHostCpu* cpu,
    const size_t* captures, const uint32_t* positions, const double* rates,
    size_t total, size_t batch, size_t first_step, double decay, double clip, int use_clip, int adamw,
    PnamTrainingPoll poll, PnamTrainingFallback fallback, PnamTrainingNativeProgress progress,
    void* context);

PNAM_PUBLIC int pnam_host_parametric_times(PnamHostParametric* session, double* totals, int reset);

// Single coordinator owns the handle; internal heartbeat is synchronized.
// Returned UTF-8 strings are valid until the next corresponding read.
typedef struct PnamTrainingProgress PnamTrainingProgress;
PNAM_PUBLIC PnamTrainingProgress* pnam_training_progress_create_v1(const char* path,const char* initial,double origin);
PNAM_PUBLIC void pnam_training_progress_destroy_v1(PnamTrainingProgress* p);
PNAM_PUBLIC int pnam_training_progress_start_v1(PnamTrainingProgress* p);
PNAM_PUBLIC int pnam_training_progress_update_v1(PnamTrainingProgress* p,const char* changes);
PNAM_PUBLIC int pnam_training_progress_get_v1(PnamTrainingProgress* p,const char* key,const char** out);
PNAM_PUBLIC int pnam_training_progress_warning_v1(PnamTrainingProgress* p,const char** out);
PNAM_PUBLIC int pnam_training_progress_stop_v1(PnamTrainingProgress* p,int flush);

#ifdef __cplusplus
}
#endif



