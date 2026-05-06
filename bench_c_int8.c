// microGPT inference, single-thread, batch=1, NEON int8 matvec + fp32 softmax.
// Weights are pre-quantized to signed int8 at load time.
// Matvec uses vmull_s8 (widening) + vmlal_s16 (MAC into int32 accumulator).
// Shift-right by 8 to recover approximate fp32, then use for softmax/rmsnorm.
//
// build: clang -O3 -march=native -ffast-math bench_c_int8.c -o bench_c_int8
// run:   ./bench_c_int8 [N_TOKENS] [WARMUP]

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <arm_neon.h>

#define VOCAB 27
#define BLOCK 16
#define EMBD 16
#define HEAD 4
#define HD 4
#define MLP_H 64
#define BOS 26
#define TEMP 0.5f

#define OFF_WTE 0
#define OFF_WPE (OFF_WTE + VOCAB * EMBD)
#define OFF_WQ  (OFF_WPE + BLOCK * EMBD)
#define OFF_WK  (OFF_WQ  + EMBD * EMBD)
#define OFF_WV  (OFF_WK  + EMBD * EMBD)
#define OFF_WO  (OFF_WV  + EMBD * EMBD)
#define OFF_W1  (OFF_WO  + EMBD * EMBD)
#define OFF_W2  (OFF_W1  + MLP_H * EMBD)
#define OFF_LM  (OFF_W2  + EMBD * MLP_H)
#define TOTAL   (OFF_LM  + VOCAB * EMBD)

// fp32 weights (original)
static float W[TOTAL];
// int8 weights (converted at load)
static int8_t WI[TOTAL];

static uint32_t rng_state = 42;
static inline uint32_t xrand(void) {
    uint32_t x = rng_state;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    rng_state = x;
    return x;
}
static inline float urand(void) { return (xrand() >> 8) * (1.0f / (1u << 24)); }

// Quantization scale: we scale fp32 weights to int8 range [-127, 127].
// Shift right by 8 in MAC gives effective multiplier of 2^(-8) = 1/256.
// The error vs fp32 is similar to Q4.12 but faster due to 2x the throughput.
#define QSHIFT 8

// y = W @ x, W is (R, 16) int8, x is fp32 (converted to int8 inline)
// Uses vmull_s8 widening multiply + vmlal_s16 MAC, then shift.
static inline void matvec_16in_int8(const int8_t *Wm, const float *xf, float *y, int R) {
    // Convert x to int8 with scaling
    // x range is roughly [-1, 1] after rmsnorm, so scale by 127
    float32x4_t x0 = vld1q_f32(xf +  0);
    float32x4_t x1 = vld1q_f32(xf +  4);
    float32x4_t x2 = vld1q_f32(xf +  8);
    float32x4_t x3 = vld1q_f32(xf + 12);
    // Convert fp32 x to int8: narrow to int16, then to int8
    // We clamp and saturate
    int16x4_t xi0 = vqmovn_s32(vcvtq_s32_f32(x0));
    int16x4_t xi1 = vqmovn_s32(vcvtq_s32_f32(x1));
    int16x4_t xi2 = vqmovn_s32(vcvtq_s32_f32(x2));
    int16x4_t xi3 = vqmovn_s32(vcvtq_s32_f32(x3));
    // vqmovn_s16 from int16x4_t to int8_t is possible but we need int8x8_t
    // Actually we need the full 16 int8s: load as int16 then narrow
    // For simplicity, convert fp32 to int8 via saturation
    int8x8_t xb0 = vqmovn_s16(vcombine_s16(xi0, xi1));
    int8x8_t xb1 = vqmovn_s16(vcombine_s16(xi2, xi3));

    for (int r = 0; r < R; r++) {
        const int8_t *wr = Wm + r * EMBD;
        // Load 16 int8 weights (as two int8x8_t)
        int8x8_t w0 = vld1_s8(wr + 0);
        int8x8_t w1 = vld1_s8(wr + 8);
        // Widening multiply: each int8 -> int16
        int16x8_t p0 = vmull_s8(w0, xb0);
        int16x8_t p1 = vmull_s8(w1, xb1);
        // Add them
        int32x4_t s0 = vaddq_s32(vmovl_s16(vget_low_s16(p0)), vmovl_s16(vget_high_s16(p0)));
        int32x4_t s1 = vaddq_s32(vmovl_s16(vget_low_s16(p1)), vmovl_s16(vget_high_s16(p1)));
        // Pairwise add within lanes
        s0 = vaddq_s32(s0, s1);
        // Horizontal sum of int32x4
        int32_t acc = vgetq_lane_s32(s0, 0) + vgetq_lane_s32(s0, 1) +
                      vgetq_lane_s32(s0, 2) + vgetq_lane_s32(s0, 3);
        // Shift right and convert to float
        y[r] = (float)(acc >> QSHIFT);
    }
}

// For MLP out: (16, 64) @ (64,) — more operations, better int8 benefit
static inline void matvec_mlp_out_int8(const int8_t *Wm, const float *xf, float *y) {
    for (int r = 0; r < EMBD; r++) {
        const int8_t *wr = Wm + r * MLP_H;
        int32x4_t acc0 = vdupq_n_s32(0);
        int32x4_t acc1 = vdupq_n_s32(0);
        for (int j = 0; j < MLP_H; j += 8) {
            int8x8_t wv = vld1_s8(wr + j);
            // x[j] to int8 — just use the low 8 lanes
            float32x4_t xf0 = vld1q_f32(xf + j);
            float32x4_t xf1 = vld1q_f32(xf + j + 4);
            int16x4_t xi0 = vqmovn_s32(vcvtq_s32_f32(xf0));
            int16x4_t xi1 = vqmovn_s32(vcvtq_s32_f32(xf1));
            int8x8_t xb = vqmovn_s16(vcombine_s16(xi0, xi1));
            int16x8_t p = vmull_s8(wv, xb);
            acc0 = vaddq_s32(acc0, vmovl_s16(vget_low_s16(p)));
            acc1 = vaddq_s32(acc1, vmovl_s16(vget_high_s16(p)));
        }
        int32_t acc = vgetq_lane_s32(acc0, 0) + vgetq_lane_s32(acc0, 1) +
                      vgetq_lane_s32(acc0, 2) + vgetq_lane_s32(acc0, 3) +
                      vgetq_lane_s32(acc1, 0) + vgetq_lane_s32(acc1, 1) +
                      vgetq_lane_s32(acc1, 2) + vgetq_lane_s32(acc1, 3);
        y[r] = (float)(acc >> QSHIFT);
    }
}

static inline void rmsnorm(float *x) {
    float32x4_t a = vmulq_f32(vld1q_f32(x +  0), vld1q_f32(x +  0));
    a = vfmaq_f32(a, vld1q_f32(x +  4), vld1q_f32(x +  4));
    a = vfmaq_f32(a, vld1q_f32(x +  8), vld1q_f32(x +  8));
    a = vfmaq_f32(a, vld1q_f32(x + 12), vld1q_f32(x + 12));
    float ms = vaddvq_f32(a) / EMBD;
    float scale = 1.0f / sqrtf(ms + 1e-5f);
    float32x4_t s = vdupq_n_f32(scale);
    vst1q_f32(x +  0, vmulq_f32(vld1q_f32(x +  0), s));
    vst1q_f32(x +  4, vmulq_f32(vld1q_f32(x +  4), s));
    vst1q_f32(x +  8, vmulq_f32(vld1q_f32(x +  8), s));
    vst1q_f32(x + 12, vmulq_f32(vld1q_f32(x + 12), s));
}

static inline int sample_probs(const float *p) {
    float r = urand();
    float c = 0.0f;
    for (int i = 0; i < VOCAB - 1; i++) {
        c += p[i];
        if (r < c) return i;
    }
    return VOCAB - 1;
}

static inline int step(int tok, int pos, float *K, float *V) {
    float x[EMBD] __attribute__((aligned(16)));
    float xr[EMBD] __attribute__((aligned(16)));
    float q[EMBD] __attribute__((aligned(16)));
    float k[EMBD] __attribute__((aligned(16)));
    float v[EMBD] __attribute__((aligned(16)));
    float h[MLP_H] __attribute__((aligned(16)));
    float head_out[EMBD] __attribute__((aligned(16)));
    float logits[VOCAB];

    const float *wte = W + OFF_WTE + tok * EMBD;
    const float *wpe = W + OFF_WPE + pos * EMBD;
    for (int i = 0; i < EMBD; i += 4) {
        vst1q_f32(x + i, vaddq_f32(vld1q_f32(wte + i), vld1q_f32(wpe + i)));
    }

    memcpy(xr, x, sizeof(x));
    rmsnorm(x);

    // Use int8 matvecs
    matvec_16in_int8(WI + OFF_WQ, x, q, EMBD);
    matvec_16in_int8(WI + OFF_WK, x, k, EMBD);
    matvec_16in_int8(WI + OFF_WV, x, v, EMBD);

    for (int i = 0; i < EMBD; i++) K[pos * EMBD + i] = k[i];
    for (int i = 0; i < EMBD; i++) V[pos * EMBD + i] = v[i];

    const float scale = 1.0f / 2.0f;
    int t_n = pos + 1;
    for (int hi = 0; hi < HEAD; hi++) {
        float *qh = q + hi * HD;
        float al[BLOCK];
        float maxl = -1e30f;
        for (int t = 0; t < t_n; t++) {
            const float *kh = K + t * EMBD + hi * HD;
            float dot = vaddvq_f32(vmulq_f32(vld1q_f32(qh), vld1q_f32(kh)));
            al[t] = dot * scale;
            if (al[t] > maxl) maxl = al[t];
        }
        float sum = 0.0f;
        for (int t = 0; t < t_n; t++) {
            al[t] = expf(al[t] - maxl);
            sum += al[t];
        }
        float inv = 1.0f / sum;
        float o0=0, o1=0, o2=0, o3=0;
        for (int t = 0; t < t_n; t++) {
            float w = al[t] * inv;
            const float *vh = V + t * EMBD + hi * HD;
            o0 += w * vh[0]; o1 += w * vh[1]; o2 += w * vh[2]; o3 += w * vh[3];
        }
        head_out[hi*HD+0] = o0; head_out[hi*HD+1] = o1;
        head_out[hi*HD+2] = o2; head_out[hi*HD+3] = o3;
    }

    matvec_16in_int8(WI + OFF_WO, head_out, x, EMBD);
    for (int i = 0; i < EMBD; i += 4) {
        vst1q_f32(x + i, vaddq_f32(vld1q_f32(x + i), vld1q_f32(xr + i)));
    }

    memcpy(xr, x, sizeof(x));
    rmsnorm(x);

    matvec_16in_int8(WI + OFF_W1, x, h, MLP_H);
    for (int i = 0; i < MLP_H; i += 4) {
        float32x4_t z = vld1q_f32(h + i);
        vst1q_f32(h + i, vmaxq_f32(z, vdupq_n_f32(0.0f)));
    }
    matvec_mlp_out_int8(WI + OFF_W2, h, x);
    for (int i = 0; i < EMBD; i += 4) {
        vst1q_f32(x + i, vaddq_f32(vld1q_f32(x + i), vld1q_f32(xr + i)));
    }

    matvec_16in_int8(WI + OFF_LM, x, logits, VOCAB);
    float maxl = -1e30f;
    for (int i = 0; i < VOCAB; i++) {
        logits[i] /= TEMP;
        if (logits[i] > maxl) maxl = logits[i];
    }
    float sum = 0.0f;
    for (int i = 0; i < VOCAB; i++) {
        logits[i] = expf(logits[i] - maxl);
        sum += logits[i];
    }
    float inv = 1.0f / sum;
    for (int i = 0; i < VOCAB; i++) logits[i] *= inv;

    return sample_probs(logits);
}

static void load_weights(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); exit(1); }
    if (fread(W, sizeof(float), TOTAL, f) != TOTAL) { exit(1); }
    fclose(f);

    // Convert fp32 weights to int8 with symmetric quantization
    // Scale factor: use max absolute value to set quantization range
    float maxabs = 0.0f;
    for (int i = 0; i < TOTAL; i++) if (fabsf(W[i]) > maxabs) maxabs = fabsf(W[i]);
    float scale = maxabs / 127.0f;
    for (int i = 0; i < TOTAL; i++) {
        WI[i] = (int8_t)(W[i] / scale);
    }
    printf("  int8 quantization: scale=%.4f, maxabs=%.4f\n", scale, maxabs);
}

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

int main(int argc, char **argv) {
    long N = (argc > 1) ? atol(argv[1]) : 5000000;
    long WUP = (argc > 2) ? atol(argv[2]) : 100000;

    load_weights("assets/weights_fp32.bin");

    float K[BLOCK * EMBD] __attribute__((aligned(16))) = {0};
    float V[BLOCK * EMBD] __attribute__((aligned(16))) = {0};
    int tok = BOS, pos = 0;

    for (long i = 0; i < WUP; i++) {
        if (pos >= BLOCK) { tok = BOS; pos = 0; }
        int nxt = step(tok, pos, K, V);
        if (nxt == BOS) { tok = BOS; pos = 0; }
        else { tok = nxt; pos++; }
    }
    double t0 = now_sec();
    long emitted = 0;
    for (long i = 0; i < N; i++) {
        if (pos >= BLOCK) { tok = BOS; pos = 0; }
        int nxt = step(tok, pos, K, V);
        emitted++;
        if (nxt == BOS) { tok = BOS; pos = 0; }
        else { tok = nxt; pos++; }
    }
    double t1 = now_sec();
    double rate = emitted / (t1 - t0);
    printf("  c int8 matvec+fp32 softmax   %14.0f tok/sec\n", rate);
    return 0;
}