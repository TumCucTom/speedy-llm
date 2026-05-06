// microGPT inference, multi-threaded C, batch=1, NEON-optimized fp32.
// Same model as bench_c.c but with pthreads for parallelism.
// Each thread runs its own independent token stream with private KV cache + RNG.
//
// build: clang -O3 -march=native -ffast-math -lpthread bench_c_mt.c -o bench_c_mt
// run:   ./bench_c_mt [N_TOKENS] [WARMUP] [N_THREADS]

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <pthread.h>
#include <arm_neon.h>

#define VOCAB 27
#define BLOCK 16
#define EMBD 16
#define HEAD 4
#define HD 4
#define MLP_H 64
#define BOS 26
#define TEMP 0.5f

// Weight offsets in the flat fp32 buffer (in #floats).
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

// Weights are shared-read-only across threads — one copy in L2/L3, shared by all cores.
static float W[TOTAL];

// Per-thread scratch
typedef struct {
    float *K;
    float *V;
    int tok;
    int pos;
    uint32_t rng_state;
    long tokens_done;
} thread_ctx_t;

// xorshift32 RNG
static inline uint32_t xrand(uint32_t *state) {
    uint32_t x = *state;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    *state = x;
    return x;
}
static inline float urand(uint32_t *state) {
    return (xrand(state) >> 8) * (1.0f / (1u << 24));
}

// y = W @ x where W is (R, EMBD=16) row-major.
static inline void matvec_16in(const float *Wm, const float *x, float *y, int R) {
    float32x4_t x0 = vld1q_f32(x +  0);
    float32x4_t x1 = vld1q_f32(x +  4);
    float32x4_t x2 = vld1q_f32(x +  8);
    float32x4_t x3 = vld1q_f32(x + 12);
    for (int r = 0; r < R; r++) {
        const float *wr = Wm + r * EMBD;
        float32x4_t a = vmulq_f32(vld1q_f32(wr +  0), x0);
        a = vfmaq_f32(a, vld1q_f32(wr +  4), x1);
        a = vfmaq_f32(a, vld1q_f32(wr +  8), x2);
        a = vfmaq_f32(a, vld1q_f32(wr + 12), x3);
        y[r] = vaddvq_f32(a);
    }
}

// y = W @ x where W is (EMBD=16, MLP_H=64) row-major.
static inline void matvec_mlp_out(const float *Wm, const float *x, float *y) {
    for (int r = 0; r < EMBD; r++) {
        const float *wr = Wm + r * MLP_H;
        float32x4_t a0 = vmulq_f32(vld1q_f32(wr +  0),  vld1q_f32(x +  0));
        float32x4_t a1 = vmulq_f32(vld1q_f32(wr +  4),  vld1q_f32(x +  4));
        float32x4_t a2 = vmulq_f32(vld1q_f32(wr +  8),  vld1q_f32(x +  8));
        float32x4_t a3 = vmulq_f32(vld1q_f32(wr + 12),  vld1q_f32(x + 12));
        a0 = vfmaq_f32(a0, vld1q_f32(wr + 16), vld1q_f32(x + 16));
        a1 = vfmaq_f32(a1, vld1q_f32(wr + 20), vld1q_f32(x + 20));
        a2 = vfmaq_f32(a2, vld1q_f32(wr + 24), vld1q_f32(x + 24));
        a3 = vfmaq_f32(a3, vld1q_f32(wr + 28), vld1q_f32(x + 28));
        a0 = vfmaq_f32(a0, vld1q_f32(wr + 32), vld1q_f32(x + 32));
        a1 = vfmaq_f32(a1, vld1q_f32(wr + 36), vld1q_f32(x + 36));
        a2 = vfmaq_f32(a2, vld1q_f32(wr + 40), vld1q_f32(x + 40));
        a3 = vfmaq_f32(a3, vld1q_f32(wr + 44), vld1q_f32(x + 44));
        a0 = vfmaq_f32(a0, vld1q_f32(wr + 48), vld1q_f32(x + 48));
        a1 = vfmaq_f32(a1, vld1q_f32(wr + 52), vld1q_f32(x + 52));
        a2 = vfmaq_f32(a2, vld1q_f32(wr + 56), vld1q_f32(x + 56));
        a3 = vfmaq_f32(a3, vld1q_f32(wr + 60), vld1q_f32(x + 60));
        y[r] = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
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

// Manual 4-element dot product (vdotq_f32 not available on Apple Silicon NEON)
static inline float neon_vdot(const float *a, const float *b) {
    float32x4_t va = vld1q_f32(a);
    float32x4_t vb = vld1q_f32(b);
    return vaddvq_f32(vmulq_f32(va, vb));
}

static inline int sample_probs(const float *p, uint32_t *rng) {
    float r = urand(rng);
    float c = 0.0f;
    for (int i = 0; i < VOCAB - 1; i++) {
        c += p[i];
        if (r < c) return i;
    }
    return VOCAB - 1;
}

static inline int step(thread_ctx_t *ctx) {
    float x[EMBD] __attribute__((aligned(16)));
    float xr[EMBD] __attribute__((aligned(16)));
    float q[EMBD] __attribute__((aligned(16)));
    float k[EMBD] __attribute__((aligned(16)));
    float v[EMBD] __attribute__((aligned(16)));
    float h[MLP_H] __attribute__((aligned(16)));
    float head_out[EMBD] __attribute__((aligned(16)));
    float logits[VOCAB];

    const float *wte = W + OFF_WTE + ctx->tok * EMBD;
    const float *wpe = W + OFF_WPE + ctx->pos * EMBD;
    for (int i = 0; i < EMBD; i += 4) {
        vst1q_f32(x + i, vaddq_f32(vld1q_f32(wte + i), vld1q_f32(wpe + i)));
    }

    memcpy(xr, x, sizeof(x));
    rmsnorm(x);

    matvec_16in(W + OFF_WQ, x, q, EMBD);
    matvec_16in(W + OFF_WK, x, k, EMBD);
    matvec_16in(W + OFF_WV, x, v, EMBD);

    memcpy(ctx->K + ctx->pos * EMBD, k, sizeof(k));
    memcpy(ctx->V + ctx->pos * EMBD, v, sizeof(v));

    const float scale = 1.0f / 2.0f;
    int t_n = ctx->pos + 1;
    for (int hi = 0; hi < HEAD; hi++) {
        float *qh = q + hi * HD;
        float al[BLOCK];
        float maxl = -1e30f;
        for (int t = 0; t < t_n; t++) {
            const float *kh = ctx->K + t * EMBD + hi * HD;
            float dot = neon_vdot(qh, kh);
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
            const float *vh = ctx->V + t * EMBD + hi * HD;
            o0 += w * vh[0]; o1 += w * vh[1]; o2 += w * vh[2]; o3 += w * vh[3];
        }
        head_out[hi*HD+0] = o0; head_out[hi*HD+1] = o1;
        head_out[hi*HD+2] = o2; head_out[hi*HD+3] = o3;
    }

    matvec_16in(W + OFF_WO, head_out, x, EMBD);
    for (int i = 0; i < EMBD; i += 4) {
        vst1q_f32(x + i, vaddq_f32(vld1q_f32(x + i), vld1q_f32(xr + i)));
    }

    memcpy(xr, x, sizeof(x));
    rmsnorm(x);

    matvec_16in(W + OFF_W1, x, h, MLP_H);
    for (int i = 0; i < MLP_H; i += 4) {
        float32x4_t z = vld1q_f32(h + i);
        vst1q_f32(h + i, vmaxq_f32(z, vdupq_n_f32(0.0f)));
    }
    matvec_mlp_out(W + OFF_W2, h, x);
    for (int i = 0; i < EMBD; i += 4) {
        vst1q_f32(x + i, vaddq_f32(vld1q_f32(x + i), vld1q_f32(xr + i)));
    }

    matvec_16in(W + OFF_LM, x, logits, VOCAB);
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

    return sample_probs(logits, &ctx->rng_state);
}

static void *worker(void *arg) {
    thread_ctx_t *ctx = (thread_ctx_t *)arg;

    // Warmup (no timing)
    for (long i = 0; i < 100000; i++) {
        if (ctx->pos >= BLOCK) { ctx->tok = BOS; ctx->pos = 0; }
        int nxt = step(ctx);
        if (nxt == BOS) { ctx->tok = BOS; ctx->pos = 0; }
        else { ctx->tok = nxt; ctx->pos++; }
    }

    // Timed work
    long emitted = 0;
    for (long i = 0; i < 2000000; i++) {
        if (ctx->pos >= BLOCK) { ctx->tok = BOS; ctx->pos = 0; }
        int nxt = step(ctx);
        emitted++;
        if (nxt == BOS) { ctx->tok = BOS; ctx->pos = 0; }
        else { ctx->tok = nxt; ctx->pos++; }
    }

    ctx->tokens_done = emitted;
    return NULL;
}

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

int main(int argc, char **argv) {
    int n_threads = (argc > 3) ? atoi(argv[3]) : 10;
    if (n_threads < 1) n_threads = 1;
    if (n_threads > 64) n_threads = 64;

    // Load weights once — shared across threads via L2/L3
    FILE *f = fopen("assets/weights_fp32.bin", "rb");
    if (!f) { perror("assets/weights_fp32.bin"); exit(1); }
    if (fread(W, sizeof(float), TOTAL, f) != TOTAL) { fprintf(stderr, "short read\n"); exit(1); }
    fclose(f);

    // Allocate per-thread state
    thread_ctx_t *ctxs = calloc(n_threads, sizeof(thread_ctx_t));
    pthread_t *threads = calloc(n_threads, sizeof(pthread_t));

    for (int t = 0; t < n_threads; t++) {
        ctxs[t].K = calloc(BLOCK * EMBD, sizeof(float));
        ctxs[t].V = calloc(BLOCK * EMBD, sizeof(float));
        ctxs[t].tok = BOS;
        ctxs[t].pos = 0;
        ctxs[t].rng_state = 42 + t * 999;
        ctxs[t].tokens_done = 0;
    }

    for (int t = 0; t < n_threads; t++) {
        pthread_create(&threads[t], NULL, worker, &ctxs[t]);
    }

    double t0 = now_sec();
    for (int t = 0; t < n_threads; t++) {
        pthread_join(threads[t], NULL);
    }
    double t1 = now_sec();

    long total = 0;
    for (int t = 0; t < n_threads; t++) {
        total += ctxs[t].tokens_done;
    }

    double rate = total / (t1 - t0);
    printf("  c fp32+NEON %d thr             %14.0f tok/sec\n", n_threads, rate);

    for (int t = 0; t < n_threads; t++) {
        free(ctxs[t].K);
        free(ctxs[t].V);
    }
    free(ctxs);
    free(threads);

    return 0;
}