/* Inference for Llama-2 Transformer model in pure C */

#include <stdio.h>
#include <stdlib.h>
#include <ctype.h>
#include <time.h>
#include <math.h>
#include <string.h>
#include <fcntl.h>
#include <stdint.h>
#include <limits.h>
#include <sys/stat.h>
#if defined _WIN32
    #include "win.h"
#else
    #include <unistd.h>
    #include <sys/mman.h>
#endif
#ifdef __AVX2__
#include <immintrin.h>
#endif
// ----------------------------------------------------------------------------
// Transformer model

typedef struct {
    int dim; // transformer dimension
    int hidden_dim; // for ffn layers
    int n_layers; // number of layers
    int n_heads; // number of query heads
    int n_kv_heads; // number of key/value heads (can be < query heads because of multiquery)
    int vocab_size; // vocabulary size, usually 256 (byte-level)
    int seq_len; // max sequence length
} Config;

#include "engine_checks.h"

typedef struct {
    // token embedding table
    float* token_embedding_table;    // (vocab_size, dim)
    // weights for rmsnorms
    float* rms_att_weight; // (layer, dim) rmsnorm weights
    float* rms_ffn_weight; // (layer, dim)
    // weights for matmuls. note dim == n_heads * head_size
    float* wq; // (layer, dim, n_heads * head_size)
    float* wk; // (layer, dim, n_kv_heads * head_size)
    float* wv; // (layer, dim, n_kv_heads * head_size)
    float* wo; // (layer, n_heads * head_size, dim)
    // weights for ffn
    float* w1; // (layer, hidden_dim, dim)
    float* w2; // (layer, dim, hidden_dim)
    float* w3; // (layer, hidden_dim, dim)
    // final rmsnorm
    float* rms_final_weight; // (dim,)
    // (optional) classifier weights for the logits, on the last layer
    float* wcls;
} TransformerWeights;

typedef struct {
    // current wave of activations
    float *x; // activation at current time stamp (dim,)
    float *xb; // same, but inside a residual branch (dim,)
    float *xb2; // an additional buffer just for convenience (dim,)
    float *hb; // buffer for hidden dimension in the ffn (hidden_dim,)
    float *hb2; // buffer for hidden dimension in the ffn (hidden_dim,)
    float *q; // query (dim,)
    float *k; // key (dim,)
    float *v; // value (dim,)
    float *att; // buffer for scores/attention values (n_heads, seq_len)
    float *rope_cos, *rope_sin;
    int rope_half;
    float *logits; // output logits
    // kv cache
    float* key_cache;   // (layer, seq_len, dim)
    float* value_cache; // (layer, seq_len, dim)
} RunState;

typedef struct {
    Config config; // the hyperparameters of the architecture (the blueprint)
    TransformerWeights weights; // the weights of the model
    RunState state; // buffers for the "wave" of activations in the forward pass
    // some more state needed to properly clean up the memory mapping (sigh)
    int fd; // file descriptor for memory mapping
    float* data; // memory mapped data pointer
    ssize_t file_size; // size of the checkpoint file in bytes
} Transformer;

// Allocate aligned memory for SIMD; falls back to malloc on failure.
static void* aligned_calloc(size_t count, size_t size) {
    size_t total = count * size;
    void *ptr = NULL;
#if defined(_WIN32)
    ptr = _aligned_malloc(total, 64);
    if (ptr) memset(ptr, 0, total);
#else
    if (posix_memalign(&ptr, 64, total) != 0) ptr = NULL;
    if (ptr) memset(ptr, 0, total);
#endif
    return ptr;
}

static void aligned_free(void *ptr) {
#if defined(_WIN32)
    _aligned_free(ptr);
#else
    free(ptr);
#endif
}

void malloc_run_state(RunState* s, Config* p) {
    int kv_dim = (p->dim * p->n_kv_heads) / p->n_heads;
    s->x = aligned_calloc(p->dim, sizeof(float));
    s->xb = aligned_calloc(p->dim, sizeof(float));
    s->xb2 = aligned_calloc(p->dim, sizeof(float));
    s->hb = aligned_calloc(p->hidden_dim, sizeof(float));
    s->hb2 = aligned_calloc(p->hidden_dim, sizeof(float));
    s->q = aligned_calloc(p->dim, sizeof(float));
    // Every KV entry is written before attention reads it. Avoid touching
    // the entire context at startup for a short request.
    s->key_cache = calloc((size_t)p->n_layers * p->seq_len * kv_dim, sizeof(float));
    s->value_cache = calloc((size_t)p->n_layers * p->seq_len * kv_dim, sizeof(float));
    s->att = aligned_calloc((size_t)p->n_heads * p->seq_len, sizeof(float));
    s->logits = aligned_calloc(p->vocab_size, sizeof(float));
    int head_size = p->dim / p->n_heads;
    s->rope_half = head_size / 2;
    s->rope_cos = aligned_calloc((size_t)p->seq_len * s->rope_half, sizeof(float));
    s->rope_sin = aligned_calloc((size_t)p->seq_len * s->rope_half, sizeof(float));
    if (!s->rope_cos || !s->rope_sin) { perror("RoPE allocation"); exit(EXIT_FAILURE); }
    for (int pos = 0; pos < p->seq_len; pos++) {
        for (int hd = 0; hd < head_size; hd += 2) {
            float freq = 1.0f / powf(10000.0f, hd / (float)head_size);
            float val = pos * freq;
            s->rope_cos[pos * s->rope_half + hd/2] = cosf(val);
            s->rope_sin[pos * s->rope_half + hd/2] = sinf(val);
        }
    }
    // ensure all mallocs went fine
    if (!s->x || !s->xb || !s->xb2 || !s->hb || !s->hb2 || !s->q
     || !s->key_cache || !s->value_cache || !s->att || !s->logits) {
        fprintf(stderr, "malloc failed!\n");
        exit(EXIT_FAILURE);
    }
}

void free_run_state(RunState* s) {
    aligned_free(s->rope_cos);
    aligned_free(s->rope_sin);
    aligned_free(s->x);
    aligned_free(s->xb);
    aligned_free(s->xb2);
    aligned_free(s->hb);
    aligned_free(s->hb2);
    aligned_free(s->q);
    aligned_free(s->att);
    aligned_free(s->logits);
    free(s->key_cache);
    free(s->value_cache);
}

void memory_map_weights(TransformerWeights *w, Config* p, float* ptr, int shared_weights) {
    int head_size = p->dim / p->n_heads;
    // make sure the multiplications below are done in 64bit to fit the parameter counts of 13B+ models
    unsigned long long n_layers = p->n_layers;
    w->token_embedding_table = ptr;
    ptr += p->vocab_size * p->dim;
    w->rms_att_weight = ptr;
    ptr += n_layers * p->dim;
    w->wq = ptr;
    ptr += n_layers * p->dim * (p->n_heads * head_size);
    w->wk = ptr;
    ptr += n_layers * p->dim * (p->n_kv_heads * head_size);
    w->wv = ptr;
    ptr += n_layers * p->dim * (p->n_kv_heads * head_size);
    w->wo = ptr;
    ptr += n_layers * (p->n_heads * head_size) * p->dim;
    w->rms_ffn_weight = ptr;
    ptr += n_layers * p->dim;
    w->w1 = ptr;
    ptr += n_layers * p->dim * p->hidden_dim;
    w->w2 = ptr;
    ptr += n_layers * p->hidden_dim * p->dim;
    w->w3 = ptr;
    ptr += n_layers * p->dim * p->hidden_dim;
    w->rms_final_weight = ptr;
    ptr += p->dim;
    ptr += p->seq_len * head_size / 2; // skip what used to be freq_cis_real (for RoPE)
    ptr += p->seq_len * head_size / 2; // skip what used to be freq_cis_imag (for RoPE)
    w->wcls = shared_weights ? w->token_embedding_table : ptr;
}

void read_checkpoint(char* checkpoint, Config* config, TransformerWeights* weights,
                     int* fd, float** data, ssize_t* file_size) {
    FILE *file = fopen(checkpoint, "rb");
    if (!file) { fprintf(stderr, "Couldn't open file %s\n", checkpoint); exit(EXIT_FAILURE); }
    // read in the config header
    if (fread(config, sizeof(Config), 1, file) != 1) {
        fprintf(stderr, "Invalid or incomplete FP32 checkpoint header\n");
        exit(EXIT_FAILURE);
    }
    // negative vocab size is hacky way of signaling unshared weights. bit yikes.
    int shared_weights = config->vocab_size > 0 ? 1 : 0;
    if (config->vocab_size == INT_MIN) { fprintf(stderr, "Invalid vocabulary\n"); exit(EXIT_FAILURE); }
    config->vocab_size = abs(config->vocab_size);
    validate_config(config);
    struct stat info;
    if (fstat(fileno(file), &info) || !S_ISREG(info.st_mode) || info.st_size > SSIZE_MAX) {
        fprintf(stderr, "Invalid checkpoint file: %s\n", checkpoint);
        exit(EXIT_FAILURE);
    }
    *file_size = (ssize_t)info.st_size;
    validate_checkpoint_size(config, *file_size, 0, shared_weights, 0);
    *data = mmap(NULL, *file_size, PROT_READ, MAP_PRIVATE, fileno(file), 0);
    fclose(file);
    *fd = -1;
    if (*data == MAP_FAILED) { fprintf(stderr, "mmap failed!\n"); exit(EXIT_FAILURE); }
    float* weights_ptr = *data + sizeof(Config)/sizeof(float);
    memory_map_weights(weights, config, weights_ptr, shared_weights);
}

static void build_transformer_with_limit(Transformer *t, char* checkpoint_path, int limit) {
    // The full serialized window is needed to validate and map the weights.
    read_checkpoint(checkpoint_path, &t->config, &t->weights, &t->fd, &t->data, &t->file_size);
    // KV, attention and RoPE buffers only need positions reachable by this request.
    if (limit > 0 && limit < t->config.seq_len) {
        t->config.seq_len = limit;
    }
    malloc_run_state(&t->state, &t->config);
}

void build_transformer(Transformer *t, char* checkpoint_path) {
    build_transformer_with_limit(t, checkpoint_path, 0);
}

void free_transformer(Transformer* t) {
    // close the memory mapping
    if (t->data != MAP_FAILED) { munmap(t->data, t->file_size); }
    if (t->fd != -1) { close(t->fd); }
    // free the RunState buffers
    free_run_state(&t->state);
}

// ----------------------------------------------------------------------------
// neural net blocks; the dynamics of the Transformer

void rmsnorm(float* o, float* x, float* weight, int size) {
    // calculate sum of squares
    float ss = 0.0f;
    for (int j = 0; j < size; j++) {
        ss += x[j] * x[j];
    }
    ss /= size;
    ss += 1e-5f;
    ss = 1.0f / sqrtf(ss);
    // normalize and scale
    for (int j = 0; j < size; j++) {
        o[j] = weight[j] * (ss * x[j]);
    }
}

void softmax(float* x, int size) {
    // find max value (for numerical stability)
    float max_val = x[0];
    for (int i = 1; i < size; i++) {
        if (x[i] > max_val) {
            max_val = x[i];
        }
    }
    // exp and sum
    float sum = 0.0f;
    for (int i = 0; i < size; i++) {
        x[i] = expf(x[i] - max_val);
        sum += x[i];
    }
    // normalize
    for (int i = 0; i < size; i++) {
        x[i] /= sum;
    }
}

// RoPE, attention and SwiGLU are shared (noinline) by the sequential and
// batched paths so both execute exactly the same arithmetic in the same order.
__attribute__((noinline))
static void apply_rope(float* q, float* k, const float* rope_cos, const float* rope_sin,
                       int pos, int dim, int kv_dim, int head_size, int rope_half) {
    for (int i = 0; i < dim; i+=2) {
        int head_dim = i % head_size;
        float fcr = rope_cos[pos * rope_half + head_dim/2];
        float fci = rope_sin[pos * rope_half + head_dim/2];
        int rotn = i < kv_dim ? 2 : 1; // how many vectors? 2 = q & k, 1 = q only
        for (int v = 0; v < rotn; v++) {
            float* vec = v == 0 ? q : k; // the vector to rotate (query or key)
            float v0 = vec[i];
            float v1 = vec[i+1];
            vec[i]   = v0 * fcr - v1 * fci;
            vec[i+1] = v0 * fci + v1 * fcr;
        }
    }
}

__attribute__((noinline))
static void attention(float* q_all, float* att_all, float* key_cache, float* value_cache,
                      float* xb_all, int loff, int pos, int kv_dim, int head_size,
                      int n_heads, int kv_mul, int seq_len) {
    int h;
    #pragma omp parallel for private(h)
    for (h = 0; h < n_heads; h++) {
        // get the query vector for this head
        float* q = q_all + h * head_size;
        // attention scores for this head
        float* att = att_all + h * seq_len;
        // iterate over all timesteps, including the current one
        for (int t = 0; t <= pos; t++) {
            // get the key vector for this head and at this timestep
            float* k = key_cache + loff + t * kv_dim + (h / kv_mul) * head_size;
            // calculate the attention score as the dot product of q and k
            float score = 0.0f;
            for (int i = 0; i < head_size; i++) { score += q[i] * k[i]; }
            score /= sqrtf(head_size);
            // save the score to the attention buffer
            att[t] = score;
        }

        // softmax the scores to get attention weights, from 0..pos inclusively
        softmax(att, pos + 1);

        // weighted sum of the values, store back into xb
        float* xb = xb_all + h * head_size;
        memset(xb, 0, head_size * sizeof(float));
        for (int t = 0; t <= pos; t++) {
            // get the value vector for this head and at this timestep
            float* v = value_cache + loff + t * kv_dim + (h / kv_mul) * head_size;
            // get the attention weight for this timestep
            float a = att[t];
            // accumulate the weighted value into xb
            for (int i = 0; i < head_size; i++) { xb[i] += a * v[i]; }
        }
    }
}

__attribute__((noinline))
static void swiglu(float* hb, float* hb2, int hidden_dim) {
#ifdef __AVX2__
    __m256 vone = _mm256_set1_ps(1.0f);
    int i = 0;
    for (; i + 8 <= hidden_dim; i += 8) {
        __m256 val = _mm256_loadu_ps(hb + i);
        __m256 exp_neg = _mm256_set_ps(
            expf(-hb[i+7]), expf(-hb[i+6]),
            expf(-hb[i+5]), expf(-hb[i+4]),
            expf(-hb[i+3]), expf(-hb[i+2]),
            expf(-hb[i+1]), expf(-hb[i+0]));
        __m256 sigmoid = _mm256_div_ps(vone, _mm256_add_ps(vone, exp_neg));
        val = _mm256_mul_ps(val, sigmoid);
        val = _mm256_mul_ps(val, _mm256_loadu_ps(hb2 + i));
        _mm256_storeu_ps(hb + i, val);
    }
    for (; i < hidden_dim; i++) {
        float val = hb[i];
        val *= (1.0f / (1.0f + expf(-val)));
        val *= hb2[i];
        hb[i] = val;
    }
#else
    for (int i = 0; i < hidden_dim; i++) {
        float val = hb[i];
        // silu(x)=x*σ(x), where σ(x) is the logistic sigmoid
        val *= (1.0f / (1.0f + expf(-val)));
        // elementwise multiply with w3(x)
        val *= hb2[i];
        hb[i] = val;
    }
#endif
}

#if defined(__AVX2__) && defined(__FMA__)
static inline float hsum_ps_256(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

void matmul(float* __restrict xout, const float* __restrict x, const float* __restrict w, int n, int d) {
    // W (d,n) @ x (n,) -> xout (d,)   — AVX2 FMA + 2-row pairing + prefetch
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < d; i += 2) {
        int i1 = (i + 1 < d) ? i + 1 : i;
        const float* __restrict wi0 = w + (long)i * n;
        const float* __restrict wi1 = w + (long)i1 * n;
        if (i + 16 < d) {
            __builtin_prefetch(w + (long)(i+16) * n, 0, 1);
        }
        __m256 sum0 = _mm256_setzero_ps();
        __m256 sum1 = _mm256_setzero_ps();
        int j = 0;
        for (; j + 32 <= n; j += 32) {
            __m256 x0 = _mm256_loadu_ps(x + j);
            __m256 x1 = _mm256_loadu_ps(x + j + 8);
            __m256 x2 = _mm256_loadu_ps(x + j + 16);
            __m256 x3 = _mm256_loadu_ps(x + j + 24);
            sum0 = _mm256_fmadd_ps(_mm256_loadu_ps(wi0 + j),     x0, sum0);
            sum0 = _mm256_fmadd_ps(_mm256_loadu_ps(wi0 + j + 8), x1, sum0);
            sum0 = _mm256_fmadd_ps(_mm256_loadu_ps(wi0 + j + 16),x2, sum0);
            sum0 = _mm256_fmadd_ps(_mm256_loadu_ps(wi0 + j + 24),x3, sum0);
            sum1 = _mm256_fmadd_ps(_mm256_loadu_ps(wi1 + j),     x0, sum1);
            sum1 = _mm256_fmadd_ps(_mm256_loadu_ps(wi1 + j + 8), x1, sum1);
            sum1 = _mm256_fmadd_ps(_mm256_loadu_ps(wi1 + j + 16),x2, sum1);
            sum1 = _mm256_fmadd_ps(_mm256_loadu_ps(wi1 + j + 24),x3, sum1);
        }
        for (; j + 8 <= n; j += 8) {
            __m256 vx = _mm256_loadu_ps(x + j);
            sum0 = _mm256_fmadd_ps(_mm256_loadu_ps(wi0 + j), vx, sum0);
            sum1 = _mm256_fmadd_ps(_mm256_loadu_ps(wi1 + j), vx, sum1);
        }
        float val0 = hsum_ps_256(sum0);
        float val1 = hsum_ps_256(sum1);
        for (; j < n; j++) { val0 += wi0[j] * x[j]; val1 += wi1[j] * x[j]; }
        xout[i] = val0;
        if (i + 1 < d) xout[i+1] = val1;
    }
}
#else
void matmul(float* xout, const float* x, const float* w, int n, int d) {
    int i;
    #pragma omp parallel for private(i)
    for (i = 0; i < d; i++) {
        float val = 0.0f;
        for (int j = 0; j < n; j++) val += w[i * n + j] * x[j];
        xout[i] = val;
    }
}
#endif

// Four prompt tokens share each pass over the weights: one row is loaded once
// and accumulated against four activation vectors. Each token keeps the exact
// FMA order used by matmul(), so the results are bit-identical.
static void matmul_batch4(float* o0, float* o1, float* o2, float* o3,
                          const float* x0, const float* x1,
                          const float* x2, const float* x3,
                          const float* w, int n, int d) {
#if defined(__AVX2__) && defined(__FMA__)
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < d; i++) {
        const float* wi = w + (long)i * n;
        if (i + 16 < d) {
            __builtin_prefetch(w + (long)(i+16) * n, 0, 1);
        }
        __m256 s0 = _mm256_setzero_ps();
        __m256 s1 = _mm256_setzero_ps();
        __m256 s2 = _mm256_setzero_ps();
        __m256 s3 = _mm256_setzero_ps();
        int j = 0;
        for (; j + 8 <= n; j += 8) {
            __m256 vw = _mm256_loadu_ps(wi + j);
            s0 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(x0 + j), s0);
            s1 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(x1 + j), s1);
            s2 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(x2 + j), s2);
            s3 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(x3 + j), s3);
        }
        float v0 = hsum_ps_256(s0);
        float v1 = hsum_ps_256(s1);
        float v2 = hsum_ps_256(s2);
        float v3 = hsum_ps_256(s3);
        for (; j < n; j++) {
            float wj = wi[j];
            v0 += wj * x0[j];
            v1 += wj * x1[j];
            v2 += wj * x2[j];
            v3 += wj * x3[j];
        }
        o0[i] = v0;
        o1[i] = v1;
        o2[i] = v2;
        o3[i] = v3;
    }
#else
    matmul(o0, x0, w, n, d);
    matmul(o1, x1, w, n, d);
    matmul(o2, x2, w, n, d);
    matmul(o3, x3, w, n, d);
#endif
}

float* forward_ex(Transformer* transformer, int token, int pos, int need_logits) {

    // a few convenience variables
    Config* p = &transformer->config;
    TransformerWeights* w = &transformer->weights;
    RunState* s = &transformer->state;
    float *x = s->x;
    int dim = p->dim;
    int kv_dim = (p->dim * p->n_kv_heads) / p->n_heads;
    int kv_mul = p->n_heads / p->n_kv_heads; // integer multiplier of the kv sharing in multiquery
    int hidden_dim =  p->hidden_dim;
    int head_size = dim / p->n_heads;

    // copy the token embedding into x
    float* content_row = w->token_embedding_table + token * dim;
    memcpy(x, content_row, dim*sizeof(*x));

    // forward all the layers
    for(unsigned long long l = 0; l < p->n_layers; l++) {

        // attention rmsnorm
        rmsnorm(s->xb, x, w->rms_att_weight + l*dim, dim);

        // key and value point to the kv cache
        int loff = l * p->seq_len * kv_dim; // kv cache layer offset for convenience
        s->k = s->key_cache + loff + pos * kv_dim;
        s->v = s->value_cache + loff + pos * kv_dim;

        // qkv matmuls for this position
        matmul(s->q, s->xb, w->wq + l*dim*dim, dim, dim);
        matmul(s->k, s->xb, w->wk + l*dim*kv_dim, dim, kv_dim);
        matmul(s->v, s->xb, w->wv + l*dim*kv_dim, dim, kv_dim);

        // RoPE relative positional encoding: complex-valued rotate q and k in each head
        apply_rope(s->q, s->k, s->rope_cos, s->rope_sin, pos, dim, kv_dim, head_size, s->rope_half);

        // multihead attention. iterate over all heads
        attention(s->q, s->att, s->key_cache, s->value_cache, s->xb,
                  loff, pos, kv_dim, head_size, p->n_heads, kv_mul, p->seq_len);

        // final matmul to get the output of the attention
        matmul(s->xb2, s->xb, w->wo + l*dim*dim, dim, dim);

        // residual connection back into x
#ifdef __AVX2__
        {
            int i = 0;
            for (; i + 8 <= dim; i += 8) {
                _mm256_storeu_ps(x + i, _mm256_add_ps(_mm256_loadu_ps(x + i), _mm256_loadu_ps(s->xb2 + i)));
            }
            for (; i < dim; i++) x[i] += s->xb2[i];
        }
#else
        for (int i = 0; i < dim; i++) {
            x[i] += s->xb2[i];
        }
#endif

        // ffn rmsnorm
        rmsnorm(s->xb, x, w->rms_ffn_weight + l*dim, dim);

        // Now for FFN in PyTorch we have: self.w2(F.silu(self.w1(x)) * self.w3(x))
        // first calculate self.w1(x) and self.w3(x)
        matmul(s->hb, s->xb, w->w1 + l*dim*hidden_dim, dim, hidden_dim);
        matmul(s->hb2, s->xb, w->w3 + l*dim*hidden_dim, dim, hidden_dim);

        // SwiGLU non-linearity
        swiglu(s->hb, s->hb2, hidden_dim);

        // final matmul to get the output of the ffn
        matmul(s->xb, s->hb, w->w2 + l*dim*hidden_dim, hidden_dim, dim);

        // residual connection
#ifdef __AVX2__
        {
            int i = 0;
            for (; i + 8 <= dim; i += 8) {
                _mm256_storeu_ps(x + i, _mm256_add_ps(_mm256_loadu_ps(x + i), _mm256_loadu_ps(s->xb + i)));
            }
            for (; i < dim; i++) x[i] += s->xb[i];
        }
#else
        for (int i = 0; i < dim; i++) {
            x[i] += s->xb[i];
        }
#endif
    }

    // Prompt positions only need the KV cache, not vocabulary logits.
    if (!need_logits) return NULL;

    // final rmsnorm
    rmsnorm(x, x, w->rms_final_weight, dim);

    // classifier into logits
    matmul(s->logits, x, w->wcls, p->dim, p->vocab_size);
    return s->logits;
}

float* forward(Transformer* transformer, int token, int pos) {
    return forward_ex(transformer, token, pos, 1);
}

static int prefill_enabled(void) {
    static int enabled = -1;
    if (enabled < 0) {
        const char* value = getenv("LLM_PREFILL");
        enabled = !(value != NULL && value[0] == '0' && value[1] == '\0');
    }
    return enabled;
}

// Process a multiple-of-four prompt prefix in batches. Each batch reads every
// weight row once and applies it to four tokens, cutting weight traffic 4x.
// Per-token arithmetic matches forward_ex(), so the KV cache and logits are
// identical to sequential decoding; generation continues from position n_tokens.
static void prefill_prompt(Transformer* transformer, const int* tokens, int n_tokens, int need_logits) {
    Config* p = &transformer->config;
    TransformerWeights* w = &transformer->weights;
    RunState* s = &transformer->state;
    int dim = p->dim;
    int kv_dim = (p->dim * p->n_kv_heads) / p->n_heads;
    int kv_mul = p->n_heads / p->n_kv_heads;
    int hidden_dim = p->hidden_dim;
    int head_size = dim / p->n_heads;
    const int B = 4;

    float* x = malloc((size_t)B * dim * sizeof(float));
    float* xb = malloc((size_t)B * dim * sizeof(float));
    float* xb2 = malloc((size_t)B * dim * sizeof(float));
    float* hb = malloc((size_t)B * hidden_dim * sizeof(float));
    float* hb2 = malloc((size_t)B * hidden_dim * sizeof(float));
    float* q = malloc((size_t)B * dim * sizeof(float));
    float* k = malloc((size_t)B * kv_dim * sizeof(float));
    float* v = malloc((size_t)B * kv_dim * sizeof(float));
    if (!x || !xb || !xb2 || !hb || !hb2 || !q || !k || !v) {
        fprintf(stderr, "prefill allocation failed\n");
        exit(EXIT_FAILURE);
    }

    for (int base = 0; base < n_tokens; base += B) {
        for (int b = 0; b < B; b++) {
            int token = tokens[base + b];
            memcpy(x + (size_t)b * dim, w->token_embedding_table + (size_t)token * dim,
                   dim * sizeof(float));
        }

        for (unsigned long long l = 0; l < p->n_layers; l++) {
            for (int b = 0; b < B; b++) {
                rmsnorm(xb + (size_t)b * dim, x + (size_t)b * dim,
                        w->rms_att_weight + l*dim, dim);
            }
            matmul_batch4(q, q + dim, q + 2*dim, q + 3*dim,
                          xb, xb + dim, xb + 2*dim, xb + 3*dim,
                          w->wq + l*dim*dim, dim, dim);
            matmul_batch4(k, k + kv_dim, k + 2*kv_dim, k + 3*kv_dim,
                          xb, xb + dim, xb + 2*dim, xb + 3*dim,
                          w->wk + l*dim*kv_dim, dim, kv_dim);
            matmul_batch4(v, v + kv_dim, v + 2*kv_dim, v + 3*kv_dim,
                          xb, xb + dim, xb + 2*dim, xb + 3*dim,
                          w->wv + l*dim*kv_dim, dim, kv_dim);

            for (int b = 0; b < B; b++) {
                apply_rope(q + (size_t)b * dim, k + (size_t)b * kv_dim,
                           s->rope_cos, s->rope_sin, base + b, dim, kv_dim,
                           head_size, s->rope_half);
            }

            int loff = l * p->seq_len * kv_dim;
            for (int b = 0; b < B; b++) {
                int pos = base + b;
                memcpy(s->key_cache + loff + (size_t)pos * kv_dim,
                       k + (size_t)b * kv_dim, kv_dim * sizeof(float));
                memcpy(s->value_cache + loff + (size_t)pos * kv_dim,
                       v + (size_t)b * kv_dim, kv_dim * sizeof(float));
            }

            for (int b = 0; b < B; b++) {
                attention(q + (size_t)b * dim, s->att, s->key_cache, s->value_cache,
                          xb + (size_t)b * dim, loff, base + b, kv_dim, head_size,
                          p->n_heads, kv_mul, p->seq_len);
            }
            matmul_batch4(xb2, xb2 + dim, xb2 + 2*dim, xb2 + 3*dim,
                          xb, xb + dim, xb + 2*dim, xb + 3*dim,
                          w->wo + l*dim*dim, dim, dim);
            for (int b = 0; b < B; b++) {
                for (int i = 0; i < dim; i++) {
                    x[(size_t)b * dim + i] += xb2[(size_t)b * dim + i];
                }
            }

            for (int b = 0; b < B; b++) {
                rmsnorm(xb + (size_t)b * dim, x + (size_t)b * dim,
                        w->rms_ffn_weight + l*dim, dim);
            }
            matmul_batch4(hb, hb + hidden_dim, hb + 2*hidden_dim, hb + 3*hidden_dim,
                          xb, xb + dim, xb + 2*dim, xb + 3*dim,
                          w->w1 + l*dim*hidden_dim, dim, hidden_dim);
            matmul_batch4(hb2, hb2 + hidden_dim, hb2 + 2*hidden_dim, hb2 + 3*hidden_dim,
                          xb, xb + dim, xb + 2*dim, xb + 3*dim,
                          w->w3 + l*dim*hidden_dim, dim, hidden_dim);
            for (int b = 0; b < B; b++) {
                swiglu(hb + (size_t)b * hidden_dim, hb2 + (size_t)b * hidden_dim, hidden_dim);
            }
            matmul_batch4(xb, xb + dim, xb + 2*dim, xb + 3*dim,
                          hb, hb + hidden_dim, hb + 2*hidden_dim, hb + 3*hidden_dim,
                          w->w2 + l*dim*hidden_dim, hidden_dim, dim);
            for (int b = 0; b < B; b++) {
                for (int i = 0; i < dim; i++) {
                    x[(size_t)b * dim + i] += xb[(size_t)b * dim + i];
                }
            }
        }

        if (need_logits && base + B == n_tokens) {
            float* xlast = x + (size_t)(B - 1) * dim;
            rmsnorm(xlast, xlast, w->rms_final_weight, dim);
            matmul(s->logits, xlast, w->wcls, dim, p->vocab_size);
        }
    }

    free(x);
    free(xb);
    free(xb2);
    free(hb);
    free(hb2);
    free(q);
    free(k);
    free(v);
}

// ----------------------------------------------------------------------------
#include "engine_tokenizer.h"

// filtra padroes do corpus: S/n, s/n, simbolos ▪ • ~, linhas ⎯ ─━ ‒—– (in-place)
void filter_corpus(char* piece) {
    for (char* p = piece; *p; ) {
        if ((p[0]=='S'||p[0]=='s') && p[1]=='/' && p[2]=='n') {
            memmove(p, p+3, strlen(p+3)+1);
        } else if ((unsigned char)p[0]==0xE2 && (unsigned char)p[1]==0x96 && (unsigned char)p[2]==0xAA) {
            memmove(p, p+3, strlen(p+3)+1); // ▪ U+25AA
        } else if ((unsigned char)p[0]==0xE2 && (unsigned char)p[1]==0x80 && (unsigned char)p[2]==0xA2) {
            memmove(p, p+3, strlen(p+3)+1); // • U+2022
        } else if ((unsigned char)p[0]==0xE2 && (unsigned char)p[1]==0x8E && (unsigned char)p[2]==0xAF) {
            memmove(p, p+3, strlen(p+3)+1); // ⎯ U+23AF
        } else if ((unsigned char)p[0]==0xE2 && (unsigned char)p[1]==0x94 && ((unsigned char)p[2]==0x80 || (unsigned char)p[2]==0x81)) {
            memmove(p, p+3, strlen(p+3)+1); // ─━ U+2500/2501
        } else if ((unsigned char)p[0]==0xE2 && (unsigned char)p[1]==0x80 && (unsigned char)p[2]>=0x92 && (unsigned char)p[2]<=0x95) {
            memmove(p, p+3, strlen(p+3)+1); // ‒–— U+2012-2015
        } else if (p[0]=='~') {
            memmove(p, p+1, strlen(p+1)+1);
        } else { p++; }
    }
}

void safe_printf(char *piece) {
    if (!piece || !*piece) return;
    char *copy = strdup(piece);
    if (!copy) { perror("strdup"); exit(EXIT_FAILURE); }
    filter_corpus(copy);
    unsigned char byte = (unsigned char)copy[0];
    if (*copy && (copy[1] || byte >= 128 || isprint(byte) || isspace(byte)))
        printf("%s", copy);
    free(copy);
}

// The Sampler, which takes logits and returns a sampled token
// sampling can be done in a few ways: greedy argmax, sampling, top-p sampling

typedef struct {
    float prob;
    int index;
} ProbIndex; // struct used when sorting probabilities during top-p sampling

typedef struct {
    int vocab_size;
    ProbIndex* probindex; // buffer used in top-p sampling
    float temperature;
    float topp;
    unsigned long long rng_state;
    int top_k;              // 0 = desligado
    float repeat_penalty;   // 1.0 = desligado
    int repeat_last_n;      // janela da penalidade
    int* recent;            // ring buffer de tokens recentes
    int n_recent;           // total de tokens registrados
    float min_p;            // 0 = desligado
    int no_repeat_ngram;    // 0 = desligado
    int* hist;              // historico completo (p/ no-repeat n-gram)
    int n_hist;             // tamanho do historico
    int hist_cap;           // capacidade do historico
} Sampler;

int sample_argmax(float* probabilities, int n) {
    // return the index that has the highest probability
    int max_i = 0;
    float max_p = probabilities[0];
    for (int i = 1; i < n; i++) {
        if (probabilities[i] > max_p) {
            max_i = i;
            max_p = probabilities[i];
        }
    }
    return max_i;
}

int sample_mult(float* probabilities, int n, float coin) {
    // sample index from probabilities (they must sum to 1!)
    // coin is a random number in [0, 1), usually from random_f32()
    float cdf = 0.0f;
    for (int i = 0; i < n; i++) {
        cdf += probabilities[i];
        if (coin < cdf) {
            return i;
        }
    }
    return n - 1; // in case of rounding errors
}

int compare(const void* a, const void* b) {
    ProbIndex* a_ = (ProbIndex*) a;
    ProbIndex* b_ = (ProbIndex*) b;
    if (a_->prob > b_->prob) return -1;
    if (a_->prob < b_->prob) return 1;
    return 0;
}

int sample_topp(float* probabilities, int n, float topp, ProbIndex* probindex, float coin) {
    // top-p sampling (or "nucleus sampling") samples from the smallest set of
    // tokens that exceed probability topp. This way we never sample tokens that
    // have very low probabilities and are less likely to go "off the rails".
    // coin is a random number in [0, 1), usually from random_f32()

    int n0 = 0;
    // quicksort indices in descending order of probabilities
    // values smaller than (1 - topp) / (n - 1) cannot be part of the result
    // so for efficiency we crop these out as candidates before sorting
    const float cutoff = (1.0f - topp) / (n - 1);
    for (int i = 0; i < n; i++) {
        if (probabilities[i] >= cutoff) {
            probindex[n0].index = i;
            probindex[n0].prob = probabilities[i];
            n0++;
        }
    }
    qsort(probindex, n0, sizeof(ProbIndex), compare);

    // truncate the list where cumulative probability exceeds topp
    float cumulative_prob = 0.0f;
    int last_idx = n0 - 1; // in case of rounding errors consider all elements
    for (int i = 0; i < n0; i++) {
        cumulative_prob += probindex[i].prob;
        if (cumulative_prob > topp) {
            last_idx = i;
            break; // we've exceeded topp by including last_idx
        }
    }

    // sample from the truncated list
    float r = coin * cumulative_prob;
    float cdf = 0.0f;
    for (int i = 0; i <= last_idx; i++) {
        cdf += probindex[i].prob;
        if (r < cdf) {
            return probindex[i].index;
        }
    }
    return probindex[last_idx].index; // in case of rounding errors
}

void build_sampler(Sampler* sampler, int vocab_size, float temperature, float topp, unsigned long long rng_seed, int top_k, float repeat_penalty, int repeat_last_n, float min_p, int no_repeat_ngram) {
    sampler->vocab_size = vocab_size;
    sampler->temperature = temperature;
    sampler->topp = topp;
    sampler->rng_state = rng_seed;
    sampler->top_k = top_k;
    sampler->repeat_penalty = repeat_penalty;
    sampler->repeat_last_n = repeat_last_n;
    sampler->n_recent = 0;
    sampler->min_p = min_p;
    sampler->no_repeat_ngram = no_repeat_ngram;
    sampler->hist_cap = 8192;
    sampler->hist = malloc(sampler->hist_cap * sizeof(int));
    sampler->n_hist = 0;
    // buffer only used with nucleus sampling; may not need but it's ~small
    sampler->probindex = malloc(sampler->vocab_size * sizeof(ProbIndex));
    sampler->recent = malloc((repeat_last_n > 0 ? repeat_last_n : 1) * sizeof(int));
}

void free_sampler(Sampler* sampler) {
    free(sampler->probindex);
    free(sampler->recent);
    free(sampler->hist);
}

void sampler_record(Sampler* sampler, int token) {
    // registra token recente (ring buffer) para a penalidade de repeticao
    if (sampler->repeat_last_n > 0) {
        sampler->recent[sampler->n_recent % sampler->repeat_last_n] = token;
    }
    sampler->n_recent++;
    // historico completo (p/ no-repeat n-gram)
    if (sampler->n_hist < sampler->hist_cap) {
        sampler->hist[sampler->n_hist++] = token;
    }
}

// bane tokens que criariam um n-gram repetido (evita loops do modelo)
static void apply_no_repeat_ngram(Sampler* sampler, float* logits) {
    int N = sampler->no_repeat_ngram;
    if (N <= 0 || sampler->n_hist < N) { return; }
    int* h = sampler->hist;
    int n = sampler->n_hist;
    int suf_start = n - (N - 1);
    for (int i = 0; i + N <= n; i++) {
        int match = 1;
        for (int k = 0; k < N - 1; k++) {
            if (h[i + k] != h[suf_start + k]) { match = 0; break; }
        }
        if (match) {
            int banned = h[i + N - 1];
            if (banned >= 0 && banned < sampler->vocab_size) { logits[banned] = -1e30f; }
        }
    }
}

unsigned int random_u32(unsigned long long *state) {
    // xorshift rng: https://en.wikipedia.org/wiki/Xorshift#xorshift.2A
    *state ^= *state >> 12;
    *state ^= *state << 25;
    *state ^= *state >> 27;
    return (*state * 0x2545F4914F6CDD1Dull) >> 32;
}
float random_f32(unsigned long long *state) { // random float32 in [0,1)
    return (random_u32(state) >> 8) / 16777216.0f;
}

// ---- tokens de scripts nao-latinos (CJK, cirilico, etc.) que nao queremos gerar ----
static unsigned char* g_banned = NULL; // bitmap: 1 = banido

// ---- frases/padroes proibidos: se aparecerem, a geracao e refeita ----
// Palavras soltas da lista (ex: "código") tambem tem o token banido na amostragem.
static const char* g_forbidden[] = {
    "código",
    "Warning",
    "def ",
    "return ",
    "print(",
    "import ",
    "lambda",
    "```",
    "function",
    // marcadores de vazamento de dataset/instrucao (meta-texto)
    "Ajuste:",
    "Justificativa:",
    "Premissa:",
    "Resposta esperada",
    "Raciocínio:",
    "Passo 1",
    "instrução:",
    "instruções:",
    "<USER", "<THINK", "<ANSWER", "<instruction", "</instruction",
    "USER>", "THINK>", "ANSWER>",
    "Usuário:", "Assistente:",
    "##", "**",
};
#define g_n_forbidden ((int)(sizeof(g_forbidden) / sizeof(g_forbidden[0])))

// resposta usada quando nenhuma tentativa sai limpa
static const char* g_fallback = "Desculpe, não tenho uma resposta para isso.";

// bans temporarios (por geracao) p/ forcar a proxima tentativa a comecar diferente
static unsigned char* g_dyn_banned = NULL;

// modo "sem pergunta": prob. por resposta de PARAR antes da pergunta de retorno
static float g_noq_prob = 0.5f;
static int g_noq_active = 0;

static int text_has_forbidden(const char* s) {
    if (s == NULL) { return 0; }
    for (int i = 0; i < g_n_forbidden; i++) {
        if (strstr(s, g_forbidden[i]) != NULL) { return 1; }
    }
    return 0;
}

static int text_has_leak(const char* s) {
    if (s == NULL) { return 0; }
    size_t n = strlen(s);
    for (size_t i = 0; i < n; i++) {
        if (s[i] == '[') {
            size_t j = i + 1;
            while (j < n && s[j] != ']' && j - i < 16) { j++; }
            if (j < n && s[j] == ']') {
                int hasdigit = 0;
                for (size_t k = i + 1; k < j; k++) {
                    char c = s[k];
                    if ((c >= '0' && c <= '9') || c=='p' || c=='P' || c=='d' || c=='D') { hasdigit = 1; break; }
                }
                if (hasdigit) { return 1; }
            }
        }
    }
    for (size_t i = 1; i + 1 < n; i++) {
        if ((s[i] == ')') && (s[i-1] >= 'a' && s[i-1] <= 'z') && (s[i+1]==' '||s[i+1]=='\n')) { return 1; }
    }
    int simb = 0;
    for (size_t i = 0; i < n; i++) {
        char c = s[i];
        if (c=='*'||c=='#'||c=='_'||c=='`'||c=='~'||c=='|') { simb++; if (simb >= 2) { return 1; } }
        else { simb = 0; }
    }
    return 0;
}

// resposta degenerada: vazia, so pontuacao/simbolos, ou curta sem vogal (fragmento)


int cp_is_foreign(unsigned int cp) {
    return (cp >= 0x0370 && cp <= 0x03FF) || // Grego
           (cp >= 0x0400 && cp <= 0x052F) || // Cirilico
           (cp >= 0x0590 && cp <= 0x05FF) || // Hebraico
           (cp >= 0x0600 && cp <= 0x06FF) || // Arabico
           (cp >= 0x0900 && cp <= 0x097F) || // Devanagari
           (cp >= 0x0E00 && cp <= 0x0E7F) || // Thai
           (cp >= 0x1100 && cp <= 0x11FF) || // Hangul Jamo
           (cp >= 0x2C80 && cp <= 0x2CFF) || // Copta
           (cp >= 0x2E80 && cp <= 0x2FDF) || // CJK radicais
           (cp >= 0x3000 && cp <= 0x30FF) || // CJK pontuacao + kana
           (cp >= 0x3400 && cp <= 0x4DBF) || // CJK ext A
           (cp >= 0x4E00 && cp <= 0x9FFF) || // CJK unificado
           (cp >= 0xAC00 && cp <= 0xD7AF) || // Hangul
           (cp >= 0xF900 && cp <= 0xFAFF) || // CJK compat
           (cp >= 0xFF00 && cp <= 0xFFEF);   // largura total
}

void build_banned(Tokenizer* t) {
    g_banned = calloc(t->vocab_size, 1);
    g_dyn_banned = calloc(t->vocab_size, 1);
    if (!g_banned || !g_dyn_banned) { perror("sampling masks"); exit(EXIT_FAILURE); }
    g_banned[0] = 1; // <unk>
    for (int i = 1; i < t->vocab_size; i++) {
        char* s = t->vocab[i];
        int ban = 0;
        // bane tokens que contem palavras/frases proibidas (ex: "código")
        for (int f = 0; f < g_n_forbidden; f++) {
            if (strstr(s, g_forbidden[f]) != NULL) { ban = 1; break; }
        }
        // bane tokens de scripts nao-latinos (CJK, cirilico, etc.)
        for (int j = 0; !ban && s[j] != '\0'; ) {
            unsigned char c = (unsigned char)s[j];
            unsigned int cp; int len;
            if (c < 0x80) { cp = c; len = 1; }
            else if ((c & 0xE0) == 0xC0) { cp = c & 0x1F; len = 2; }
            else if ((c & 0xF0) == 0xE0) { cp = c & 0x0F; len = 3; }
            else if ((c & 0xF8) == 0xF0) { cp = c & 0x07; len = 4; }
            else { cp = c; len = 1; }
            int available = 1;
            while (available < len && s[j + available] != '\0') {
                cp = (cp << 6) | ((unsigned char)s[j + available] & 0x3F);
                available++;
            }
            len = available;
            if (cp_is_foreign(cp)) { ban = 1; break; }
            j += len;
        }
        if (ban) { g_banned[i] = 1; }
    }
}

// Exact kth-largest threshold: O(vocabulary * log(k)), including ties.
static float topk_threshold(const float *logits, int n, ProbIndex *heap, int k) {
    int used = 0;
    for (int i = 0; i < n; i++) {
        float value = logits[i];
        if (used < k) {
            int child = used++;
            while (child > 0) {
                int parent = (child - 1) / 2;
                if (heap[parent].prob <= value) break;
                heap[child].prob = heap[parent].prob;
                child = parent;
            }
            heap[child].prob = value;
        } else if (value > heap[0].prob) {
            int parent = 0;
            while (2 * parent + 1 < k) {
                int child = 2 * parent + 1;
                if (child + 1 < k && heap[child + 1].prob < heap[child].prob) child++;
                if (heap[child].prob >= value) break;
                heap[parent].prob = heap[child].prob;
                parent = child;
            }
            heap[parent].prob = value;
        }
    }
    return heap[0].prob;
}

int sample(Sampler* sampler, float* logits) {
    // sample the token given the logits and some hyperparameters
    int next;
    for (int i = 0; i < sampler->vocab_size; i++) { if (g_banned[i] || g_dyn_banned[i]) logits[i] = -1e30f; }
    // bane n-grams repetidos (evita loops do modelo)
    apply_no_repeat_ngram(sampler, logits);
    // penalidade de repeticao sobre os tokens recentes
    if (sampler->repeat_penalty > 1.0f && sampler->repeat_last_n > 0) {
        int cnt = sampler->n_recent < sampler->repeat_last_n ? sampler->n_recent : sampler->repeat_last_n;
        for (int r = 0; r < cnt; r++) {
            int t = sampler->recent[r];
            if (t <= 0 || t >= sampler->vocab_size) { continue; }
            if (logits[t] > 0.0f) { logits[t] /= sampler->repeat_penalty; }
            else { logits[t] *= sampler->repeat_penalty; }
        }
    }
    // top_k: mantem apenas os k maiores logits
    if (sampler->temperature != 0.0f && sampler->top_k > 0 && sampler->top_k < sampler->vocab_size) {
        float thresh = topk_threshold(logits, sampler->vocab_size, sampler->probindex, sampler->top_k);
        for (int i = 0; i < sampler->vocab_size; i++) { if (logits[i] < thresh) { logits[i] = -1e30f; } }
    }
    if (sampler->temperature == 0.0f) {
        // greedy argmax sampling: take the token with the highest probability
        next = sample_argmax(logits, sampler->vocab_size);
    } else {
        // apply the temperature to the logits
        float inv_temp = 1.0f / sampler->temperature;
        for (int q=0; q<sampler->vocab_size; q++) { logits[q] *= inv_temp; }
        // apply softmax to the logits to get the probabilities for next token
        softmax(logits, sampler->vocab_size);
        // min-p: descarta tokens com prob < min_p * max_prob
        if (sampler->min_p > 0.0f) {
            float maxp = 0.0f;
            for (int q = 0; q < sampler->vocab_size; q++) { if (logits[q] > maxp) maxp = logits[q]; }
            float thresh = maxp * sampler->min_p;
            float sum = 0.0f;
            for (int q = 0; q < sampler->vocab_size; q++) {
                if (logits[q] < thresh) { logits[q] = 0.0f; } else { sum += logits[q]; }
            }
            if (sum > 0.0f) { float inv = 1.0f / sum; for (int q = 0; q < sampler->vocab_size; q++) { logits[q] *= inv; } }
        }
        // flip a (float) coin (this is our source of entropy for sampling)
        float coin = random_f32(&sampler->rng_state);
        // we sample from this distribution to get the next token
        if (sampler->topp <= 0 || sampler->topp >= 1) {
            // simply sample from the predicted probability distribution
            next = sample_mult(logits, sampler->vocab_size, coin);
        } else {
            // top-p (nucleus) sampling, clamping the least likely tokens to zero
            next = sample_topp(logits, sampler->vocab_size, sampler->topp, sampler->probindex, coin);
        }
    }
    return next;
}

// ----------------------------------------------------------------------------
// utilities: time

long time_in_ms() {
    // return time in milliseconds, for benchmarking the model speed
    struct timespec time;
    clock_gettime(CLOCK_MONOTONIC, &time);
    return time.tv_sec * 1000 + time.tv_nsec / 1000000;
}

// ----------------------------------------------------------------------------
// generation loop

// anexa um token decodificado a um buffer de texto, com os mesmos filtros do safe_printf
static void append_piece(char** buf, size_t* len, size_t* cap, char* piece, int* printed) {
    if (piece == NULL || piece[0] == '\0') { return; }
    size_t plen = strlen(piece);
    char* tmp = (char*)malloc(plen + 1);
    if (!tmp) { perror("response token allocation"); exit(EXIT_FAILURE); }
    size_t clean = 0;
    for (size_t i = 0; i < plen; i++) {
        unsigned char c = (unsigned char)piece[i];
        if ((c >= 32 && c != 127) || c == '\n' || c == '\t' || c == '\r') {
            tmp[clean++] = (char)c;
        }
    }
    tmp[clean] = '\0';
    filter_corpus(tmp);
    char* p = tmp;
    if (!*printed) {
        // pula espacos/newlines iniciais (dummy prefix)
        while (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t') { p++; }
        // no INICIO da resposta, ignora pontuacao solta (",", ".", "!", "?", "-", "..." etc.)
        int all_punct = (*p != '\0');
        for (char* q = p; *q; q++) {
            if (strchr(",.;:!?-…\"'", *q) == NULL) { all_punct = 0; break; }
        }
        if (all_punct) { free(tmp); return; }
    }
    if (*p != '\0') {
        if (p[1] == '\0') {
            unsigned char byte_val = p[0];
            if (!(byte_val >= 128 || isprint(byte_val) || isspace(byte_val))) { free(tmp); return; }
        }
        *printed = 1;
        size_t add = strlen(p);
        if (*len + add + 1 > *cap) {
            size_t ncap = *cap ? *cap : 256;
            while (*len + add + 1 > ncap) { ncap *= 2; }
            *buf = (char*)realloc(*buf, ncap);
            if (!*buf) { perror("response allocation"); exit(EXIT_FAILURE); }
            *cap = ncap;
        }
        memcpy(*buf + *len, p, add);
        *len += add;
        (*buf)[*len] = '\0';
    }
    free(tmp);
}

// apaga o que ja foi impresso na tentativa atual (p/ refazer sem sujar a tela)
static void erase_output(const char* s, size_t n) {
    if (s == NULL || n == 0) { return; }
    size_t chars = 0;
    int lines = 0;
    for (size_t i = 0; i < n; i++) {
        unsigned char c = (unsigned char)s[i];
        if (c == '\n') { lines++; }
        else if ((c & 0xC0) != 0x80) { chars++; }
    }
    if (lines == 0) {
        for (size_t i = 0; i < chars; i++) { putchar('\b'); }
        for (size_t i = 0; i < chars; i++) { putchar(' '); }
        for (size_t i = 0; i < chars; i++) { putchar('\b'); }
    } else {
        // caso raro com quebras de linha: sobe e limpa ate o fim da tela
        printf("\x1b[%dA\r\x1b[0J", lines);
    }
    fflush(stdout);
}

// o texto (ate n) termina uma frase? (ultimo char nao-espaco e . ! ? ou \n)
static int ends_sentence(const char* s, size_t n) {
    while (n > 0 && (s[n-1]==' '||s[n-1]=='\t'||s[n-1]=='\r')) { n--; }
    if (n == 0) { return 0; }
    char c = (char)s[n-1];
    return (c=='.' || c=='!' || c=='?' || c=='\n');
}

// a peca inicia uma pergunta de retorno? (primeira palavra num conjunto)
static int question_opener(const char* p) {
    static const char* ops[] = {"E","Você","Voc","Qual","Quer","Como","Onde","Quando","Quanto","Quantos","Quem",
                                "Será","Prefere","Gosta","Sabe","Viu","Anotou","Entendeu","Concorda","A sua","O que"};
    while (*p==' '||*p=='\t'||*p=='\n'||*p=='\r') { p++; }
    for (size_t i = 0; i < sizeof(ops)/sizeof(ops[0]); i++) {
        size_t L = strlen(ops[i]);
        if (strncmp(p, ops[i], L) == 0) {
            char nx = p[L];
            if (nx=='\0' || nx==' ' || nx==',' || nx=='.' || nx=='!' || nx=='?') { return 1; }
        }
    }
    return 0;
}

#include "engine_generate.h"

#include "engine_chat.h"
#include "engine_cli.h"
