/* Inference for Llama-2 Transformer model in pure C, int8 quantized forward pass. */

#include <stdio.h>
#include <stdlib.h>
#include <ctype.h>
#include <stdint.h>
#include <time.h>
#include <math.h>
#include <string.h>
#include <fcntl.h>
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
// Globals
int GS = 0; // group size global for quantization of the weights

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
    int8_t* q;    // quantized values
    float* s; // scaling factors
} QuantizedTensor;

typedef struct {
    // token embedding table
    QuantizedTensor *q_tokens; // (vocab_size, dim)
    // Embeddings stay quantized; decode only the current row.

    // weights for rmsnorms
    float* rms_att_weight; // (layer, dim) rmsnorm weights
    float* rms_ffn_weight; // (layer, dim)
    // weights for matmuls. note dim == n_heads * head_size
    QuantizedTensor *wq; // (layer, dim, n_heads * head_size)
    QuantizedTensor *wk; // (layer, dim, n_kv_heads * head_size)
    QuantizedTensor *wv; // (layer, dim, n_kv_heads * head_size)
    QuantizedTensor *wo; // (layer, n_heads * head_size, dim)
    // weights for ffn
    QuantizedTensor *w1; // (layer, hidden_dim, dim)
    QuantizedTensor *w2; // (layer, dim, hidden_dim)
    QuantizedTensor *w3; // (layer, hidden_dim, dim)
    // final rmsnorm
    float* rms_final_weight; // (dim,)
    // (optional) classifier weights for the logits, on the last layer
    QuantizedTensor *wcls;
} TransformerWeights;

typedef struct {
    // current wave of activations
    float *x; // activation at current time stamp (dim,)
    float *xb; // same, but inside a residual branch (dim,)
    float *xb2; // an additional buffer just for convenience (dim,)
    float *hb; // buffer for hidden dimension in the ffn (hidden_dim,)
    float *hb2; // buffer for hidden dimension in the ffn (hidden_dim,)
    QuantizedTensor xq; // quantized x (dim,)
    QuantizedTensor hq; // quantized hb (hidden_dim,)
    float *q; // query (dim,)
    float *k; // key (dim,)
    float *v; // value (dim,)
    float *att; // buffer for scores/attention values (n_heads, seq_len)
    float *logits; // output logits
    // kv cache
    float* key_cache;   // (layer, seq_len, dim)
    float* value_cache; // (layer, seq_len, dim)
    // tabelas RoPE pre-calculadas (mesma formula do forward, sem powf/cosf/sinf no loop)
    float* rope_cos;    // (seq_len, head_size/2)
    float* rope_sin;    // (seq_len, head_size/2)
    int rope_half;      // head_size/2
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

void malloc_run_state(RunState* s, Config* p) {
    // we calloc instead of malloc to keep valgrind happy
    int kv_dim = (p->dim * p->n_kv_heads) / p->n_heads;
    s->x = calloc(p->dim, sizeof(float));
    s->xb = calloc(p->dim, sizeof(float));
    s->xb2 = calloc(p->dim, sizeof(float));
    s->hb = calloc(p->hidden_dim, sizeof(float));
    s->hb2 = calloc(p->hidden_dim, sizeof(float));
    s->xq = (QuantizedTensor) { .q = calloc(p->dim, sizeof(int8_t)), .s = calloc(p->dim / GS, sizeof(float)) };
    s->hq = (QuantizedTensor) { .q = calloc(p->hidden_dim, sizeof(int8_t)), .s = calloc(p->hidden_dim / GS, sizeof(float)) };
    s->q = calloc(p->dim, sizeof(float));
    s->k = calloc(kv_dim, sizeof(float));
    s->v = calloc(kv_dim, sizeof(float));
    s->att = calloc((size_t)p->n_heads * p->seq_len, sizeof(float));
    s->logits = calloc(p->vocab_size, sizeof(float));
    s->key_cache = calloc((size_t)p->n_layers * p->seq_len * kv_dim, sizeof(float));
    s->value_cache = calloc((size_t)p->n_layers * p->seq_len * kv_dim, sizeof(float));
    // tabelas RoPE: cos/sin para cada (pos, head_dim/2). Mesma formula do forward.
    int head_size = p->dim / p->n_heads;
    s->rope_half = head_size / 2;
    s->rope_cos = calloc((size_t)p->seq_len * s->rope_half, sizeof(float));
    s->rope_sin = calloc((size_t)p->seq_len * s->rope_half, sizeof(float));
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
     || !s->k || !s->v || !s->att || !s->logits || !s->key_cache
     || !s->value_cache || !s->xq.q || !s->xq.s || !s->hq.q || !s->hq.s) {
        fprintf(stderr, "malloc failed!\n");
        exit(EXIT_FAILURE);
    }
}

void free_run_state(RunState* s) {
    free(s->x);
    free(s->xb);
    free(s->xb2);
    free(s->hb);
    free(s->hb2);
    free(s->xq.q);
    free(s->xq.s);
    free(s->hq.q);
    free(s->hq.s);
    free(s->q);
    free(s->k);
    free(s->v);
    free(s->att);
    free(s->logits);
    free(s->key_cache);
    free(s->value_cache);
    free(s->rope_cos);
    free(s->rope_sin);
}

// ----------------------------------------------------------------------------
// Quantization functions

void dequantize(QuantizedTensor *qx, float* x, int n) {
#if defined(__AVX2__)
    if (GS % 8 == 0 && n % 8 == 0) {
        for (int i = 0; i < n; i += 8) {
            __m128i q8 = _mm_loadl_epi64((const __m128i*)(qx->q + i));
            __m256i q32 = _mm256_cvtepi8_epi32(q8);
            __m256 v = _mm256_cvtepi32_ps(q32);
            __m256 s = _mm256_set1_ps(qx->s[i / GS]);
            _mm256_storeu_ps(x + i, _mm256_mul_ps(v, s));
        }
        return;
    }
#endif
    for (int i = 0; i < n; i++) {
        x[i] = qx->q[i] * qx->s[i / GS];
    }
}

void quantize(QuantizedTensor *qx, float* x, int n) {
    int num_groups = n / GS;
    const float Q_MAX = 127.0f;

    for (int group = 0; group < num_groups; group++) {
        const float* xg = x + (size_t)group * GS;
        int8_t* qg = qx->q + (size_t)group * GS;

        // find the max absolute value in the current group
        float wmax = 0.0f;
#if defined(__AVX2__)
        {
            __m256 vmax = _mm256_setzero_ps();
            const __m256 absmask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
            int i = 0;
            for (; i + 8 <= GS; i += 8) {
                vmax = _mm256_max_ps(vmax, _mm256_and_ps(_mm256_loadu_ps(xg + i), absmask));
            }
            __m128 lo = _mm256_castps256_ps128(vmax);
            __m128 hi = _mm256_extractf128_ps(vmax, 1);
            __m128 m = _mm_max_ps(lo, hi);
            m = _mm_max_ps(m, _mm_movehl_ps(m, m));
            m = _mm_max_ss(m, _mm_shuffle_ps(m, m, 0x55));
            wmax = _mm_cvtss_f32(m);
            for (; i < GS; i++) {
                float val = fabsf(xg[i]);
                if (val > wmax) { wmax = val; }
            }
        }
#else
        for (int i = 0; i < GS; i++) {
            float val = fabsf(xg[i]);
            if (val > wmax) { wmax = val; }
        }
#endif

        // calculate and write the scaling factor
        float scale = wmax / Q_MAX;
        qx->s[group] = scale;

        if (wmax == 0.0f) {
            memset(qg, 0, GS);
            continue;
        }

#if defined(__AVX2__)
        if (GS % 8 == 0) {
            // Same IEEE division and round-half-away-from-zero as the scalar path.
            const __m256 vscale = _mm256_set1_ps(scale);
            const __m256 vhalf = _mm256_set1_ps(0.5f);
            const __m256 vnhalf = _mm256_set1_ps(-0.5f);
            const __m256 vone = _mm256_set1_ps(1.0f);
            int i = 0;
            for (; i + 8 <= GS; i += 8) {
                __m256 v = _mm256_div_ps(_mm256_loadu_ps(xg + i), vscale);
                __m256 t = _mm256_round_ps(v, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);
                __m256 frac = _mm256_sub_ps(v, t);
                t = _mm256_add_ps(t, _mm256_and_ps(_mm256_cmp_ps(frac, vhalf, _CMP_GE_OQ), vone));
                t = _mm256_sub_ps(t, _mm256_and_ps(_mm256_cmp_ps(frac, vnhalf, _CMP_LE_OQ), vone));
                __m256i qi = _mm256_cvtps_epi32(t);
                __m128i i16 = _mm_packs_epi32(_mm256_castsi256_si128(qi), _mm256_extracti128_si256(qi, 1));
                __m128i i8 = _mm_packs_epi16(i16, i16);
                _mm_storel_epi64((__m128i*)(qg + i), i8);
            }
            for (; i < GS; i++) {
                qg[i] = (int8_t) round(xg[i] / scale);
            }
            continue;
        }
#endif
        // calculate and write the quantized values
        for (int i = 0; i < GS; i++) {
            qg[i] = (int8_t) round(xg[i] / scale); // scale, round and clamp
        }
    }
}

/* initialize `n` x quantized tensor (with `size_each` elements), starting from memory pointed at *ptr */
QuantizedTensor *init_quantized_tensors(void **ptr, int n, int size_each) {
    void *p = *ptr;
    QuantizedTensor *res = malloc(n * sizeof(QuantizedTensor));
    if (!res) { perror("quantized tensors"); exit(EXIT_FAILURE); }
    for(int i=0; i<n; i++) {
        /* map quantized int8 values*/
        res[i].q = (int8_t*)p;
        p = (int8_t*)p + size_each;
        /* map scale factors */
        res[i].s = (float*)p;
        p = (float*)p + size_each / GS;
    }
    *ptr = p; // advance ptr to current position
    return res;
}

void memory_map_weights(TransformerWeights *w, Config* p, void* ptr, uint8_t shared_classifier) {
    int head_size = p->dim / p->n_heads;
    // first are the parameters that are kept in fp32 (the rmsnorm (1D) weights)
    float* fptr = (float*) ptr; // cast our pointer to float*
    w->rms_att_weight = fptr;
    fptr += p->n_layers * p->dim;
    w->rms_ffn_weight = fptr;
    fptr += p->n_layers * p->dim;
    w->rms_final_weight = fptr;
    fptr += p->dim;

    // now read all the quantized weights
    ptr = (void*)fptr; // now cast the pointer back to void*
    w->q_tokens = init_quantized_tensors(&ptr, 1, p->vocab_size * p->dim);


    w->wq = init_quantized_tensors(&ptr, p->n_layers, p->dim * (p->n_heads * head_size));
    w->wk = init_quantized_tensors(&ptr, p->n_layers, p->dim * (p->n_kv_heads * head_size));
    w->wv = init_quantized_tensors(&ptr, p->n_layers, p->dim * (p->n_kv_heads * head_size));
    w->wo = init_quantized_tensors(&ptr, p->n_layers, (p->n_heads * head_size) * p->dim);

    w->w1 = init_quantized_tensors(&ptr, p->n_layers, p->dim * p->hidden_dim);
    w->w2 = init_quantized_tensors(&ptr, p->n_layers, p->hidden_dim * p->dim);
    w->w3 = init_quantized_tensors(&ptr, p->n_layers, p->dim * p->hidden_dim);

    w->wcls = shared_classifier ? w->q_tokens : init_quantized_tensors(&ptr, 1, p->dim * p->vocab_size);
}

void read_checkpoint(char* checkpoint, Config* config, TransformerWeights* weights,
                     int* fd, float** data, ssize_t* file_size) {
    FILE *file = fopen(checkpoint, "rb");
    if (!file) { fprintf(stderr, "Couldn't open file %s\n", checkpoint); exit(EXIT_FAILURE); }
    // read in magic number (uint32), has to be 0x616b3432, i.e. "ak42" in ASCII
    uint32_t magic_number;
    if (fread(&magic_number, sizeof(uint32_t), 1, file) != 1) { exit(EXIT_FAILURE); }
    if (magic_number != 0x616b3432) { fprintf(stderr, "Bad magic number\n"); exit(EXIT_FAILURE); }
    // read in the version number (uint32), has to be 2
    int version;
    if (fread(&version, sizeof(int), 1, file) != 1) { exit(EXIT_FAILURE); }
    if (version != 2) { fprintf(stderr, "Bad version %d, need version 2\n", version); exit(EXIT_FAILURE); }
    int header_size = 256; // the header size for version 2 in bytes
    // read in the Config
    if (fread(config, sizeof(Config), 1, file) != 1) { exit(EXIT_FAILURE); }
    // read in flags
    uint8_t shared_classifier; // a byte to indicate if the classifier is shared
    if (fread(&shared_classifier, sizeof(uint8_t), 1, file) != 1) { exit(EXIT_FAILURE); }
    int group_size; // the group size used in quantization
    if (fread(&group_size, sizeof(int), 1, file) != 1) { exit(EXIT_FAILURE); }
    validate_config(config);
    if (group_size <= 0 || group_size > 131071 || group_size % 4 || config->dim % group_size || config->hidden_dim % group_size || shared_classifier > 1) {
        fprintf(stderr, "Invalid quantization group/config\n"); exit(EXIT_FAILURE);
    }
    GS = group_size; // set as global, as it will be used in many places
    struct stat info;
    if (fstat(fileno(file), &info) || !S_ISREG(info.st_mode) || info.st_size > SSIZE_MAX) {
        fprintf(stderr, "Invalid checkpoint file: %s\n", checkpoint);
        exit(EXIT_FAILURE);
    }
    *file_size = (ssize_t)info.st_size;
    validate_checkpoint_size(config, *file_size, 1, shared_classifier, GS);
    *data = mmap(NULL, *file_size, PROT_READ, MAP_PRIVATE, fileno(file), 0);
    fclose(file);
    *fd = -1;
    if (*data == MAP_FAILED) { fprintf(stderr, "mmap failed!\n"); exit(EXIT_FAILURE); }
    void* weights_ptr = ((char*)*data) + header_size; // skip header bytes. char is 1 byte
    memory_map_weights(weights, config, weights_ptr, shared_classifier);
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
    // free QuantizedTensors
    free(t->weights.q_tokens);
    free(t->weights.wq);
    free(t->weights.wk);
    free(t->weights.wv);
    free(t->weights.wo);
    free(t->weights.w1);
    free(t->weights.w2);
    free(t->weights.w3);
    if(t->weights.wcls != t->weights.q_tokens) { free(t->weights.wcls); }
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

// RoPE and attention are shared (noinline) by the sequential and batched
// paths so both execute exactly the same arithmetic in the same order.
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

#ifdef __AVX2__
static inline int32_t hsum_epi32_256(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_srli_si128(s, 8));
    s = _mm_add_epi32(s, _mm_srli_si128(s, 4));
    return _mm_cvtsi128_si32(s);
}

static inline float hsum_ps_256(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

// The activations produced by quantize are in [-127, 127]. Moving the
// weight sign to the activation leaves an unsigned weight magnitude (0..128).
// Two products therefore fit in int16, even for checkpoint weights of -128.
static inline __m256i q8_dot_pairs(__m256i x, __m256i w, __m256i abs_w, __m256i ones) {
    __m256i products = _mm256_maddubs_epi16(abs_w, _mm256_sign_epi8(x, w));
    return _mm256_madd_epi16(products, ones);
}

static int q8_has_neg128(const int8_t* p, int n) {
    const __m256i needle = _mm256_set1_epi8(-128);
    int i = 0;
    for (; i + 32 <= n; i += 32) {
        __m256i v = _mm256_loadu_si256((const __m256i*)(p + i));
        if (_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, needle))) { return 1; }
    }
    for (; i < n; i++) { if (p[i] == -128) { return 1; } }
    return 0;
}

static inline __m256i q8_dot(__m256i x, const int8_t* weights, __m256i ones) {
    __m256i w = _mm256_loadu_si256((const __m256i*)weights);
    return q8_dot_pairs(x, w, _mm256_abs_epi8(w), ones);
}

// Safe path for arbitrary int8 values, including -128 (sign-extend to int16).
static void matmul_safe(float* __restrict xout, QuantizedTensor* __restrict x, QuantizedTensor* __restrict w, int n, int d) {
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < d; i++) {
        const int8_t* wr = w->q + (size_t)i * n;
        const float* sr = w->s + (size_t)i * (n / GS);
        float val = 0.0f;
        for (int j = 0; j + GS <= n; j += GS) {
            __m256i acc = _mm256_setzero_si256();
            int k = 0;
            for (; k + 32 <= GS; k += 32) {
                __m256i a8 = _mm256_loadu_si256((const __m256i*)(x->q + j + k));
                __m256i b8 = _mm256_loadu_si256((const __m256i*)(wr + j + k));
                __m256i a_lo = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(a8));
                __m256i a_hi = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(a8, 1));
                __m256i b_lo = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(b8));
                __m256i b_hi = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(b8, 1));
                acc = _mm256_add_epi32(acc, _mm256_add_epi32(_mm256_madd_epi16(a_lo, b_lo), _mm256_madd_epi16(a_hi, b_hi)));
            }
            int32_t sum = hsum_epi32_256(acc);
            for (; k < GS; k++) sum += (int32_t)x->q[j + k] * wr[j + k];
            val += ((float)sum) * sr[j / GS] * x->s[j / GS];
        }
        xout[i] = val;
    }
}

// Reduce four int32 accumulators to [sum(a0), sum(a1), sum(a2), sum(a3)].
static inline __m128i sum4x8(__m256i a0, __m256i a1, __m256i a2, __m256i a3) {
    __m256i h0 = _mm256_hadd_epi32(a0, a1);
    __m256i h1 = _mm256_hadd_epi32(a2, a3);
    __m256i h2 = _mm256_hadd_epi32(h0, h1);
    return _mm_add_epi32(_mm256_castsi256_si128(h2), _mm256_extracti128_si256(h2, 1));
}

// Matches the scalar codegen: t = wscale * xscale; acc = fma(fsum, t, acc).
void matmul(float* __restrict xout, QuantizedTensor* __restrict x, QuantizedTensor* __restrict w, int n, int d) {
    if (q8_has_neg128(x->q, n)) { matmul_safe(xout, x, w, n, d); return; }
    // Four output rows share the expanded activations. Integer sums are exact and
    // floating-point groups accumulate in their original order for each row.
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < d; i += 4) {
        if (i + 4 <= d) {
            const int8_t* r0 = w->q + (size_t)i * n;
            const int8_t* r1 = r0 + n;
            const int8_t* r2 = r1 + n;
            const int8_t* r3 = r2 + n;
            const float* s0 = w->s + (size_t)i * (n / GS);
            const float* s1 = s0 + (n / GS);
            const float* s2 = s1 + (n / GS);
            const float* s3 = s2 + (n / GS);
            const __m256i vones = _mm256_set1_epi16(1);
            __m128 result = _mm_setzero_ps();
            for (int j = 0; j + GS <= n; j += GS) {
                __m256i a0 = _mm256_setzero_si256();
                __m256i a1 = _mm256_setzero_si256();
                __m256i a2 = _mm256_setzero_si256();
                __m256i a3 = _mm256_setzero_si256();
                if (j + 256 < n) {
                    __builtin_prefetch(r0 + j + 256, 0, 0);
                    __builtin_prefetch(r1 + j + 256, 0, 0);
                    __builtin_prefetch(r2 + j + 256, 0, 0);
                    __builtin_prefetch(r3 + j + 256, 0, 0);
                }
                int k = 0;
                for (; k + 32 <= GS; k += 32) {
                    __m256i xv = _mm256_loadu_si256((const __m256i*)(x->q + j + k));
                    a0 = _mm256_add_epi32(a0, q8_dot(xv, r0 + j + k, vones));
                    a1 = _mm256_add_epi32(a1, q8_dot(xv, r1 + j + k, vones));
                    a2 = _mm256_add_epi32(a2, q8_dot(xv, r2 + j + k, vones));
                    a3 = _mm256_add_epi32(a3, q8_dot(xv, r3 + j + k, vones));
                }
                __m128i sums = sum4x8(a0, a1, a2, a3);
                if (k < GS) {
                    int32_t t0 = 0, t1 = 0, t2 = 0, t3 = 0;
                    for (; k < GS; k++) {
                        int32_t xb = x->q[j + k];
                        t0 += xb * r0[j + k];
                        t1 += xb * r1[j + k];
                        t2 += xb * r2[j + k];
                        t3 += xb * r3[j + k];
                    }
                    sums = _mm_add_epi32(sums, _mm_set_epi32(t3, t2, t1, t0));
                }
                int g = j / GS;
                __m128 weights_scale = _mm_setr_ps(s0[g], s1[g], s2[g], s3[g]);
                __m128 scale = _mm_mul_ps(weights_scale, _mm_set1_ps(x->s[g]));
                __m128 dot = _mm_cvtepi32_ps(sums);
#if defined(__FMA__)
                result = _mm_fmadd_ps(dot, scale, result);
#else
                result = _mm_add_ps(_mm_mul_ps(dot, scale), result);
#endif
            }
            _mm_storeu_ps(xout + i, result);
        } else {
            for (int row = i; row < d; row++) {
                const int8_t* wr = w->q + (size_t)row * n;
                const float* sr = w->s + (size_t)row * (n / GS);
                const __m256i vones = _mm256_set1_epi16(1);
                float val = 0.0f;
                for (int j = 0; j + GS <= n; j += GS) {
                    __m256i acc = _mm256_setzero_si256();
                    int k = 0;
                    for (; k + 32 <= GS; k += 32) {
                        __m256i xv = _mm256_loadu_si256((const __m256i*)(x->q + j + k));
                        acc = _mm256_add_epi32(acc, q8_dot(xv, wr + j + k, vones));
                    }
                    int32_t sum = hsum_epi32_256(acc);
                    for (; k < GS; k++) {
                        sum += (int32_t)x->q[j + k] * wr[j + k];
                    }
                    val += ((float)sum) * sr[j / GS] * x->s[j / GS];
                }
                xout[row] = val;
            }
        }
    }
}
#else
void matmul(float* xout, QuantizedTensor *x, QuantizedTensor *w, int n, int d) {
    int i;
    #pragma omp parallel for private(i)
    for (i = 0; i < d; i++) {
        float val = 0.0f;
        int32_t ival = 0;
        int in = i * n;
        int j;
        for (j = 0; j <= n - GS; j += GS) {
            for (int k = 0; k < GS; k++) ival += ((int32_t)x->q[j+k]) * ((int32_t)w->q[in+j+k]);
            val += ((float)ival) * w->s[(in + j) / GS] * x->s[j / GS];
            ival = 0;
        }
        xout[i] = val;
    }
}
#endif

#if defined(__AVX2__)
static inline __m128 fp_update(__m128 acc, __m128i sums, float wscale, const float* xs) {
    __m128 fsum = _mm_cvtepi32_ps(sums);
    __m128 t = _mm_mul_ps(_mm_set1_ps(wscale), _mm_loadu_ps(xs));
#if defined(__FMA__)
    return _mm_fmadd_ps(fsum, t, acc);
#else
    return _mm_add_ps(_mm_mul_ps(fsum, t), acc);
#endif
}
#endif

// Four prompt tokens share each pass over the weights: one row is loaded once
// and multiplied with four activation vectors. Integer sums are exact and each
// output row accumulates its floating-point groups in the original order, so
// the results match running matmul() four times.
static void matmul_batch4(float* o0, float* o1, float* o2, float* o3,
                          QuantizedTensor* x0, QuantizedTensor* x1,
                          QuantizedTensor* x2, QuantizedTensor* x3,
                          QuantizedTensor* w, int n, int d) {
#if defined(__AVX2__)
    if (q8_has_neg128(x0->q, n) || q8_has_neg128(x1->q, n) ||
        q8_has_neg128(x2->q, n) || q8_has_neg128(x3->q, n)) {
        matmul_safe(o0, x0, w, n, d);
        matmul_safe(o1, x1, w, n, d);
        matmul_safe(o2, x2, w, n, d);
        matmul_safe(o3, x3, w, n, d);
        return;
    }
    const int8_t* q0 = x0->q;
    const int8_t* q1 = x1->q;
    const int8_t* q2 = x2->q;
    const int8_t* q3 = x3->q;
    const float* sx0 = x0->s;
    const float* sx1 = x1->s;
    const float* sx2 = x2->s;
    const float* sx3 = x3->s;
    float xscales[4 * (n / GS)];
    for (int g = 0; g < n / GS; g++) {
        xscales[g*4+0] = sx0[g];
        xscales[g*4+1] = sx1[g];
        xscales[g*4+2] = sx2[g];
        xscales[g*4+3] = sx3[g];
    }
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < d; i++) {
        const int8_t* wr = w->q + (size_t)i * n;
        const float* sr = w->s + (size_t)i * (n / GS);
        const __m256i vones = _mm256_set1_epi16(1);
        __m128 vacc = _mm_setzero_ps();
        for (int j = 0; j + GS <= n; j += GS) {
            __m256i a0 = _mm256_setzero_si256();
            __m256i a1 = _mm256_setzero_si256();
            __m256i a2 = _mm256_setzero_si256();
            __m256i a3 = _mm256_setzero_si256();
            if (j + 256 < n) {
                __builtin_prefetch(wr + j + 256, 0, 0);
            }
            int k = 0;
            for (; k + 32 <= GS; k += 32) {
                __m256i wv = _mm256_loadu_si256((const __m256i*)(wr + j + k));
                __m256i xv0 = _mm256_loadu_si256((const __m256i*)(q0 + j + k));
                __m256i xv1 = _mm256_loadu_si256((const __m256i*)(q1 + j + k));
                __m256i xv2 = _mm256_loadu_si256((const __m256i*)(q2 + j + k));
                __m256i xv3 = _mm256_loadu_si256((const __m256i*)(q3 + j + k));
                __m256i abs_w = _mm256_abs_epi8(wv);
                a0 = _mm256_add_epi32(a0, q8_dot_pairs(xv0, wv, abs_w, vones));
                a1 = _mm256_add_epi32(a1, q8_dot_pairs(xv1, wv, abs_w, vones));
                a2 = _mm256_add_epi32(a2, q8_dot_pairs(xv2, wv, abs_w, vones));
                a3 = _mm256_add_epi32(a3, q8_dot_pairs(xv3, wv, abs_w, vones));
            }
            __m128i sums = sum4x8(a0, a1, a2, a3);
            if (k < GS) {
                int32_t t0 = 0, t1 = 0, t2 = 0, t3 = 0;
                for (; k < GS; k++) {
                    int32_t wb = wr[j + k];
                    t0 += (int32_t)q0[j + k] * wb;
                    t1 += (int32_t)q1[j + k] * wb;
                    t2 += (int32_t)q2[j + k] * wb;
                    t3 += (int32_t)q3[j + k] * wb;
                }
                sums = _mm_add_epi32(sums, _mm_set_epi32(t3, t2, t1, t0));
            }
            vacc = fp_update(vacc, sums, sr[j / GS], xscales + (j / GS) * 4);
        }
        float out[4];
        _mm_storeu_ps(out, vacc);
        o0[i] = out[0];
        o1[i] = out[1];
        o2[i] = out[2];
        o3[i] = out[3];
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
    QuantizedTensor embedding = {w->q_tokens->q + (size_t)token * dim,
                                 w->q_tokens->s + (size_t)token * (dim / GS)};
    dequantize(&embedding, x, dim);

    // forward all the layers
    for(int l = 0; l < p->n_layers; l++) {

        // attention rmsnorm
        rmsnorm(s->xb, x, w->rms_att_weight + l*dim, dim);

        // qkv matmuls for this position
        quantize(&s->xq, s->xb, dim);
        matmul(s->q, &s->xq, w->wq + l, dim, dim);
        matmul(s->k, &s->xq, w->wk + l, dim, kv_dim);
        matmul(s->v, &s->xq, w->wv + l, dim, kv_dim);

        // RoPE relative positional encoding: complex-valued rotate q and k in each head
        // (usa tabelas rope_cos/rope_sin pre-calculadas = mesma formula)
        apply_rope(s->q, s->k, s->rope_cos, s->rope_sin, pos, dim, kv_dim, head_size, s->rope_half);

        // save key,value at this time step (pos) to our kv cache
        int loff = l * p->seq_len * kv_dim; // kv cache layer offset for convenience
        float* key_cache_row = s->key_cache + loff + pos * kv_dim;
        float* value_cache_row = s->value_cache + loff + pos * kv_dim;
        memcpy(key_cache_row, s->k, kv_dim * sizeof(*key_cache_row));
        memcpy(value_cache_row, s->v, kv_dim * sizeof(*value_cache_row));

        // multihead attention. iterate over all heads
        attention(s->q, s->att, s->key_cache, s->value_cache, s->xb,
                  loff, pos, kv_dim, head_size, p->n_heads, kv_mul, p->seq_len);

        // final matmul to get the output of the attention
        quantize(&s->xq, s->xb, dim);
        matmul(s->xb2, &s->xq, w->wo + l, dim, dim);

        // residual connection back into x
        for (int i = 0; i < dim; i++) {
            x[i] += s->xb2[i];
        }

        // ffn rmsnorm
        rmsnorm(s->xb, x, w->rms_ffn_weight + l*dim, dim);

        // Now for FFN in PyTorch we have: self.w2(F.silu(self.w1(x)) * self.w3(x))
        // first calculate self.w1(x) and self.w3(x)
        quantize(&s->xq, s->xb, dim);
        matmul(s->hb, &s->xq, w->w1 + l, dim, hidden_dim);
        matmul(s->hb2, &s->xq, w->w3 + l, dim, hidden_dim);

        // SwiGLU non-linearity
        for (int i = 0; i < hidden_dim; i++) {
            float val = s->hb[i];
            // silu(x)=x*σ(x), where σ(x) is the logistic sigmoid
            val *= (1.0f / (1.0f + expf(-val)));
            // elementwise multiply with w3(x)
            val *= s->hb2[i];
            s->hb[i] = val;
        }

        // final matmul to get the output of the ffn
        quantize(&s->hq, s->hb, hidden_dim);
        matmul(s->xb, &s->hq, w->w2 + l, hidden_dim, dim);

        // residual connection
        for (int i = 0; i < dim; i++) {
            x[i] += s->xb[i];
        }
    }

    // Prompt positions only need the KV cache, not vocabulary logits.
    if (!need_logits) return NULL;

    // final rmsnorm
    rmsnorm(x, x, w->rms_final_weight, dim);

    // classifier into logits
    quantize(&s->xq, x, dim);
    matmul(s->logits, &s->xq, w->wcls, dim, p->vocab_size);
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
    int8_t* xq_q = malloc((size_t)B * dim * sizeof(int8_t));
    float* xq_s = malloc((size_t)B * (dim / GS) * sizeof(float));
    int8_t* hq_q = malloc((size_t)B * hidden_dim * sizeof(int8_t));
    float* hq_s = malloc((size_t)B * (hidden_dim / GS) * sizeof(float));
    if (!x || !xb || !xb2 || !hb || !hb2 || !q || !k || !v ||
        !xq_q || !xq_s || !hq_q || !hq_s) {
        fprintf(stderr, "prefill allocation failed\n");
        exit(EXIT_FAILURE);
    }

    QuantizedTensor xq[B];
    QuantizedTensor hq[B];
    for (int b = 0; b < B; b++) {
        xq[b].q = xq_q + (size_t)b * dim;
        xq[b].s = xq_s + (size_t)b * (dim / GS);
        hq[b].q = hq_q + (size_t)b * hidden_dim;
        hq[b].s = hq_s + (size_t)b * (hidden_dim / GS);
    }

    for (int base = 0; base < n_tokens; base += B) {
        for (int b = 0; b < B; b++) {
            int token = tokens[base + b];
            QuantizedTensor embedding = { w->q_tokens->q + (size_t)token * dim,
                                          w->q_tokens->s + (size_t)token * (dim / GS) };
            dequantize(&embedding, x + (size_t)b * dim, dim);
        }

        for (int l = 0; l < p->n_layers; l++) {
            for (int b = 0; b < B; b++) {
                rmsnorm(xb + (size_t)b * dim, x + (size_t)b * dim,
                        w->rms_att_weight + l*dim, dim);
                quantize(&xq[b], xb + (size_t)b * dim, dim);
            }
            matmul_batch4(q, q + dim, q + 2*dim, q + 3*dim,
                          &xq[0], &xq[1], &xq[2], &xq[3], w->wq + l, dim, dim);
            matmul_batch4(k, k + kv_dim, k + 2*kv_dim, k + 3*kv_dim,
                          &xq[0], &xq[1], &xq[2], &xq[3], w->wk + l, dim, kv_dim);
            matmul_batch4(v, v + kv_dim, v + 2*kv_dim, v + 3*kv_dim,
                          &xq[0], &xq[1], &xq[2], &xq[3], w->wv + l, dim, kv_dim);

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
                quantize(&xq[b], xb + (size_t)b * dim, dim);
            }
            matmul_batch4(xb2, xb2 + dim, xb2 + 2*dim, xb2 + 3*dim,
                          &xq[0], &xq[1], &xq[2], &xq[3], w->wo + l, dim, dim);
            for (int b = 0; b < B; b++) {
                for (int i = 0; i < dim; i++) {
                    x[(size_t)b * dim + i] += xb2[(size_t)b * dim + i];
                }
            }

            for (int b = 0; b < B; b++) {
                rmsnorm(xb + (size_t)b * dim, x + (size_t)b * dim,
                        w->rms_ffn_weight + l*dim, dim);
                quantize(&xq[b], xb + (size_t)b * dim, dim);
            }
            matmul_batch4(hb, hb + hidden_dim, hb + 2*hidden_dim, hb + 3*hidden_dim,
                          &xq[0], &xq[1], &xq[2], &xq[3], w->w1 + l, dim, hidden_dim);
            matmul_batch4(hb2, hb2 + hidden_dim, hb2 + 2*hidden_dim, hb2 + 3*hidden_dim,
                          &xq[0], &xq[1], &xq[2], &xq[3], w->w3 + l, dim, hidden_dim);
            for (int b = 0; b < B; b++) {
                float* hbb = hb + (size_t)b * hidden_dim;
                float* hb2b = hb2 + (size_t)b * hidden_dim;
                for (int i = 0; i < hidden_dim; i++) {
                    float val = hbb[i];
                    // silu(x)=x*σ(x), where σ(x) is the logistic sigmoid
                    val *= (1.0f / (1.0f + expf(-val)));
                    // elementwise multiply with w3(x)
                    val *= hb2b[i];
                    hbb[i] = val;
                }
                quantize(&hq[b], hbb, hidden_dim);
            }
            matmul_batch4(xb, xb + dim, xb + 2*dim, xb + 3*dim,
                          &hq[0], &hq[1], &hq[2], &hq[3], w->w2 + l, hidden_dim, dim);
            for (int b = 0; b < B; b++) {
                for (int i = 0; i < dim; i++) {
                    x[(size_t)b * dim + i] += xb[(size_t)b * dim + i];
                }
            }
        }

        if (need_logits && base + B == n_tokens) {
            float* xlast = x + (size_t)(B - 1) * dim;
            rmsnorm(xlast, xlast, w->rms_final_weight, dim);
            quantize(&xq[B - 1], xlast, dim);
            matmul(s->logits, &xq[B - 1], w->wcls, dim, p->vocab_size);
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
    free(xq_q);
    free(xq_s);
    free(hq_q);
    free(hq_s);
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
    // sufixo atual: ultimos N-1 tokens
    int suf_start = n - (N - 1);
    for (int i = 0; i + N <= n; i++) {
        // compara h[i .. i+N-2] com h[suf_start .. n-1]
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

// vazamento de dataset: citacoes/lixo estrutural de artigo, enumeracao, meta-texto
static int text_has_leak(const char* s) {
    if (s == NULL) { return 0; }
    size_t n = strlen(s);
    // 1) citacao entre colchetes com numero/pdf: "[3, 4]", "[pdf", "[12]"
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
    // 2) enumeracao de item: " a) ", " b) ", "1)" isolado
    for (size_t i = 1; i + 1 < n; i++) {
        if ((s[i] == ')' ) && (s[i-1] >= 'a' && s[i-1] <= 'z') && (s[i+1]==' '||s[i+1]=='\n')) { return 1; }
    }
    // 3) muitos simbolos de markdown/formatacao seguidos (***, ###, ~~~)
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
        for (int q=0; q<sampler->vocab_size; q++) { logits[q] /= sampler->temperature; }
        // apply softmax to the logits to get the probabilities for next token
        softmax(logits, sampler->vocab_size);
        // min-p: descarta tokens com prob < min_p * max_prob (melhor que top_p p/ modelos pequenos)
        if (sampler->min_p > 0.0f) {
            float maxp = 0.0f;
            for (int q = 0; q < sampler->vocab_size; q++) { if (logits[q] > maxp) maxp = logits[q]; }
            float thresh = maxp * sampler->min_p;
            float sum = 0.0f;
            for (int q = 0; q < sampler->vocab_size; q++) {
                if (logits[q] < thresh) { logits[q] = 0.0f; } else { sum += logits[q]; }
            }
            if (sum > 0.0f) { for (int q = 0; q < sampler->vocab_size; q++) { logits[q] /= sum; } }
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
        // evita respostas degeneradas tipo "," ou "." para prompts casuais.
        int all_punct = (*p != '\0');
        for (char* q = p; *q; q++) {
            if (!strchr(",.;:!?-…\"'", *q) && *q != '\0') { all_punct = 0; break; }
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
