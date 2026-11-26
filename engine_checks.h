#ifndef ENGINE_CHECKS_H
#define ENGINE_CHECKS_H
/* Validate before pointer arithmetic, allocations or memory mapping. */
static size_t checked_add(size_t a, size_t b) {
    if (b > SIZE_MAX - a) { fprintf(stderr, "Checkpoint size overflow\n"); exit(EXIT_FAILURE); }
    return a + b;
}
static size_t checked_mul(size_t a, size_t b) {
    if (a && b > SIZE_MAX / a) { fprintf(stderr, "Checkpoint size overflow\n"); exit(EXIT_FAILURE); }
    return a * b;
}
static void validate_config(const Config *p) {
    if (p->dim <= 0 || p->hidden_dim <= 0 || p->n_layers <= 0 ||
        p->n_heads <= 0 || p->n_kv_heads <= 0 || p->vocab_size < 259 || p->seq_len <= 0 ||
        p->dim % p->n_heads || p->n_heads % p->n_kv_heads || (p->dim / p->n_heads) % 2 ||
        (int64_t)p->dim * p->vocab_size > INT_MAX ||
        (int64_t)p->dim * p->hidden_dim > INT_MAX ||
        (int64_t)p->dim * p->dim > INT_MAX ||
        (int64_t)p->n_layers * p->dim > INT_MAX ||
        (int64_t)p->n_layers * p->seq_len * p->dim > INT_MAX ||
        (int64_t)p->n_heads * p->seq_len > INT_MAX) {
        fprintf(stderr, "Invalid/unsupported checkpoint dimensions\n"); exit(EXIT_FAILURE);
    }
}
static void validate_checkpoint_size(const Config *p, ssize_t actual, int quantized, int shared, int gs) {
    size_t d = p->dim, h = p->hidden_dim, l = p->n_layers;
    size_t kv = d / p->n_heads * p->n_kv_heads;
    size_t embeddings = checked_mul(d, p->vocab_size);
    size_t matrices = checked_add(checked_mul(2, checked_mul(d,d)), checked_mul(2,checked_mul(d,kv)));
    matrices = checked_add(matrices, checked_mul(3, checked_mul(d,h)));
    matrices = checked_add(checked_mul(l,matrices), checked_mul(shared ? 1 : 2,embeddings));
    size_t norms = checked_mul(checked_add(checked_mul(2,l),1),d);
    size_t expected;
    if (quantized) {
        expected = checked_add(256, checked_mul(norms,4));
        expected = checked_add(expected, checked_add(matrices,checked_mul(matrices/gs,4)));
    } else {
        size_t rope = checked_mul(p->seq_len,d/p->n_heads);
        expected = checked_add(sizeof(Config),checked_mul(checked_add(checked_add(matrices,norms),rope),4));
    }
    if (actual < 0 || (size_t)actual < expected) {
        fprintf(stderr, "Truncated checkpoint: expected at least %zu bytes, got %zd\n", expected, actual);
        exit(EXIT_FAILURE);
    }
}
#endif
