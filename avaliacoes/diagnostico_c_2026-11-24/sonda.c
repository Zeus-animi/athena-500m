/* Sonda dos kernels de produção. Alimenta uma continuação fixa nos dois motores. */
#define TESTING
#include ENGINE_SOURCE
#include <sys/resource.h>

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + 1e-9 * t.tv_nsec;
}

int main(int argc, char **argv) {
    if (argc != 5) return 2;
    int prompt_len = atoi(argv[3]);
    int ids[1024];
    FILE *input = fopen(argv[2], "rb");
    if (!input) return 2;
    int total = (int)fread(ids, sizeof(int), 1024, input);
    fclose(input);
    if (prompt_len < 1 || total <= prompt_len || total >= 1024) return 2;
    Transformer tr;
    double start = now();
    build_transformer_with_limit(&tr, argv[1], total);
    int vocab = tr.config.vocab_size;
    for (int i = 0; i < total; ++i) if (ids[i] < 0 || ids[i] >= vocab) return 2;
    int rows = total - prompt_len + 1;
    size_t bytes = (size_t)vocab * sizeof(float);
    float *out = malloc(bytes * rows);
    if (!out) return 3;
    double ready = now();
    int batch = prefill_enabled() ? (prompt_len / 4) * 4 : 0;
    if (batch) prefill_prompt(&tr, ids, batch, batch == prompt_len);
    for (int i = batch; i < prompt_len; ++i) forward_ex(&tr, ids[i], i, i+1 == prompt_len);
    double pref = now();
    memcpy(out, tr.state.logits, bytes);
    for (int i = prompt_len; i < total; ++i) {
        float *logits = forward_ex(&tr, ids[i], i, 1);
        memcpy(out+(size_t)(i-prompt_len+1)*vocab, logits, bytes);
    }
    double stop = now();
    FILE *f = fopen(argv[4], "wb");
    if (!f || fwrite(out, bytes, rows, f) != (size_t)rows || fclose(f)) return 3;
    struct rusage usage;
    getrusage(RUSAGE_SELF, &usage);
    printf("{\"load_s\":%.6f,\"prefill_s\":%.6f,\"decode_s\":%.6f,\"rss_kib\":%ld}\n",
           ready-start,pref-ready,stop-pref,usage.ru_maxrss);
    free(out);
    free_transformer(&tr);
    return 0;
}
