/* Build with -DENGINE_SOURCE='"/absolute/path/runq.c"' (-DOPTIMIZED for prefill). */
#define TESTING
#include ENGINE_SOURCE
#include <sys/resource.h>
static double now_seconds(void) {
    struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}
int main(int argc, char **argv) {
    if (argc != 6 && argc != 7) return 2;
    Transformer t;
    double start = now_seconds();
    build_transformer(&t, argv[1]);
    double loaded = now_seconds();
    Tokenizer tok; build_tokenizer(&tok, argv[2], t.config.vocab_size);
    int steps = atoi(argv[5]);
    if (steps < 1 || steps > t.config.seq_len) return 3;
    int *tokens, n;
    if (argc == 7) {
        FILE *input = fopen(argv[6], "rb");
        if (!input) { perror("prompt tokens"); return 3; }
        size_t capacity = ((size_t)steps + 1) * sizeof(*tokens);
        tokens = malloc(capacity);
        if (!tokens) { perror("tokens"); return 3; }
        size_t bytes = fread(tokens, 1, capacity, input);
        int failed = ferror(input);
        fclose(input);
        if (failed || !bytes || bytes % sizeof(*tokens) || bytes == capacity) return 3;
        n = (int)(bytes / sizeof(*tokens));
        for (int i = 0; i < n; ++i) {
            if (tokens[i] < 0 || tokens[i] >= t.config.vocab_size) return 3;
        }
    } else {
        tokens = malloc((strlen(argv[3]) + 3) * sizeof(*tokens));
        if (!tokens) { perror("tokens"); return 3; }
        encode(&tok, argv[3], 1, 0, tokens, &n);
    }
    FILE *out = fopen(argv[4], "wb");
    if (!out || steps < n) return 3;
    int token = tokens[0];
    double begin = now_seconds(), pref = begin;
    int start_pos = 0;
#ifdef OPTIMIZED
    start_pos = prefill_enabled() ? (n / 4) * 4 : 0;
    if (start_pos) {
        prefill_prompt(&t, tokens, start_pos, start_pos == n);
        if (start_pos == n) {
            pref = now_seconds();
            fwrite(t.state.logits, sizeof(float), t.config.vocab_size, out);
            token = sample_argmax(t.state.logits, t.config.vocab_size);
        } else {
            token = tokens[start_pos];
        }
    }
#endif
    for (int pos=start_pos; pos<steps; pos++) {
        float *logits;
#ifdef OPTIMIZED
        logits = forward_ex(&t, token, pos, pos >= n-1);
#else
        logits = forward(&t, token, pos);
#endif
        if (pos < n-1) token = tokens[pos+1];
        else {
            if (pos == n-1) pref = now_seconds();
            fwrite(logits, sizeof(float), t.config.vocab_size, out);
            token = sample_argmax(logits, t.config.vocab_size);
        }
    }
    double end = now_seconds();
    struct rusage usage; getrusage(RUSAGE_SELF, &usage);
    printf("{\"load_s\":%.6f,\"prefill_s\":%.6f,\"decode_s\":%.6f,\"decode_tokens\":%d,\"rss_kib\":%ld,\"prompt_tokens\":%d}\n",loaded-start,pref-begin,end-pref,steps-n,usage.ru_maxrss,n);
    fclose(out); free(tokens); free_tokenizer(&tok); free_transformer(&t);
    return 0;
}
