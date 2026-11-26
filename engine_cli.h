#ifndef TESTING
#include <errno.h>
#ifdef _OPENMP
#include <omp.h>
#endif

static int parse_int(const char* arg) {
    char* end;
    errno = 0;
    long value = strtol(arg, &end, 10);
    if (end == arg || *end || errno || value < INT_MIN || value > INT_MAX) {
        fprintf(stderr, "Invalid integer: %s\n", arg);
        exit(EXIT_FAILURE);
    }
    return (int)value;
}

static float parse_float(const char* arg) {
    char* end;
    errno = 0;
    float value = strtof(arg, &end);
    // Inspect IEEE-754 bits because the optimized build assumes finite floats.
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    if (end == arg || *end || errno || (bits & 0x7f800000u) == 0x7f800000u) {
        fprintf(stderr, "Invalid number: %s\n", arg);
        exit(EXIT_FAILURE);
    }
    return value;
}

static void print_usage(FILE* output) {
    fprintf(output, "Uso: run ou runq <checkpoint> [opções]\n");
    fprintf(output, "  -I <path>   Prompt tokenizado int32 (IDs validados; generate/sft)\n");
    fprintf(output, "  -m sft      Prompt de usuario com EOS, compativel com finetune.py\n");
    fprintf(output, "  -e <int>    1: resposta curta (legado); 0: resposta completa ate EOS/limite\n");
    fprintf(output, "  -t <float>  temperature in [0,inf], default 1.0\n");
    fprintf(output, "  -p <float>  p value in top-p (nucleus) sampling in [0,1] default 0.9\n");
    fprintf(output, "  -s <int>    seed, 0 gera uma seed aleatória\n");
    fprintf(output, "  -n <int>    number of steps to run for, default 256. 0 = max_seq_len\n");
    fprintf(output, "  -N <int>    limite de tokens novos; 0 usa o espaco restante\n");
    fprintf(output, "  -A <1..10>  limite de tentativas por resposta (padrão 10)\n");
    fprintf(output, "  -S <0|1>    streaming em pipe; RS (0x1e) sinaliza nova tentativa\n");
    fprintf(output, "  -i <string> input prompt\n");
    fprintf(output, "  -z <string> optional path to custom tokenizer\n");
    fprintf(output, "  -m <string> mode: generate|sft|chat, default: generate\n");
    fprintf(output, "  -y <string> (optional) system prompt in chat mode\n");
    fprintf(output, "  -k <int>    top-k (0 = off), default 40\n");
    fprintf(output, "  -r <float>  repetition penalty (1.0 = off), default 1.1\n");
    fprintf(output, "  -l <int>    repetition window, default 64\n");
    fprintf(output, "  -a <float>  min-p sampling (0 = off), ex: 0.05\n");
    fprintf(output, "  -g <int>    no-repeat n-gram (0 = off), ex: 3\n");
    fprintf(output, "  -Q <float>  prob. de proibir '?' (resposta sem pergunta), default 0.5\n");
}

static void error_usage(void) {
    print_usage(stderr);
    exit(EXIT_FAILURE);
}

int main(int argc, char *argv[]) {

    if (argc == 2 && (!strcmp(argv[1], "-h") || !strcmp(argv[1], "--help"))) {
        print_usage(stdout);
        return 0;
    }
#ifdef _OPENMP
    if (!getenv("OMP_NUM_THREADS")) {
        int available = omp_get_max_threads();
        omp_set_num_threads(available < 2 ? available : 2);
    }
#endif

    // default parameters
    char *checkpoint_path = NULL;  // e.g. out/model.bin
    char *tokenizer_path = "tokenizer.bin";
    float temperature = 1.0f;   // 0.0 = greedy deterministic. 1.0 = original. don't set higher
    float topp = 0.9f;          // top-p in nucleus sampling. 1.0 = off. 0.9 works well, but slower
    int steps = 256;            // number of steps to run for
    char *prompt = NULL;        // prompt string
    int seed = 0; // seed rng with time by default
    char *mode = "generate";    // generate|chat
    char *system_prompt = NULL; // the (optional) system prompt to use in chat mode
    int top_k = 40;               // top-k sampling (0 = off)
    float repeat_penalty = 1.1f;  // penalidade de repeticao (1.0 = off)
    int repeat_last_n = 64;       // janela da penalidade de repeticao
    float min_p = 0.0f;           // min-p sampling (0 = off)
    int no_repeat_ngram = 0;      // bloqueia n-grams repetidos (0 = off)

    // poor man's C argparse so we can override the defaults above from the command line
    if (argc >= 2) { checkpoint_path = argv[1]; } else { error_usage(); }
    for (int i = 2; i < argc; i+=2) {
        // do some basic validation
        if (i + 1 >= argc) { error_usage(); } // must have arg after flag
        if (argv[i][0] != '-') { error_usage(); } // must start with dash
        if (strlen(argv[i]) != 2) { error_usage(); } // must be -x (one dash, one letter)
        // read in the args
        if (argv[i][1] == 't') { temperature = parse_float(argv[i + 1]); }
        else if (argv[i][1] == 'p') { topp = parse_float(argv[i + 1]); }
        else if (argv[i][1] == 's') { seed = parse_int(argv[i + 1]); }
        else if (argv[i][1] == 'n') { steps = parse_int(argv[i + 1]); }
        else if (argv[i][1] == 'N') { g_max_new_tokens = parse_int(argv[i + 1]); }
        else if (argv[i][1] == 'A') { g_attempt_limit = parse_int(argv[i + 1]); }
        else if (argv[i][1] == 'S') { g_stream = parse_int(argv[i + 1]) != 0; }
        else if (argv[i][1] == 'i') { prompt = argv[i + 1]; }
        else if (argv[i][1] == 'z') { tokenizer_path = argv[i + 1]; }
        else if (argv[i][1] == 'm') { mode = argv[i + 1]; }
        else if (argv[i][1] == 'y') { system_prompt = argv[i + 1]; }
        else if (argv[i][1] == 'k') { top_k = parse_int(argv[i + 1]); }
        else if (argv[i][1] == 'r') { repeat_penalty = parse_float(argv[i + 1]); }
        else if (argv[i][1] == 'l') { repeat_last_n = parse_int(argv[i + 1]); }
        else if (argv[i][1] == 'a') { min_p = parse_float(argv[i + 1]); }
        else if (argv[i][1] == 'g') { no_repeat_ngram = parse_int(argv[i + 1]); }
        else if (argv[i][1] == 'I') { g_input_tokens_path = argv[i + 1]; }
        else if (argv[i][1] == 'e') { g_single_sentence = parse_int(argv[i + 1]) != 0; }
        else if (argv[i][1] == 'Q') { g_noq_prob = parse_float(argv[i + 1]); }
        else { error_usage(); }
    }

    if (g_attempt_limit < 1 || g_attempt_limit > 10 || g_max_new_tokens < 0 || repeat_last_n < 0 || repeat_last_n > 8192 ||
        no_repeat_ngram < 0 || no_repeat_ngram > 8192 || top_k < 0 ||
        g_noq_prob < 0 || g_noq_prob > 1 || min_p < 0 || min_p > 1 ||
        repeat_penalty <= 0 || seed < 0) {
        fprintf(stderr, "Invalid sampling parameters\n");
        return EXIT_FAILURE;
    }
    if (strcmp(mode, "generate") && strcmp(mode, "sft") && strcmp(mode, "chat")) {
        fprintf(stderr, "Modo invalido: %s\n", mode);
        error_usage();
    }
    unsigned long long rng_seed = (unsigned long long)seed;
    // parameter validation/overrides
    if (rng_seed <= 0) {
        // entropia sub-segundo: cada chamada pega uma sequencia diferente
        struct timespec _ts;
        clock_gettime(CLOCK_REALTIME, &_ts);
        rng_seed = (unsigned long long)_ts.tv_sec * 1000000007ULL ^ (unsigned long long)_ts.tv_nsec;
    }
    if (temperature < 0.0) temperature = 0.0;
    if (topp < 0.0 || 1.0 < topp) topp = 0.9;
    if (steps < 0) steps = 0;

    // build the Transformer via the model .bin file
    Transformer transformer;
    build_transformer_with_limit(&transformer, checkpoint_path, steps);
    if (steps == 0 || steps > transformer.config.seq_len) steps = transformer.config.seq_len; // override to ~max length

    // build the Tokenizer via the tokenizer .bin file
    Tokenizer tokenizer;
    build_tokenizer(&tokenizer, tokenizer_path, transformer.config.vocab_size);
    build_banned(&tokenizer); // marca tokens nao-latinos (CJK etc.) p/ nao gerar

    // build the Sampler
    Sampler sampler;
    build_sampler(&sampler, transformer.config.vocab_size, temperature, topp, rng_seed, top_k, repeat_penalty, repeat_last_n, min_p, no_repeat_ngram);

    if (strcmp(mode, "generate") == 0 || strcmp(mode, "sft") == 0) {
        g_sft_prompt = strcmp(mode, "sft") == 0;
        generate(&transformer, &tokenizer, &sampler, prompt, steps);
    } else {
        chat(&transformer, &tokenizer, &sampler, prompt, system_prompt, steps);
    }

    // memory and file handles cleanup
    free(g_dyn_banned);
    free(g_banned);
    free_sampler(&sampler);
    free_tokenizer(&tokenizer);
    free_transformer(&transformer);
    return 0;
}
#endif
