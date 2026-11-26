static const char *g_input_tokens_path = NULL; // optional checked int32 token prompt
// In pipe mode, ASCII RS retracts the preceding (provisional) attempt.
static int g_stream = 0;
static int g_attempt_limit = 10;
static int g_max_new_tokens = 0;
static int g_sft_prompt = 0; // User turn ends with EOS, as in finetune.py
static int g_single_sentence = 1; // -e 0 allows complete multi-sentence answers

// Bytes up to *safe can be streamed immediately. Keep a possible marker
// prefix (and its separator) private until the next token disambiguates it.
static int stop_at_output_artifact(char *text, size_t *len, size_t *safe) {
    static const char marker[] = "ezidadeação";
    const size_t marker_len = sizeof(marker) - 1;
    size_t i = *safe;
    int found = 0;
    for (; i < *len; ++i) {
        size_t remaining = *len - i;
        size_t count = remaining < marker_len ? remaining : marker_len;
        if (text[i] == marker[0] && memcmp(text + i, marker, count) == 0) {
            found = remaining >= marker_len;
            break;
        }
    }
    while (i > *safe && isspace((unsigned char)text[i - 1])) --i;
    *safe = i;
    if (found) {
        text[i] = '\0';
        *len = i;
    }
    return found;
}

// Fix only complete, unambiguous conversational forms. The space in each
// entry describes the spelling; the original letters are copied verbatim.
// In particular "porque", "agente" and "demais" are valid unsplit words.
static const char *const spaced_phrases[] = {
    "hoje foi", "hoje amanheceu", "hoje mesmo", "hoje não",
    "eu não", "eu sou", "eu prefiro", "você acha", "você consegue",
    "você pediu", "você não", "não sei", "não tenho", "não quiser",
    "muito bom", "muito obrigado", "muito mais", "tudo bem", "tudo certo",
    "por favor", "por enquanto", "com certeza", "boa tarde", "boa noite",
    "boa sorte", "bom dia", "meu nome", "minha mãe", "minha rotina",
    "isso aqui", "isso mesmo", "ela não", "ele não"
};

static int space_boundary(unsigned char c) {
    return isspace(c) || c == ',' || c == '!' || c == '?' || c == ';';
}

// Inspect only unpublished bytes. A prefix at the end of a chunk is held
// until its right boundary is known, including when EOS is that boundary.
static size_t restore_word_spaces(char **buf, size_t *len, size_t *cap,
                                  size_t start, int final) {
    char *s = *buf;
    for (size_t i = start; i < *len; ++i) {
        if (i && !isspace((unsigned char)s[i-1])) continue;
        for (size_t r = 0; r < sizeof spaced_phrases / sizeof *spaced_phrases; ++r) {
            const char *rule = spaced_phrases[r];
            size_t j = i, split = 0;
            while (*rule && j < *len) {
                if (*rule == ' ') { split = j; ++rule; continue; }
                unsigned char c = (unsigned char)s[j];
                if (c >= 'A' && c <= 'Z') c += 'a' - 'A';
                if (c != (unsigned char)*rule) break;
                ++j;
                ++rule;
            }
            if (j == *len && !final) return i;
            if (*rule) continue;
            if (j < *len && !space_boundary((unsigned char)s[j])) {
                // A period inside a hostname or identifier isn't a word end.
                if (s[j] != '.') continue;
                if (j + 1 == *len && !final) return i;
                if (j + 1 < *len && !space_boundary((unsigned char)s[j+1])) continue;
            }
            if (*len + 2 > *cap) {
                size_t capacity = checked_mul(*cap, 2);
                char *grown = realloc(s, capacity);
                if (!grown) { perror("word spacing allocation"); exit(EXIT_FAILURE); }
                *buf = s = grown;
                *cap = capacity;
            }
            memmove(s + split + 1, s + split, *len - split + 1);
            s[split] = ' ';
            ++*len;
            i = j;
            break;
        }
    }
    return *len;
}

static int prepare_output(char **text, size_t *len, size_t *cap, size_t *safe) {
    size_t spaced = restore_word_spaces(text, len, cap, *safe, 0);
    int stopped = stop_at_output_artifact(*text, len, safe);
    if (*safe > spaced) *safe = spaced;
    return stopped;
}

// Accept digits and Latin letters, including single-character Portuguese answers.
static int text_is_degenerate(const char *text) {
    if (!text) return 1;
    const unsigned char *p = (const unsigned char *)text;
    for (; *p; ++p) {
        if ((*p >= 'A' && *p <= 'Z') || (*p >= 'a' && *p <= 'z') ||
            (*p >= '0' && *p <= '9')) return 0;
        if (*p == 0xc3 && p[1] >= 0x80 && p[1] <= 0xbf &&
            p[1] != 0x97 && p[1] != 0xb7) return 0;
    }
    return 1;
}

void generate(Transformer *transformer, Tokenizer *tokenizer, Sampler *sampler, char *prompt, int steps) {
    char *empty_prompt = "";
    if (prompt == NULL) { prompt = empty_prompt; }

    // SFTDataset strips content and appends EOS to every user turn.
    char *normalized_prompt = NULL;
    if (g_sft_prompt) {
        normalized_prompt = strdup(prompt);
        if (!normalized_prompt) { perror("prompt allocation"); exit(EXIT_FAILURE); }
        prompt = normalized_prompt;
        while (*prompt && isspace((unsigned char)*prompt)) prompt++;
        size_t length = strlen(prompt);
        while (length && isspace((unsigned char)prompt[length-1])) prompt[--length] = '\0';
    }
    // encode the (string) prompt into tokens sequence
    int num_prompt_tokens = 0;
    int *prompt_tokens;
    if (g_input_tokens_path) {
        FILE *input = fopen(g_input_tokens_path, "rb");
        if (!input) { perror("token prompt"); exit(EXIT_FAILURE); }
        prompt_tokens = malloc(((size_t)steps + 1) * sizeof(int));
        if (!prompt_tokens) { perror("token prompt allocation"); exit(EXIT_FAILURE); }
        size_t bytes = fread(prompt_tokens, 1, ((size_t)steps + 1) * sizeof(int), input);
        int failed = ferror(input);
        fclose(input);
        if (failed || bytes == 0 || bytes % sizeof(int) || bytes / sizeof(int) > (size_t)steps) {
            fprintf(stderr, "Invalid token prompt length; must fit -n/context\n"); exit(EXIT_FAILURE);
        }
        num_prompt_tokens = bytes / sizeof(int);
        for (int i = 0; i < num_prompt_tokens; i++) {
            if (prompt_tokens[i] < 0 || prompt_tokens[i] >= tokenizer->vocab_size) {
                fprintf(stderr, "Invalid prompt token ID\n"); exit(EXIT_FAILURE);
            }
        }
    } else {
        prompt_tokens = malloc((strlen(prompt)+3) * sizeof(int));
        if (!prompt_tokens) { perror("prompt allocation"); exit(EXIT_FAILURE); }
        encode(tokenizer, prompt, 1, g_sft_prompt, prompt_tokens, &num_prompt_tokens);
    }
    free(normalized_prompt);
    if (num_prompt_tokens < 1) {
        fprintf(stderr, "something is wrong, expected at least 1 prompt token\n");
        exit(EXIT_FAILURE);
    }

    if (num_prompt_tokens > steps) {
        fprintf(stderr, "Prompt com %d tokens excede o limite de %d; reduza o prompt ou aumente -n.\n", num_prompt_tokens, steps);
        free(prompt_tokens);
        exit(EXIT_FAILURE);
    }

    int first_pos = num_prompt_tokens - 1;
    if (g_max_new_tokens && steps - first_pos > g_max_new_tokens) {
        steps = first_pos + g_max_new_tokens;
    }
    char* text = NULL;
    size_t text_len = 0, text_cap = 0;
    int accepted = 0, last_pos = first_pos;
    int terminal_stream = isatty(STDOUT_FILENO);
    size_t logits_size = (size_t)tokenizer->vocab_size * sizeof(float);
    float* prompt_logits = g_attempt_limit > 1 ? malloc(logits_size) : NULL;
    if (g_attempt_limit > 1 && !prompt_logits) { perror("prompt logits"); exit(EXIT_FAILURE); }

    // Prepare the whole prompt once, including the scalar tail. Retries
    // overwrite only response positions in the KV cache.
    int batched = prefill_enabled() ? num_prompt_tokens / 4 * 4 : 0;
    if (batched) {
        prefill_prompt(transformer, prompt_tokens, batched, batched == num_prompt_tokens);
    }
    for (int pos = batched; pos < num_prompt_tokens; pos++) {
        forward_ex(transformer, prompt_tokens[pos], pos, pos == first_pos);
    }
    if (prompt_logits) memcpy(prompt_logits, transformer->state.logits, logits_size);
    long decode_start = time_in_ms();
    int output_tokens = 0;

    // limpa bans dinamicos desta geracao
    memset(g_dyn_banned, 0, sampler->vocab_size);
    // decide se esta resposta roda em modo "sem pergunta" (proibe tokens com '?')
    g_noq_active = (g_noq_prob > 0.0f) &&
                   (g_noq_prob >= 1.0f || random_f32(&sampler->rng_state) < g_noq_prob);

    for (int attempt = 0; attempt < g_attempt_limit; attempt++) {
        // zera o historico do sampler a cada tentativa
        sampler->n_recent = 0;
        sampler->n_hist = 0;
        text_len = 0;
        if (text != NULL) { text[0] = '\0'; }

        int pos = first_pos;
        int token = prompt_tokens[pos];
        int printed = 0;
        int first_gen = -1, last_gen = -1;
        int aborted = 0, stopped = 0, streaming = 0;
        size_t printed_len = 0, safe_len = 0;
        output_tokens = 0;
        while (pos < steps) {
            float* logits;
            if (pos == first_pos) {
                logits = transformer->state.logits;
                if (attempt > 0) memcpy(logits, prompt_logits, logits_size);
            } else {
                logits = forward_ex(transformer, token, pos, 1);
            }
            int next = sample(sampler, logits);
            pos++;

            if (next == 1 || next == 2) { break; }
            // acumula apenas os tokens gerados (nao ecoa o prompt)
            if (first_gen < 0) { first_gen = next; }
            last_gen = next;
            sampler_record(sampler, next);
            output_tokens++;
            char* piece = decode(tokenizer, token, next);
            // modo "sem pergunta": para ANTES de comecar a pergunta de retorno
            if (g_noq_active && ends_sentence(text, text_len) && question_opener(piece)) {
                stopped = 1;
                break;
            }
            append_piece(&text, &text_len, &text_cap, piece, &printed);
            if (prepare_output(&text, &text_len, &text_cap, &safe_len)) {
                stopped = text_len > 0;
                break;
            }
            // aborta cedo assim que um padrao proibido aparece
            if (text_has_forbidden(text) || text_has_leak(text)) { aborted = 1; break; }
            // assinou fim de frase e ja tem texto -> encerra (evita divagar)
            if (g_single_sentence && text_len > 0 && ends_sentence(text, text_len) && text_len >= 20) { break; }
            // comeca a imprimir (animacao) apos um pequeno lookahead limpo
            if (!streaming && safe_len >= 16 && (g_stream || terminal_stream)) {
                streaming = 1;
            }
            if (streaming && safe_len > printed_len) {
                fwrite(text + printed_len, 1, safe_len - printed_len, stdout);
                fflush(stdout);
                printed_len = safe_len;
            }
            token = next;

        }
        restore_word_spaces(&text, &text_len, &text_cap, safe_len, 1);
        last_pos = pos;

        // resposta limpa, nao degenerada e sem padrao proibido? aceita; senao, refaz
        if (!text_has_forbidden(text) && !text_has_leak(text) && !(aborted && !stopped) &&
            (stopped || !text_is_degenerate(text))) {
            if (!streaming) { printf("%s", text ? text : ""); fflush(stdout); streaming = 1; printed_len = text_len; }
            if (printed_len < text_len) { printf("%s", text + printed_len); fflush(stdout); }
            accepted = 1;
            break;
        }

        // tentativa ruim: apaga o que ja saiu e refaz
        if (streaming) {
            if (g_stream) { putchar(0x1e); fflush(stdout); }
            else { erase_output(text, printed_len); }
        }

        // forca a proxima tentativa a comecar diferente: bane os tokens usados
        if (first_gen > 2 && first_gen < sampler->vocab_size) { g_dyn_banned[first_gen] = 1; }
        if (last_gen  > 2 && last_gen  < sampler->vocab_size) { g_dyn_banned[last_gen]  = 1; }
    }

    if (accepted) {
        printf("\n");
    } else if (g_attempt_limit == 1) {
        fprintf(stderr, "A tentativa única terminou sem uma resposta válida.\n");
        exit(EXIT_FAILURE);
    } else {
        printf("%s\n", g_fallback);
    }
    fflush(stdout);

    fprintf(stderr, "output tokens: %d\n", output_tokens);
    long elapsed = time_in_ms() - decode_start;
    if (last_pos > first_pos && output_tokens > 0 && elapsed > 0) {
        fprintf(stderr, "achieved tok/s: %.3f\n", output_tokens * 1000.0 / elapsed);
    }

    free(text);
    free(prompt_logits);
    free(prompt_tokens);
}

