static int read_stdin(const char* guide, char* buffer, size_t bufsize) {
    // read a line from stdin, up to but not including \n
    printf("%s", guide);
    fflush(stdout);
    if (!fgets(buffer, bufsize, stdin)) return 0;
    size_t len = strlen(buffer);
    if (len && buffer[len - 1] == '\n') buffer[len - 1] = '\0';
    return 1;
}

void chat(Transformer *transformer, Tokenizer *tokenizer, Sampler *sampler,
          char *cli_user_prompt, char *cli_system_prompt, int steps) {

    char system_prompt[512] = {0};
    char user_prompt[512] = {0};
    char rendered_prompt[1152];
    int num_prompt_tokens = 0;
    int* prompt_tokens = (int*)malloc((sizeof(rendered_prompt) + 3) * sizeof(int));
    if (!prompt_tokens) { perror("prompt allocation"); exit(EXIT_FAILURE); }
    int user_idx;
    char *answer = NULL;
    size_t answer_len = 0, answer_cap = 0, sent = 0;
    int printed = 1; // Preserve leading spaces in legacy chat.

    // start the main loop
    int8_t user_turn = 1; // user starts
    int next;        // will store the next token in the sequence
    int token;       // stores the current token to feed into the transformer
    int generated = 0;
    int pos = 0;     // position in the sequence
    while (pos < steps) {

        // when it is the user's turn to contribute tokens to the dialog...
        if (user_turn) {
            // get the (optional) system prompt at position 0
            if (pos == 0) {
                // at position 0, the user can also contribute a system prompt
                if (cli_system_prompt == NULL) {
                    // system prompt was not passed in, attempt to get it from stdin
                    if (!read_stdin("Enter system prompt (optional): ", system_prompt, sizeof(system_prompt))) break;
                } else {
                    // system prompt was passed in, use it
                    if (strlen(cli_system_prompt) >= sizeof(system_prompt)) { fprintf(stderr, "System prompt muito longo\n"); exit(EXIT_FAILURE); }
                    strcpy(system_prompt, cli_system_prompt);
                }
            }
            // get the user prompt
            if (pos == 0 && cli_user_prompt != NULL) {
                // user prompt for position 0 was passed in, use it
                if (strlen(cli_user_prompt) >= sizeof(user_prompt)) { fprintf(stderr, "Prompt de chat muito longo\n"); exit(EXIT_FAILURE); }
                strcpy(user_prompt, cli_user_prompt);
            } else {
                // otherwise get user prompt from stdin
                if (!read_stdin("User: ", user_prompt, sizeof(user_prompt))) break;
            }
            // Match Athena's training turns: BOS once and EOS after each message.
            if (pos == 0 && system_prompt[0]) {
                snprintf(rendered_prompt, sizeof(rendered_prompt), "%s\n%s", system_prompt, user_prompt);
            } else {
                strcpy(rendered_prompt, user_prompt);
            }
            encode(tokenizer, rendered_prompt, pos == 0, 1, prompt_tokens, &num_prompt_tokens);
            if (num_prompt_tokens > steps - pos) {
                fprintf(stderr, "O turno excede a janela restante de %d tokens.\n", steps - pos);
                break;
            }
            sampler->n_recent = sampler->n_hist = 0;
            user_idx = 0; // reset the user index
            user_turn = 0;
            generated = 0;
            printf("Athena: ");
        }

        // determine the token to pass into the transformer next
        if (user_idx < num_prompt_tokens) {
            // if we are still processing the input prompt, force the next prompt token
            token = prompt_tokens[user_idx++];
        } else {
            // otherwise use the next token sampled from previous turn
            token = next;
        }
        if (user_idx < num_prompt_tokens) {
            forward_ex(transformer, token, pos++, 0);
            continue;
        }
        // forward the transformer to get logits for the next token
        float* logits = forward(transformer, token, pos);
        next = sample(sampler, logits);
        pos++;

        if (next != 2 && next != 1) {
            sampler_record(sampler, next);
            // the Assistant is responding, so print its output
            char* piece = decode(tokenizer, token, next);
            append_piece(&answer, &answer_len, &answer_cap, piece, &printed);
            size_t safe = sent;
            if (prepare_output(&answer, &answer_len, &answer_cap, &safe)) {
                next = 2;
                user_turn = 1;
            }
            if (safe > sent) fwrite(answer + sent, 1, safe - sent, stdout);
            sent = safe;
            if (g_max_new_tokens && ++generated >= g_max_new_tokens && next != 2) {
                if (pos < steps) forward_ex(transformer, next, pos++, 0);
                next = 2;
            }
            fflush(stdout);
        }
        if (next == 2 || next == 1) {
            if (pos < steps) forward_ex(transformer, 2, pos++, 0);
            user_turn = 1;
            restore_word_spaces(&answer, &answer_len, &answer_cap, sent, 1);
            if (answer_len > sent) fwrite(answer + sent, 1, answer_len - sent, stdout);
            answer_len = sent = 0;
            printf("\n");
        }
    }
    restore_word_spaces(&answer, &answer_len, &answer_cap, sent, 1);
    if (answer_len > sent) fwrite(answer + sent, 1, answer_len - sent, stdout);
    free(answer);
    printf("\n");
    free(prompt_tokens);
}
