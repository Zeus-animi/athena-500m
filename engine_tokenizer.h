#ifndef ATHENA_ENGINE_TOKENIZER_H
#define ATHENA_ENGINE_TOKENIZER_H

// The Byte Pair Encoding (BPE) Tokenizer that translates strings <-> tokens

typedef struct {
    char *str;
    int id;
} TokenIndex;

typedef struct {
    char** vocab;
    float* vocab_scores;
    TokenIndex *sorted_vocab;
    int vocab_size;
    unsigned int max_token_length;
    int byte_ids[256]; // Dedicated <0xXX> tokens, or -1 if absent.
    unsigned char byte_pieces[512]; // stores all single-byte strings
} Tokenizer;

int compare_tokens(const void *a, const void *b) {
    return strcmp(((TokenIndex*)a)->str, ((TokenIndex*)b)->str);
}

// SentencePiece byte pieces have exactly six ASCII characters, e.g. <0x0A>.
static int hex_digit(unsigned char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

static int piece_byte(const char *s) {
    if (s[0] != '<' || s[1] != '0' || s[2] != 'x' ||
        !s[3] || !s[4] || s[5] != '>' || s[6]) return -1;
    int high = hex_digit(s[3]), low = hex_digit(s[4]);
    return high < 0 || low < 0 ? -1 : 16 * high + low;
}

void build_tokenizer(Tokenizer* t, char* tokenizer_path, int vocab_size) {
    // i should have written the vocab_size into the tokenizer file... sigh
    t->vocab_size = vocab_size;
    // malloc space to hold the scores and the strings
    t->vocab = (char**)malloc(vocab_size * sizeof(char*));
    t->vocab_scores = (float*)malloc(vocab_size * sizeof(float));
    t->sorted_vocab = NULL; // initialized lazily
    for (int i = 0; i < 256; i++) {
        t->byte_ids[i] = -1;
        t->byte_pieces[i * 2] = (unsigned char)i;
        t->byte_pieces[i * 2 + 1] = '\0';
    }
    if (!t->vocab || !t->vocab_scores) { fprintf(stderr, "malloc tokenizer failed\n"); exit(EXIT_FAILURE); }
    // read in the file
    FILE *file = fopen(tokenizer_path, "rb");
    if (!file) { fprintf(stderr, "couldn't load %s\n", tokenizer_path); exit(EXIT_FAILURE); }
    if (fread(&t->max_token_length, sizeof(int), 1, file) != 1) { fprintf(stderr, "failed read\n"); exit(EXIT_FAILURE); }
    if (t->max_token_length == 0 || t->max_token_length > 1048576) { fprintf(stderr, "Invalid tokenizer length\n"); exit(EXIT_FAILURE); }
    int len;
    for (int i = 0; i < vocab_size; i++) {
        if (fread(t->vocab_scores + i, sizeof(float), 1, file) != 1) { fprintf(stderr, "failed read\n"); exit(EXIT_FAILURE);}
        if (fread(&len, sizeof(int), 1, file) != 1) { fprintf(stderr, "failed read\n"); exit(EXIT_FAILURE); }
        if (len < 0 || (unsigned)len > t->max_token_length) { fprintf(stderr, "Invalid token length\n"); exit(EXIT_FAILURE); }
        t->vocab[i] = (char *)malloc((size_t)len + 1);
        if (!t->vocab[i]) { perror("malloc"); exit(EXIT_FAILURE); }
        if (fread(t->vocab[i], 1, len, file) != (size_t)len) { fprintf(stderr, "failed read\n"); exit(EXIT_FAILURE); }
        t->vocab[i][len] = '\0';
        int byte = piece_byte(t->vocab[i]);
        if (byte >= 0) t->byte_ids[byte] = i;
    }
    fclose(file);
}

void free_tokenizer(Tokenizer* t) {
    for (int i = 0; i < t->vocab_size; i++) { free(t->vocab[i]); }
    free(t->vocab);
    free(t->vocab_scores);
    free(t->sorted_vocab);
}

char* decode(Tokenizer* t, int prev_token, int token) {
    char *piece = t->vocab[token];
    // following BOS (1) token, sentencepiece decoder strips any leading whitespace (see PR #89)
    if (prev_token == 1 && piece[0] == ' ') { piece++; }
    // careful, some tokens designate raw bytes, and look like e.g. '<0x01>'
    // parse this and convert and return the actual byte
    int byte = piece_byte(piece);
    if (byte >= 0) return (char *)t->byte_pieces + byte * 2;
    return piece;
}

int str_lookup(char *str, TokenIndex *sorted_vocab, int vocab_size) {
    // efficiently find the perfect match for str in vocab, return its index or -1 if not found
    TokenIndex tok = { .str = str }; // acts as the key to search for
    TokenIndex *res = bsearch(&tok, sorted_vocab, vocab_size, sizeof(TokenIndex), compare_tokens);
    return res != NULL ? res->id : -1;
}

// Unicode White_Space plus the four ASCII separators recognized by str.isspace().
static int missing_space(const unsigned char *s, size_t n) {
    if (n == 1) return (s[0] >= 9 && s[0] <= 13) || (s[0] >= 28 && s[0] <= 32);
    if (n == 2) return s[0] == 0xc2 && (s[1] == 0x85 || s[1] == 0xa0);
    if (n != 3) return 0;
    return (s[0] == 0xe1 && s[1] == 0x9a && s[2] == 0x80) ||
           (s[0] == 0xe2 && s[1] == 0x80 && ((s[2] >= 0x80 && s[2] <= 0x8a) ||
            s[2] == 0xa8 || s[2] == 0xa9 || s[2] == 0xaf)) ||
           (s[0] == 0xe2 && s[1] == 0x81 && s[2] == 0x9f) ||
           (s[0] == 0xe3 && s[1] == 0x80 && s[2] == 0x80);
}

// Keep original positions as tie breakers: the former full scan picked the
// leftmost pair at a given score. Only two neighbours can change per merge.
typedef struct {
    int prev, next, revision;
} BpeLink;

typedef struct {
    int left, revision, id;
    float score;
} BpePair;

typedef struct {
    Tokenizer *tok;
    int *tokens;
    char *joined;
    BpeLink *links;
    BpePair *heap;
    size_t size;
} BpeQueue;

static int better_pair(BpePair a, BpePair b) {
    return a.score > b.score || (a.score == b.score && a.left < b.left);
}

static void queue_pair(BpeQueue *q, int left) {
    BpeLink *link = &q->links[left];
    ++link->revision;
    if (link->next < 0) return;
    strcpy(q->joined, q->tok->vocab[q->tokens[left]]);
    strcat(q->joined, q->tok->vocab[q->tokens[link->next]]);
    int id = str_lookup(q->joined, q->tok->sorted_vocab, q->tok->vocab_size);
    if (id < 0 || q->tok->vocab_scores[id] <= -1e10f) return;
    BpePair entry = {left, link->revision, id, q->tok->vocab_scores[id]};
    size_t child = q->size++;
    while (child) {
        size_t parent = (child - 1) / 2;
        if (!better_pair(entry, q->heap[parent])) break;
        q->heap[child] = q->heap[parent];
        child = parent;
    }
    q->heap[child] = entry;
}

static BpePair pop_pair(BpeQueue *q) {
    BpePair first = q->heap[0], last = q->heap[--q->size];
    size_t parent = 0;
    for (size_t child = 1; child < q->size; child = 2 * parent + 1) {
        if (child + 1 < q->size && better_pair(q->heap[child+1], q->heap[child])) ++child;
        if (!better_pair(q->heap[child], last)) break;
        q->heap[parent] = q->heap[child];
        parent = child;
    }
    q->heap[parent] = last;
    return first;
}

static int merge_tokens(Tokenizer *tok, int *tokens, int count, char *scratch) {
    if (count < 2) return count;
    // At most count-1 initial candidates and two inserts per successful merge.
    BpeQueue q = {.tok=tok, .tokens=tokens, .joined=scratch};
    q.links = malloc(checked_mul((size_t)count, sizeof(*q.links)));
    q.heap = malloc(checked_mul((size_t)count, 3 * sizeof(*q.heap)));
    if (!q.links || !q.heap) { perror("BPE queue"); exit(EXIT_FAILURE); }
    for (int i = 0; i < count; ++i) {
        q.links[i] = (BpeLink){i - 1, i + 1 < count ? i + 1 : -1, 0};
        queue_pair(&q, i);
    }
    while (q.size) {
        BpePair pair = pop_pair(&q);
        BpeLink *left = &q.links[pair.left];
        if (left->revision != pair.revision) continue;
        BpeLink *right = &q.links[left->next];
        ++right->revision;  // Pairs starting at the removed node are stale.
        tokens[pair.left] = pair.id;
        left->next = right->next;
        if (left->next >= 0) q.links[left->next].prev = pair.left;
        queue_pair(&q, pair.left);
        if (left->prev >= 0) queue_pair(&q, left->prev);
    }
    int out = 0;
    for (int i = 0; i >= 0; i = q.links[i].next) tokens[out++] = tokens[i];
    free(q.heap);
    free(q.links);
    return out;
}

void encode(Tokenizer* t, char *text, int8_t bos, int8_t eos, int *tokens, int *n_tokens) {
    // encode the string text (input) into an upper-bound preallocated tokens[] array
    // bos != 0 means prepend the BOS token (=1), eos != 0 means append the EOS token (=2)
    if (text == NULL) { fprintf(stderr, "cannot encode NULL text\n"); exit(EXIT_FAILURE); }

    if (t->sorted_vocab == NULL) {
        // lazily malloc and sort the vocabulary
        t->sorted_vocab = malloc(t->vocab_size * sizeof(TokenIndex));
        if (!t->sorted_vocab) { perror("sorted vocab"); exit(EXIT_FAILURE); }
        for (int i = 0; i < t->vocab_size; i++) {
            t->sorted_vocab[i].str = t->vocab[i];
            t->sorted_vocab[i].id = i;
        }
        qsort(t->sorted_vocab, t->vocab_size, sizeof(TokenIndex), compare_tokens);
    }

    // create a temporary buffer that will store merge candidates of always two consecutive tokens
    // *2 for concat, +1 for null terminator +2 for UTF8 (in case max_token_length is 1)
    char* str_buffer = malloc((t->max_token_length*2 +1 +2) * sizeof(char));
    if (!str_buffer) { perror("token buffer"); exit(EXIT_FAILURE); }
    size_t str_len = 0;

    // start at 0 tokens
    *n_tokens = 0;

    // add optional BOS (=1) token, if desired
    if (bos) tokens[(*n_tokens)++] = 1;

    int space = str_lookup(" ", t->sorted_vocab, t->vocab_size);
    int dot = str_lookup(".", t->sorted_vocab, t->vocab_size);
    if (*text) {
        if (space < 0) { fprintf(stderr, "Tokenizer sem prefixo de espaco\n"); exit(EXIT_FAILURE); }
        tokens[(*n_tokens)++] = space;
    }
    int previous_missing_space = 0;
    for (char *c = text; *c != '\0'; c++) {

        // reset buffer if the current byte is ASCII or a leading byte
        // 0xC0 is 11000000, so (*c & 0xC0) keeps the first 2 bits and zeros the rest
        // 0x80 is 10000000
        // in UTF-8, all continuation bytes start with "10" in first two bits
        // so in English this is: "if this byte is not a continuation byte"
        if ((*c & 0xC0) != 0x80) {
            // this byte must be either a leading byte (11...) or an ASCII char (0x...)
            // => reset our location, as we're starting a new UTF-8 codepoint
            str_len = 0;
        }

        // append the current byte to the buffer
        str_buffer[str_len++] = *c; // ++ is post-increment, incremented after this line
        str_buffer[str_len] = '\0';

        // while the next character is a continuation byte, continue appending
        // but if there are too many of them, just stop to avoid overruning str_buffer size.
        if ((*(c+1) & 0xC0) == 0x80 && str_len < 4) {
            continue;
        }

        // ok c+1 is not a continuation byte, so we've read in a full codepoint
        int id = str_lookup(str_buffer, t->sorted_vocab, t->vocab_size);

        int is_missing_space = 0;
        if (id >= 0) {
            tokens[(*n_tokens)++] = id;
        } else {
            const unsigned char *bytes = (const unsigned char *)str_buffer;
            size_t k = 0;
            while (k < str_len && t->byte_ids[bytes[k]] >= 0) ++k;
            if (k == str_len) {
                for (k = 0; k < str_len; ++k) tokens[(*n_tokens)++] = t->byte_ids[bytes[k]];
            } else if (missing_space(bytes, str_len)) {
                if (!previous_missing_space) tokens[(*n_tokens)++] = space;
                is_missing_space = 1;
            } else if (dot >= 0 && strcmp(str_buffer, "…") == 0) {
                for (int dots = 0; dots < 3; ++dots) tokens[(*n_tokens)++] = dot;
            } else {
                tokens[(*n_tokens)++] = 0; // <unk> for this scalar, never unrelated word IDs.
            }
        }
        previous_missing_space = is_missing_space;
        str_len = 0; // protect against a sequence of stray UTF8 continuation bytes
    }

    *n_tokens = merge_tokens(t, tokens, *n_tokens, str_buffer);

    // add optional EOS (=2) token, if desired
    if (eos) tokens[(*n_tokens)++] = 2;

    free(str_buffer);
}

#endif
