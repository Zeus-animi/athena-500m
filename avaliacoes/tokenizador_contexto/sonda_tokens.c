/* Acesso ao tokenizador real. Não inicializa o Transformer. */
#define TESTING
#include ENGINE_SOURCE

static Tokenizer tok;

void open_vocab(char *path, int size) { build_tokenizer(&tok, path, size); }
void close_vocab(void) { free_tokenizer(&tok); }
int encode_line(char *text, int bos, int eos, int *out) {
    int count = 0;
    encode(&tok, text, bos, eos, out, &count);
    return count;
}
