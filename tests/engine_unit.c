#define TESTING
#include ENGINE_SOURCE
#include <assert.h>

static void check_spacing(const char *input, const char *expected) {
    for (size_t chunk = 1; chunk <= strlen(input); ++chunk) {
        char *buf = NULL;
        size_t len = 0, cap = 0, safe = 0;
        for (size_t pos = 0; input[pos]; ) {
            size_t count = strlen(input + pos);
            if (count > chunk) count = chunk;
            if (len + count + 1 > cap) {
                cap = len + count + 1;
                buf = realloc(buf, cap);
                assert(buf);
            }
            memcpy(buf + len, input + pos, count);
            len += count;
            buf[len] = 0;
            size_t previous = safe;
            assert(!prepare_output(&buf, &len, &cap, &safe));
            assert(safe >= previous && safe <= strlen(expected));
            assert(memcmp(buf, expected, safe) == 0);
            pos += count;
        }
        restore_word_spaces(&buf, &len, &cap, safe, 1);
        assert(strcmp(buf, expected) == 0 && len == strlen(expected));
        free(buf);
    }
}

int main(void) {
    float scores[103]; ProbIndex heap[103], reference[103];
    for (int trial=0; trial<20; trial++) {
        for (int i=0; i<103; i++) scores[i] = ((i * 37 + trial * 19) % 31) - 15;
        for (int k=1; k<=103; k++) {
            for (int i=0;i<103;i++) reference[i] = (ProbIndex){scores[i],i};
            qsort(reference,103,sizeof(ProbIndex),compare);
            assert(topk_threshold(scores,103,heap,k) == reference[k-1].prob);
        }
    }
#ifdef QUANTIZED
    GS=64;
    float zeros[64]={0}, scales[1]; int8_t bytes[64];
    memset(bytes,42,sizeof(bytes));
    QuantizedTensor q={bytes,scales}; quantize(&q,zeros,64);
    assert(scales[0] == 0.0f);
    for (int i=0;i<64;i++) assert(bytes[i] == 0);
    int8_t wq[64*3]; float ws[3]={0.125f,0.25f,0.5f};
    for (int i=0;i<64;i++) bytes[i]=(i*17%255)-127;
    for (int i=0;i<192;i++) wq[i]=(i*31%255)-127;
    scales[0]=0.25f; QuantizedTensor weights={wq,ws};float output[3];
    matmul(output,&q,&weights,64,3);
    for (int i=0;i<3;i++) {
        int32_t dot=0;for(int j=0;j<64;j++)dot+=(int32_t)bytes[j]*wq[i*64+j];
        assert(output[i] == dot * ws[i] * scales[0]);
    }
    // Multiple quantization groups, vector tails and an odd number of rows.
    const int groups[] = {4, 36, 64, 96, 128};
    int8_t input_bytes[384], matrix_bytes[1920];
    float input_scales[3], matrix_scales[15], actual[5];
    for (int test=0; test<5; test++) {
        GS=groups[test]; int n=3*GS;
        for (int j=0;j<n;j++) input_bytes[j]=(j*43%256)-128;
        for (int j=0;j<5*n;j++) matrix_bytes[j]=(j*17%256)-128;
        for (int j=0;j<3;j++) input_scales[j]=(j+1)*0.125f;
        for (int j=0;j<15;j++) matrix_scales[j]=(j+1)*0.0625f;
        QuantizedTensor input={input_bytes,input_scales}, matrix={matrix_bytes,matrix_scales};
        matmul(actual,&input,&matrix,n,5);
        for (int row=0;row<5;row++) {
            float expected=0;
            for (int group=0;group<3;group++) {
                int32_t dot=0;
                for(int k=0;k<GS;k++) dot+=(int32_t)input_bytes[group*GS+k]*matrix_bytes[row*n+group*GS+k];
                expected+=((float)dot)*matrix_scales[row*3+group]*input_scales[group];
            }
            assert(actual[row]==expected);
        }
    }
    // Fast path: normalized inputs and the full signed range of weights.
    for (int test=0; test<5; test++) {
        GS=groups[test]; int n=3*GS;
        for (int j=0;j<n;j++) input_bytes[j]=(j*43%255)-127;
        for (int j=0;j<5*n;j++) matrix_bytes[j]=(j*17%256)-128;
        for (int j=0;j<3;j++) input_scales[j]=(j+1)*0.125f;
        for (int j=0;j<15;j++) matrix_scales[j]=(j+1)*0.0625f;
        QuantizedTensor input={input_bytes,input_scales}, matrix={matrix_bytes,matrix_scales};
        matmul(actual,&input,&matrix,n,5);
        for (int row=0;row<5;row++) {
            float expected=0;
            for (int group=0;group<3;group++) {
                int32_t dot=0;
                for(int k=0;k<GS;k++) dot+=(int32_t)input_bytes[group*GS+k]*matrix_bytes[row*n+group*GS+k];
                expected+=((float)dot)*matrix_scales[row*3+group]*input_scales[group];
            }
            assert(actual[row]==expected);
        }
        // Batched four-token kernel must match four independent matmul calls.
        int8_t in_b[4][384]; float in_s[4][3];
        for (int b=0;b<4;b++) {
            for (int j=0;j<n;j++) in_b[b][j]=(j*29+b*53)%255-127;
            for (int g=0;g<3;g++) in_s[b][g]=(b+1)*(g+1)*0.03125f;
        }
        QuantizedTensor qb[4];
        for (int b=0;b<4;b++) { qb[b].q=in_b[b]; qb[b].s=in_s[b]; }
        float batched[4][5], single[5];
        matmul_batch4(batched[0],batched[1],batched[2],batched[3],
                      &qb[0],&qb[1],&qb[2],&qb[3],&matrix,n,5);
        for (int b=0;b<4;b++) {
            matmul(single,&qb[b],&matrix,n,5);
            for (int row=0;row<5;row++) assert(batched[b][row]==single[row]);
        }
    }
#endif
    assert(!text_is_degenerate("7") && !text_is_degenerate("A") && !text_is_degenerate("É"));
    assert(text_is_degenerate("") && text_is_degenerate("...") && text_is_degenerate("×"));
    check_spacing("Hojefoi um dia chato. Tudobem?", "Hoje foi um dia chato. Tudo bem?");
    check_spacing("minhamãe disse comcerteza", "minha mãe disse com certeza");
    check_spacing("TUDOBEM. nãoquiser! boanoite", "TUDO BEM. não quiser! boa noite");
    check_spacing("felicidade girassol agente porque demais", "felicidade girassol agente porque demais");
    check_spacing("tudobemestar tudobem.org @tudobem meu_nome", "tudobemestar tudobem.org @tudobem meu_nome");
    check_spacing("hoje foi tudo bem", "hoje foi tudo bem");
    // A byte-at-a-time stream exercises every UTF-8 and token boundary.
    const char clean[] = "Você falou de idade, ação e energia?";
    char response[160];
    size_t len_out = 0, safe = 0;
    const char *input = "Você falou de idade, ação e energia? ezidadeação G";
    int blocked = 0;
    for (const char *c = input; *c; ++c) {
        response[len_out++] = *c;
        response[len_out] = 0;
        blocked = stop_at_output_artifact(response, &len_out, &safe);
        assert(safe <= strlen(clean));
        if (blocked) break;
    }
    assert(blocked && strcmp(response, clean) == 0 && safe == strlen(clean));
    strcpy(response, "teste ezidade diferente");
    len_out = strlen(response);
    safe = 0;
    assert(!stop_at_output_artifact(response, &len_out, &safe));
    assert(safe == len_out - 1); // The final e is released at normal end-of-stream.
    char original[]="teste ~ texto";
    safe_printf(original);
    assert(strcmp(original,"teste ~ texto")==0);
    char *buf=NULL;size_t len=0,cap=0;int printed=0;
    char utf8_first[]={ (char)0xc3,0 }, utf8_second[]={ (char)0xa9,0 };
    append_piece(&buf,&len,&cap,utf8_first,&printed);
    append_piece(&buf,&len,&cap,utf8_second,&printed);
    assert(len==2 && memcmp(buf,"é",2)==0);free(buf);
    puts("\nengine unit tests passed");
    return 0;
}
