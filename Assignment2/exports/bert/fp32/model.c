#include "model.h"
#include "kernels.h"
#include "model_weights.h"
#include <string.h>
#include "transformer.h"
FILE *trace_file;
static float hidden[768];
static float context[768];
static float scores[12];
static float q[768];
static float k[768];
static float v[768];
static float out[768];
static float wide[3072];
static float logits[3072];
size_t target_weight_bytes(void) {
    return sizeof(p_encoder_0_attention_self_query_weight) +
        sizeof(p_encoder_0_attention_self_key_weight) +
        sizeof(p_encoder_0_attention_self_value_weight) +
        sizeof(p_encoder_0_attention_output_dense_weight) +
        sizeof(p_encoder_0_intermediate_dense_weight) +
        sizeof(p_encoder_0_output_dense_weight) +
        sizeof(p_encoder_1_attention_self_query_weight) +
        sizeof(p_encoder_1_attention_self_key_weight) +
        sizeof(p_encoder_1_attention_self_value_weight) +
        sizeof(p_encoder_1_attention_output_dense_weight) +
        sizeof(p_encoder_1_intermediate_dense_weight) +
        sizeof(p_encoder_1_output_dense_weight) +
        sizeof(p_mlm_transform_dense_weight) +
        sizeof(p_embeddings_word_embeddings_weight);
}
size_t tensor_bytes(void) {
    return sizeof(p_embeddings_word_embeddings_weight) +
        sizeof(p_embeddings_position_embeddings_weight) +
        sizeof(p_embeddings_token_type_embeddings_weight) +
        sizeof(p_embeddings_LayerNorm_weight) +
        sizeof(p_embeddings_LayerNorm_bias) +
        sizeof(p_encoder_0_attention_self_query_weight) +
        sizeof(p_encoder_0_attention_self_query_bias) +
        sizeof(p_encoder_0_attention_self_key_weight) +
        sizeof(p_encoder_0_attention_self_key_bias) +
        sizeof(p_encoder_0_attention_self_value_weight) +
        sizeof(p_encoder_0_attention_self_value_bias) +
        sizeof(p_encoder_0_attention_output_dense_weight) +
        sizeof(p_encoder_0_attention_output_dense_bias) +
        sizeof(p_encoder_0_attention_output_LayerNorm_weight) +
        sizeof(p_encoder_0_attention_output_LayerNorm_bias) +
        sizeof(p_encoder_0_intermediate_dense_weight) +
        sizeof(p_encoder_0_intermediate_dense_bias) +
        sizeof(p_encoder_0_output_dense_weight) +
        sizeof(p_encoder_0_output_dense_bias) +
        sizeof(p_encoder_0_output_LayerNorm_weight) +
        sizeof(p_encoder_0_output_LayerNorm_bias) +
        sizeof(p_encoder_1_attention_self_query_weight) +
        sizeof(p_encoder_1_attention_self_query_bias) +
        sizeof(p_encoder_1_attention_self_key_weight) +
        sizeof(p_encoder_1_attention_self_key_bias) +
        sizeof(p_encoder_1_attention_self_value_weight) +
        sizeof(p_encoder_1_attention_self_value_bias) +
        sizeof(p_encoder_1_attention_output_dense_weight) +
        sizeof(p_encoder_1_attention_output_dense_bias) +
        sizeof(p_encoder_1_attention_output_LayerNorm_weight) +
        sizeof(p_encoder_1_attention_output_LayerNorm_bias) +
        sizeof(p_encoder_1_intermediate_dense_weight) +
        sizeof(p_encoder_1_intermediate_dense_bias) +
        sizeof(p_encoder_1_output_dense_weight) +
        sizeof(p_encoder_1_output_dense_bias) +
        sizeof(p_encoder_1_output_LayerNorm_weight) +
        sizeof(p_encoder_1_output_LayerNorm_bias) +
        sizeof(p_mlm_transform_dense_weight) +
        sizeof(p_mlm_transform_dense_bias) +
        sizeof(p_mlm_transform_LayerNorm_weight) +
        sizeof(p_mlm_transform_LayerNorm_bias) +
        sizeof(p_decoder_bias);
}
size_t descriptor_bytes(void) {
    return sizeof(p_encoder_0_attention_self_query) +
        sizeof(p_encoder_0_attention_self_key) +
        sizeof(p_encoder_0_attention_self_value) +
        sizeof(p_encoder_0_attention_output_dense) +
        sizeof(p_encoder_0_intermediate_dense) +
        sizeof(p_encoder_0_output_dense) +
        sizeof(p_encoder_1_attention_self_query) +
        sizeof(p_encoder_1_attention_self_key) +
        sizeof(p_encoder_1_attention_self_value) +
        sizeof(p_encoder_1_attention_output_dense) +
        sizeof(p_encoder_1_intermediate_dense) +
        sizeof(p_encoder_1_output_dense) +
        sizeof(p_mlm_transform_dense) +
        sizeof(p_decoder);
}
size_t workspace_bytes(void) {
    return sizeof(hidden) +
        sizeof(context) +
        sizeof(scores) +
        sizeof(q) +
        sizeof(k) +
        sizeof(v) +
        sizeof(out) +
        sizeof(wide) +
        sizeof(logits);
}
static int forward_one(const input_t *x, float *y)
{
    for (int i = 0; i < STEPS; ++i) {
        if (x[i] < 0 || x[i] >= VOCAB) return 1;
        for (int j = 0; j < DIM; ++j) hidden[i*DIM+j] = p_embeddings_word_embeddings_weight[x[i]*DIM+j] + p_embeddings_position_embeddings_weight[i*DIM+j] + p_embeddings_token_type_embeddings_weight[j];
    }
    norm(hidden, hidden, p_embeddings_LayerNorm_weight, p_embeddings_LayerNorm_bias, 0x1.19799812dea11p-40f);
    linear_fp(&p_encoder_0_attention_self_query, hidden, q, STEPS);
    linear_fp(&p_encoder_0_attention_self_key, hidden, k, STEPS);
    linear_fp(&p_encoder_0_attention_self_value, hidden, v, STEPS);
    attention(q, k, v, context, 8, 8, 0, scores);
    linear_fp(&p_encoder_0_attention_output_dense, context, out, STEPS);
    residual(hidden, out);
    norm(hidden, hidden, p_encoder_0_attention_output_LayerNorm_weight, p_encoder_0_attention_output_LayerNorm_bias, 0x1.19799812dea11p-40f);
    linear_fp(&p_encoder_0_intermediate_dense, hidden, wide, STEPS);
    gelu(wide, 3072);
    linear_fp(&p_encoder_0_output_dense, wide, out, STEPS);
    residual(hidden, out);
    norm(hidden, hidden, p_encoder_0_output_LayerNorm_weight, p_encoder_0_output_LayerNorm_bias, 0x1.19799812dea11p-40f);
    linear_fp(&p_encoder_1_attention_self_query, hidden, q, STEPS);
    linear_fp(&p_encoder_1_attention_self_key, hidden, k, STEPS);
    linear_fp(&p_encoder_1_attention_self_value, hidden, v, STEPS);
    attention(q, k, v, context, 8, 8, 0, scores);
    linear_fp(&p_encoder_1_attention_output_dense, context, out, STEPS);
    residual(hidden, out);
    norm(hidden, hidden, p_encoder_1_attention_output_LayerNorm_weight, p_encoder_1_attention_output_LayerNorm_bias, 0x1.19799812dea11p-40f);
    linear_fp(&p_encoder_1_intermediate_dense, hidden, wide, STEPS);
    gelu(wide, 3072);
    linear_fp(&p_encoder_1_output_dense, wide, out, STEPS);
    residual(hidden, out);
    norm(hidden, hidden, p_encoder_1_output_LayerNorm_weight, p_encoder_1_output_LayerNorm_bias, 0x1.19799812dea11p-40f);
    linear_fp(&p_mlm_transform_dense, hidden, out, STEPS);
    gelu(out, STEPS*DIM);
    norm(out, hidden, p_mlm_transform_LayerNorm_weight, p_mlm_transform_LayerNorm_bias, 0x1.19799812dea11p-40f);
    linear_fp(&p_decoder, hidden, logits, STEPS);
    for (int i = 0; i < STEPS; ++i)
        for (int j = 0; j < VOCAB; ++j) y[j*STEPS+i] = logits[i*VOCAB+j];
    return 0;
}

int model_forward(const input_t *x, float *y, size_t batch)
{
    for (size_t i = 0; i < batch; ++i) {
        int status = forward_one(x + i*INPUT_COUNT, y + i*OUTPUT_COUNT);
        if (status) return status;
    }
    return 0;
}
