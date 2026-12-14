#include "model.h"
#include "kernels.h"
#include "model_weights.h"
#include <string.h>
#include "transformer.h"
FILE *trace_file;
static float hidden[768];
static float context[768];
static float scores[12];
static float normalized[768];
static float q[768];
static uint8_t qx[2040];
static uint8_t qy[3072];
static float k[192];
static float v[192];
static float out[768];
static float wide[2040];
static float up[2040];
static float logits[3072];
size_t target_weight_bytes(void) {
    return sizeof(p_blocks_0_attn_q_proj_weight) +
        sizeof(p_blocks_0_attn_k_proj_weight) +
        sizeof(p_blocks_0_attn_v_proj_weight) +
        sizeof(p_blocks_0_attn_out_proj_weight) +
        sizeof(p_blocks_0_ffn_gate_proj_weight) +
        sizeof(p_blocks_0_ffn_up_proj_weight) +
        sizeof(p_blocks_0_ffn_down_proj_weight) +
        sizeof(p_blocks_1_attn_q_proj_weight) +
        sizeof(p_blocks_1_attn_k_proj_weight) +
        sizeof(p_blocks_1_attn_v_proj_weight) +
        sizeof(p_blocks_1_attn_out_proj_weight) +
        sizeof(p_blocks_1_ffn_gate_proj_weight) +
        sizeof(p_blocks_1_ffn_up_proj_weight) +
        sizeof(p_blocks_1_ffn_down_proj_weight) +
        sizeof(p_lm_head_weight);
}
size_t tensor_bytes(void) {
    return sizeof(p_tok_embed_weight) +
        sizeof(p_blocks_0_attn_norm_weight) +
        sizeof(p_blocks_0_attn_q_proj_weight) +
        sizeof(p_blocks_0_attn_k_proj_weight) +
        sizeof(p_blocks_0_attn_v_proj_weight) +
        sizeof(p_blocks_0_attn_rope_cos) +
        sizeof(p_blocks_0_attn_rope_sin) +
        sizeof(p_blocks_0_attn_out_proj_weight) +
        sizeof(p_blocks_0_ffn_norm_weight) +
        sizeof(p_blocks_0_ffn_gate_proj_weight) +
        sizeof(p_blocks_0_ffn_up_proj_weight) +
        sizeof(p_blocks_0_ffn_down_proj_weight) +
        sizeof(p_blocks_1_attn_norm_weight) +
        sizeof(p_blocks_1_attn_q_proj_weight) +
        sizeof(p_blocks_1_attn_k_proj_weight) +
        sizeof(p_blocks_1_attn_v_proj_weight) +
        sizeof(p_blocks_1_attn_rope_cos) +
        sizeof(p_blocks_1_attn_rope_sin) +
        sizeof(p_blocks_1_attn_out_proj_weight) +
        sizeof(p_blocks_1_ffn_norm_weight) +
        sizeof(p_blocks_1_ffn_gate_proj_weight) +
        sizeof(p_blocks_1_ffn_up_proj_weight) +
        sizeof(p_blocks_1_ffn_down_proj_weight) +
        sizeof(p_final_norm_weight) +
        sizeof(p_lm_head_weight);
}
size_t descriptor_bytes(void) {
    return sizeof(p_blocks_0_attn_q_proj) +
        sizeof(p_blocks_0_attn_k_proj) +
        sizeof(p_blocks_0_attn_v_proj) +
        sizeof(p_blocks_0_attn_out_proj) +
        sizeof(p_blocks_0_ffn_gate_proj) +
        sizeof(p_blocks_0_ffn_up_proj) +
        sizeof(p_blocks_0_ffn_down_proj) +
        sizeof(p_blocks_1_attn_q_proj) +
        sizeof(p_blocks_1_attn_k_proj) +
        sizeof(p_blocks_1_attn_v_proj) +
        sizeof(p_blocks_1_attn_out_proj) +
        sizeof(p_blocks_1_ffn_gate_proj) +
        sizeof(p_blocks_1_ffn_up_proj) +
        sizeof(p_blocks_1_ffn_down_proj) +
        sizeof(p_lm_head);
}
size_t workspace_bytes(void) {
    return sizeof(hidden) +
        sizeof(context) +
        sizeof(scores) +
        sizeof(normalized) +
        sizeof(q) +
        sizeof(qx) +
        sizeof(qy) +
        sizeof(k) +
        sizeof(v) +
        sizeof(out) +
        sizeof(wide) +
        sizeof(up) +
        sizeof(logits);
}
static int forward_one(const input_t *x, float *y)
{
    for (int i = 0; i < STEPS; ++i) {
        if (x[i] < 0 || x[i] >= VOCAB) return 1;
        for (int j = 0; j < DIM; ++j) hidden[i*DIM+j] = p_tok_embed_weight[x[i]*DIM+j];
    }
    norm(hidden, normalized, p_blocks_0_attn_norm_weight, NULL, 0x1.0c6f7a0b5ed8dp-20f);
    if (trace_file && fwrite(normalized, sizeof(float), 768, trace_file) != 768) return 2;
    quantize(normalized, qx, 768, p_blocks_0_attn_q_proj.sx, p_blocks_0_attn_q_proj.zx);
    linear(&p_blocks_0_attn_q_proj, qx, qy, STEPS);
    if (trace_file && (fwrite(qx, 1, 768, trace_file) != 768 || fwrite(qy, 1, 768, trace_file) != 768)) return 2;
    dequantize(qy, q, 768, p_blocks_0_attn_q_proj.sy, p_blocks_0_attn_q_proj.zy);
    if (trace_file && fwrite(normalized, sizeof(float), 768, trace_file) != 768) return 2;
    quantize(normalized, qx, 768, p_blocks_0_attn_k_proj.sx, p_blocks_0_attn_k_proj.zx);
    linear(&p_blocks_0_attn_k_proj, qx, qy, STEPS);
    if (trace_file && (fwrite(qx, 1, 768, trace_file) != 768 || fwrite(qy, 1, 192, trace_file) != 192)) return 2;
    dequantize(qy, k, 192, p_blocks_0_attn_k_proj.sy, p_blocks_0_attn_k_proj.zy);
    if (trace_file && fwrite(normalized, sizeof(float), 768, trace_file) != 768) return 2;
    quantize(normalized, qx, 768, p_blocks_0_attn_v_proj.sx, p_blocks_0_attn_v_proj.zx);
    linear(&p_blocks_0_attn_v_proj, qx, qy, STEPS);
    if (trace_file && (fwrite(qx, 1, 768, trace_file) != 768 || fwrite(qy, 1, 192, trace_file) != 192)) return 2;
    dequantize(qy, v, 192, p_blocks_0_attn_v_proj.sy, p_blocks_0_attn_v_proj.zy);
    rope(q, 8, 8, p_blocks_0_attn_rope_cos, p_blocks_0_attn_rope_sin);
    rope(k, 2, 8, p_blocks_0_attn_rope_cos, p_blocks_0_attn_rope_sin);
    attention(q, k, v, context, 8, 2, 1, scores);
    if (trace_file && fwrite(context, sizeof(float), 768, trace_file) != 768) return 2;
    quantize(context, qx, 768, p_blocks_0_attn_out_proj.sx, p_blocks_0_attn_out_proj.zx);
    linear(&p_blocks_0_attn_out_proj, qx, qy, STEPS);
    if (trace_file && (fwrite(qx, 1, 768, trace_file) != 768 || fwrite(qy, 1, 768, trace_file) != 768)) return 2;
    dequantize(qy, out, 768, p_blocks_0_attn_out_proj.sy, p_blocks_0_attn_out_proj.zy);
    residual(hidden, out);
    norm(hidden, normalized, p_blocks_0_ffn_norm_weight, NULL, 0x1.0c6f7a0b5ed8dp-20f);
    if (trace_file && fwrite(normalized, sizeof(float), 768, trace_file) != 768) return 2;
    quantize(normalized, qx, 768, p_blocks_0_ffn_gate_proj.sx, p_blocks_0_ffn_gate_proj.zx);
    linear(&p_blocks_0_ffn_gate_proj, qx, qy, STEPS);
    if (trace_file && (fwrite(qx, 1, 768, trace_file) != 768 || fwrite(qy, 1, 2040, trace_file) != 2040)) return 2;
    dequantize(qy, wide, 2040, p_blocks_0_ffn_gate_proj.sy, p_blocks_0_ffn_gate_proj.zy);
    if (trace_file && fwrite(normalized, sizeof(float), 768, trace_file) != 768) return 2;
    quantize(normalized, qx, 768, p_blocks_0_ffn_up_proj.sx, p_blocks_0_ffn_up_proj.zx);
    linear(&p_blocks_0_ffn_up_proj, qx, qy, STEPS);
    if (trace_file && (fwrite(qx, 1, 768, trace_file) != 768 || fwrite(qy, 1, 2040, trace_file) != 2040)) return 2;
    dequantize(qy, up, 2040, p_blocks_0_ffn_up_proj.sy, p_blocks_0_ffn_up_proj.zy);
    for (int j = 0; j < 2040; ++j)
        wide[j] = wide[j] / (1.0f + expf(-wide[j])) * up[j];
    if (trace_file && fwrite(wide, sizeof(float), 2040, trace_file) != 2040) return 2;
    quantize(wide, qx, 2040, p_blocks_0_ffn_down_proj.sx, p_blocks_0_ffn_down_proj.zx);
    linear(&p_blocks_0_ffn_down_proj, qx, qy, STEPS);
    if (trace_file && (fwrite(qx, 1, 2040, trace_file) != 2040 || fwrite(qy, 1, 768, trace_file) != 768)) return 2;
    dequantize(qy, out, 768, p_blocks_0_ffn_down_proj.sy, p_blocks_0_ffn_down_proj.zy);
    residual(hidden, out);
    norm(hidden, normalized, p_blocks_1_attn_norm_weight, NULL, 0x1.0c6f7a0b5ed8dp-20f);
    if (trace_file && fwrite(normalized, sizeof(float), 768, trace_file) != 768) return 2;
    quantize(normalized, qx, 768, p_blocks_1_attn_q_proj.sx, p_blocks_1_attn_q_proj.zx);
    linear(&p_blocks_1_attn_q_proj, qx, qy, STEPS);
    if (trace_file && (fwrite(qx, 1, 768, trace_file) != 768 || fwrite(qy, 1, 768, trace_file) != 768)) return 2;
    dequantize(qy, q, 768, p_blocks_1_attn_q_proj.sy, p_blocks_1_attn_q_proj.zy);
    if (trace_file && fwrite(normalized, sizeof(float), 768, trace_file) != 768) return 2;
    quantize(normalized, qx, 768, p_blocks_1_attn_k_proj.sx, p_blocks_1_attn_k_proj.zx);
    linear(&p_blocks_1_attn_k_proj, qx, qy, STEPS);
    if (trace_file && (fwrite(qx, 1, 768, trace_file) != 768 || fwrite(qy, 1, 192, trace_file) != 192)) return 2;
    dequantize(qy, k, 192, p_blocks_1_attn_k_proj.sy, p_blocks_1_attn_k_proj.zy);
    if (trace_file && fwrite(normalized, sizeof(float), 768, trace_file) != 768) return 2;
    quantize(normalized, qx, 768, p_blocks_1_attn_v_proj.sx, p_blocks_1_attn_v_proj.zx);
    linear(&p_blocks_1_attn_v_proj, qx, qy, STEPS);
    if (trace_file && (fwrite(qx, 1, 768, trace_file) != 768 || fwrite(qy, 1, 192, trace_file) != 192)) return 2;
    dequantize(qy, v, 192, p_blocks_1_attn_v_proj.sy, p_blocks_1_attn_v_proj.zy);
    rope(q, 8, 8, p_blocks_1_attn_rope_cos, p_blocks_1_attn_rope_sin);
    rope(k, 2, 8, p_blocks_1_attn_rope_cos, p_blocks_1_attn_rope_sin);
    attention(q, k, v, context, 8, 2, 1, scores);
    if (trace_file && fwrite(context, sizeof(float), 768, trace_file) != 768) return 2;
    quantize(context, qx, 768, p_blocks_1_attn_out_proj.sx, p_blocks_1_attn_out_proj.zx);
    linear(&p_blocks_1_attn_out_proj, qx, qy, STEPS);
    if (trace_file && (fwrite(qx, 1, 768, trace_file) != 768 || fwrite(qy, 1, 768, trace_file) != 768)) return 2;
    dequantize(qy, out, 768, p_blocks_1_attn_out_proj.sy, p_blocks_1_attn_out_proj.zy);
    residual(hidden, out);
    norm(hidden, normalized, p_blocks_1_ffn_norm_weight, NULL, 0x1.0c6f7a0b5ed8dp-20f);
    if (trace_file && fwrite(normalized, sizeof(float), 768, trace_file) != 768) return 2;
    quantize(normalized, qx, 768, p_blocks_1_ffn_gate_proj.sx, p_blocks_1_ffn_gate_proj.zx);
    linear(&p_blocks_1_ffn_gate_proj, qx, qy, STEPS);
    if (trace_file && (fwrite(qx, 1, 768, trace_file) != 768 || fwrite(qy, 1, 2040, trace_file) != 2040)) return 2;
    dequantize(qy, wide, 2040, p_blocks_1_ffn_gate_proj.sy, p_blocks_1_ffn_gate_proj.zy);
    if (trace_file && fwrite(normalized, sizeof(float), 768, trace_file) != 768) return 2;
    quantize(normalized, qx, 768, p_blocks_1_ffn_up_proj.sx, p_blocks_1_ffn_up_proj.zx);
    linear(&p_blocks_1_ffn_up_proj, qx, qy, STEPS);
    if (trace_file && (fwrite(qx, 1, 768, trace_file) != 768 || fwrite(qy, 1, 2040, trace_file) != 2040)) return 2;
    dequantize(qy, up, 2040, p_blocks_1_ffn_up_proj.sy, p_blocks_1_ffn_up_proj.zy);
    for (int j = 0; j < 2040; ++j)
        wide[j] = wide[j] / (1.0f + expf(-wide[j])) * up[j];
    if (trace_file && fwrite(wide, sizeof(float), 2040, trace_file) != 2040) return 2;
    quantize(wide, qx, 2040, p_blocks_1_ffn_down_proj.sx, p_blocks_1_ffn_down_proj.zx);
    linear(&p_blocks_1_ffn_down_proj, qx, qy, STEPS);
    if (trace_file && (fwrite(qx, 1, 2040, trace_file) != 2040 || fwrite(qy, 1, 768, trace_file) != 768)) return 2;
    dequantize(qy, out, 768, p_blocks_1_ffn_down_proj.sy, p_blocks_1_ffn_down_proj.zy);
    residual(hidden, out);
    norm(hidden, hidden, p_final_norm_weight, NULL, 0x1.0c6f7a0b5ed8dp-20f);
    if (trace_file && fwrite(hidden, sizeof(float), 768, trace_file) != 768) return 2;
    quantize(hidden, qx, 768, p_lm_head.sx, p_lm_head.zx);
    linear(&p_lm_head, qx, qy, STEPS);
    if (trace_file && (fwrite(qx, 1, 768, trace_file) != 768 || fwrite(qy, 1, 3072, trace_file) != 3072)) return 2;
    dequantize(qy, logits, 3072, p_lm_head.sy, p_lm_head.zy);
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
