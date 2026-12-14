#include "model.h"
#include "kernels.h"
#include "model_weights.h"
#include <string.h>
FILE *trace_file;
static uint8_t a[8192];
static uint8_t b[32768];
size_t target_weight_bytes(void) {
    return sizeof(p_conv1_weight) +
        sizeof(p_conv2_weight) +
        sizeof(p_fc1_weight) +
        sizeof(p_fc2_weight);
}
size_t tensor_bytes(void) {
    return sizeof(p_conv1_weight) +
        sizeof(p_conv1_bias) +
        sizeof(p_conv2_weight) +
        sizeof(p_conv2_bias) +
        sizeof(p_fc1_weight) +
        sizeof(p_fc1_bias) +
        sizeof(p_fc2_weight) +
        sizeof(p_fc2_bias);
}
size_t descriptor_bytes(void) {
    return sizeof(p_conv1) +
        sizeof(p_conv1_shape) +
        sizeof(p_conv2) +
        sizeof(p_conv2_shape) +
        sizeof(p_fc1) +
        sizeof(p_fc2);
}
size_t workspace_bytes(void) {
    return sizeof(a) +
        sizeof(b);
}
static int forward_one(const input_t *x, float *y)
{
    quantize(x, a, 3072, p_conv1.sx, p_conv1.zx);
    conv2d(&p_conv1, &p_conv1_shape, a, b, 1);
    if (trace_file && (fwrite(a, 1, 3072, trace_file) != 3072 || fwrite(b, 1, 32768, trace_file) != 32768)) return 2;
    relu_pool(b, a, 32, 32, 32, 2, p_conv1.bits, p_conv1.zy, 1094280346, 29, 0);
    conv2d(&p_conv2, &p_conv2_shape, a, b, 1);
    if (trace_file && (fwrite(a, 1, 8192, trace_file) != 8192 || fwrite(b, 1, 16384, trace_file) != 16384)) return 2;
    relu_pool(b, a, 64, 16, 16, 2, p_conv2.bits, p_conv2.zy, 1785759222, 29, 0);
    linear(&p_fc1, a, b, 1);
    if (trace_file && (fwrite(a, 1, 4096, trace_file) != 4096 || fwrite(b, 1, 128, trace_file) != 128)) return 2;
    relu_pool(b, a, 128, 1, 1, 1, p_fc1.bits, p_fc1.zy, 2048932145, 30, 0);
    linear(&p_fc2, a, b, 1);
    if (trace_file && (fwrite(a, 1, 128, trace_file) != 128 || fwrite(b, 1, 10, trace_file) != 10)) return 2;
    dequantize(b, y, 10, p_fc2.sy, p_fc2.zy);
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
