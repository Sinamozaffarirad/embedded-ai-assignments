#include "model.h"
#include "kernels.h"
#include "model_weights.h"
#include <string.h>
FILE *trace_file;
static float a[8192];
static float b[32768];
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
    memcpy(a, x, INPUT_COUNT*sizeof(float));
    conv2d(&p_conv1, &p_conv1_shape, a, b, 1);
    relu_pool(b, a, 32, 32, 32, 2, p_conv1.bits, p_conv1.zy, 0, 0, 0);
    conv2d(&p_conv2, &p_conv2_shape, a, b, 1);
    relu_pool(b, a, 64, 16, 16, 2, p_conv2.bits, p_conv2.zy, 0, 0, 0);
    linear_fp(&p_fc1, a, b, 1);
    relu_pool(b, a, 128, 1, 1, 1, p_fc1.bits, p_fc1.zy, 0, 0, 0);
    linear_fp(&p_fc2, a, b, 1);
    memcpy(y, b, OUTPUT_COUNT*sizeof(float));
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
