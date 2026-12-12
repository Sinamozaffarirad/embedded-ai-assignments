#ifndef KERNELS_H
#define KERNELS_H
#include <stddef.h>
#include <stdint.h>

typedef struct {
    const void *weight, *bias;
    int bits, in, out, zx, zy, m, shift;
    float sx, sw, sy;
} Layer;

typedef struct {
    int c, h, w, kh, kw, sh, sw, ph, pw, dh, dw, groups;
} Conv;

uint8_t scale_output(int32_t acc, int32_t m, int shift, int zero);
void linear(const Layer *l, const uint8_t *x, uint8_t *y, int rows);
void linear_fp(const Layer *l, const float *x, float *y, int rows);
void conv2d(const Layer *l, const Conv *s, const void *x, void *y, int batch);
void quantize(const float *x, uint8_t *q, size_t n, float scale, int zero);
void dequantize(const uint8_t *q, float *x, size_t n, float scale, int zero);
void relu_pool(const void *src, void *dst, int channels, int h, int w, int pool,
               int bits, int zero, int m, int shift, int next_zero);
#endif
