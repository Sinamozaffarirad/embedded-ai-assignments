#include "kernels.h"
#include <math.h>

static inline int weight_at(const Layer *l, size_t i)
{
    if (l->bits == 8)
        return ((const int8_t *)l->weight)[i];
    int pair = ((const uint8_t *)l->weight)[i >> 1];
    int nibble = (pair >> (4 * (i & 1))) & 15;
    return (nibble ^ 8) - 8;
}

uint8_t scale_output(int32_t acc, int32_t m, int shift, int zero)
{
    int64_t p = (int64_t)acc * m;
    int64_t d = INT64_C(1) << shift;
    int64_t q = p / d;
    int64_t r = p % d;
    if (r < 0)
        r = -r;
    if (2 * r > d || (2 * r == d && q % 2 != 0))
        q += p < 0 ? -1 : 1;
    q += zero;
    return q < 0 ? 0 : q > 255 ? 255 : (uint8_t)q;
}

void quantize(const float *x, uint8_t *q, size_t n, float scale, int zero)
{
    for (size_t i = 0; i < n; ++i) {
        float a = nearbyintf(x[i] / scale) + zero;
        q[i] = a < 0 ? 0 : a > 255 ? 255 : (uint8_t)a;
    }
}

void dequantize(const uint8_t *q, float *x, size_t n, float scale, int zero)
{
    for (size_t i = 0; i < n; ++i)
        x[i] = (q[i] - zero) * scale;
}

void linear(const Layer *l, const uint8_t *x, uint8_t *y, int rows)
{
    const int32_t *bias = l->bias;
    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < l->out; ++j) {
            int32_t acc = bias ? bias[j] : 0;
            size_t base = (size_t)j * l->in;
            for (int k = 0; k < l->in; ++k)
                acc += (x[k] - l->zx) * weight_at(l, base + k);
            *y++ = scale_output(acc, l->m, l->shift, l->zy);
        }
        x += l->in;
    }
}

void linear_fp(const Layer *l, const float *x, float *y, int rows)
{
    const float *bias = l->bias, *w = l->weight;
    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < l->out; ++j) {
            float acc = bias ? bias[j] : 0;
            for (int k = 0; k < l->in; ++k)
                acc += x[k] * w[(size_t)j * l->in + k];
            *y++ = acc;
        }
        x += l->in;
    }
}

void conv2d(const Layer *l, const Conv *s, const void *x, void *y, int batch)
{
    int oh = (s->h + 2*s->ph - s->dh*(s->kh-1) - 1)/s->sh + 1;
    int ow = (s->w + 2*s->pw - s->dw*(s->kw-1) - 1)/s->sw + 1;
    int channels = s->c / s->groups;
    const int32_t *bias = l->bits == 32 ? NULL : l->bias;
    const float *fb = l->bits == 32 ? l->bias : NULL;
    const float *fw = l->bits == 32 ? l->weight : NULL;
    size_t dst = 0;
    for (int b = 0; b < batch; ++b)
    for (int j = 0; j < l->out; ++j) {
        int start = j / (l->out / s->groups) * channels;
        for (int r = 0; r < oh; ++r)
        for (int t = 0; t < ow; ++t) {
            int32_t acc = bias ? bias[j] : 0;
            float f = fb ? fb[j] : 0;
            for (int c = 0; c < channels; ++c)
            for (int u = 0; u < s->kh; ++u) {
                int yy = r*s->sh + u*s->dh - s->ph;
                if (yy < 0 || yy >= s->h)
                    continue;
                size_t src = (((size_t)b*s->c + start + c)*s->h + yy)*s->w;
                size_t base = (((size_t)j*channels + c)*s->kh + u)*s->kw;
                for (int v = 0; v < s->kw; ++v) {
                    int xx = t*s->sw + v*s->dw - s->pw;
                    if (xx < 0 || xx >= s->w)
                        continue;
                    if (l->bits == 32)
                        f += ((const float *)x)[src+xx] * fw[base+v];
                    else
                        acc += (((const uint8_t *)x)[src+xx] - l->zx) * weight_at(l, base+v);
                }
            }
            if (l->bits == 32)
                ((float *)y)[dst++] = f;
            else
                ((uint8_t *)y)[dst++] = scale_output(acc, l->m, l->shift, l->zy);
        }
    }
}

void relu_pool(const void *src, void *dst, int channels, int h, int w, int pool,
               int bits, int zero, int m, int shift, int next_zero)
{
    size_t k = 0;
    for (int c = 0; c < channels; ++c)
    for (int i = 0; i + pool <= h; i += pool)
    for (int j = 0; j + pool <= w; j += pool) {
        float f = 0;
        int q = zero;
        for (int u = 0; u < pool; ++u)
        for (int v = 0; v < pool; ++v) {
            size_t index = ((size_t)c*h+i+u)*w+j+v;
            if (bits == 32) {
                float a = ((const float *)src)[index];
                if (a > f) f = a;
            } else {
                int a = ((const uint8_t *)src)[index];
                if (a > q) q = a;
            }
        }
        if (bits == 32)
            ((float *)dst)[k++] = f;
        else
            ((uint8_t *)dst)[k++] = scale_output(q-zero, m, shift, next_zero);
    }
}
