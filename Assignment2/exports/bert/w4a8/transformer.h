#ifndef TRANSFORMER_H
#define TRANSFORMER_H
#include <math.h>

static inline void norm(const float *x, float *y, const float *weight, const float *bias, float eps)
{
    for (int t = 0; t < STEPS; ++t) {
        float mean = 0, var = 0;
        if (bias) {
            for (int j = 0; j < DIM; ++j) mean += x[j];
            mean /= DIM;
        }
        for (int j = 0; j < DIM; ++j) {
            float v = x[j] - mean;
            var += v * v;
        }
        float inv = 1.0f / sqrtf(var / DIM + eps);
        for (int j = 0; j < DIM; ++j)
            y[j] = (x[j] - mean) * inv * weight[j] + (bias ? bias[j] : 0);
        x += DIM;
        y += DIM;
    }
}

static inline void rope(float *x, int heads, int d, const float *cosine, const float *sine)
{
    for (int t = 0; t < STEPS; ++t)
    for (int h = 0; h < heads; ++h) {
        for (int j = 0; j < d/2; ++j) {
            int pos = t*(d/2) + j;
            float a = x[j], b = x[j+d/2];
            x[j] = a*cosine[pos] - b*sine[pos];
            x[j+d/2] = b*cosine[pos] + a*sine[pos];
        }
        x += d;
    }
}

static inline void attention(const float *q, const float *k, const float *v, float *y,
                             int heads, int kv, int causal, float *scores)
{
    int d = DIM / heads;
    for (int t = 0; t < STEPS; ++t)
    for (int h = 0; h < heads; ++h) {
        int g = h / (heads / kv);
        int n = causal ? t+1 : STEPS;
        int base = (t*heads+h)*d;
        float largest = -INFINITY, sum = 0;
        for (int s = 0; s < n; ++s) {
            float a = 0;
            for (int i = 0; i < d; ++i)
                a += q[base+i] * k[(s*kv+g)*d+i];
            scores[s] = a / sqrtf((float)d);
            if (scores[s] > largest) largest = scores[s];
        }
        for (int s = 0; s < n; ++s) {
            scores[s] = expf(scores[s] - largest);
            sum += scores[s];
        }
        for (int s = 0; s < n; ++s)
            scores[s] /= sum;
        for (int i = 0; i < d; ++i) {
            float a = 0;
            for (int s = 0; s < n; ++s)
                a += scores[s] * v[(s*kv+g)*d+i];
            y[base+i] = a;
        }
    }
}

static inline void gelu(float *x, int n)
{
    for (int i = 0; i < n; ++i)
        x[i] = 0.5f * x[i] * (1.0f + erff(x[i]*0.7071067811865476f));
}

static inline void residual(float *x, const float *v)
{
    for (int i = 0; i < STEPS*DIM; ++i)
        x[i] += v[i];
}
#endif
