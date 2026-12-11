#include <stdint.h>
#include <stddef.h>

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

size_t differences(const uint8_t *x, const int8_t *w, const int32_t *bias,
                   const uint8_t *expected, int rows, int width, int cols,
                   int zx, int zy, int32_t m, int shift)
{
    size_t errors = 0;
    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            int32_t sum = bias[j];
            for (int k = 0; k < width; ++k)
                sum += (x[i * width + k] - zx) * w[j * width + k];
            errors += scale_output(sum, m, shift, zy) != expected[i * cols + j];
        }
    }
    return errors;
}
