#include "model.h"
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static input_t x[32 * INPUT_COUNT];
static float y[32 * OUTPUT_COUNT];

static int order(const void *a, const void *b)
{
    double x1 = *(const double *)a, x2 = *(const double *)b;
    return (x1 > x2) - (x1 < x2);
}

int main(int argc, char **argv)
{
    if (argc < 3 || argc > 5) {
        fprintf(stderr, "usage: %s inputs.bin outputs.bin [repeats] [trace.bin]\n", argv[0]);
        return 2;
    }
    long repeats = 0;
    if (argc > 3) {
        char *end;
        repeats = strtol(argv[3], &end, 10);
        if (end == argv[3] || *end || repeats < 0 || repeats > 999) return 6;
    }
    FILE *src = fopen(argv[1], "rb");
    if (!src || fseek(src, 0, SEEK_END)) return 3;
    long bytes = ftell(src);
    if (bytes <= 0 || bytes % (INPUT_COUNT * sizeof(input_t))) return 4;
    rewind(src);
    FILE *dst = fopen(argv[2], "wb");
    if (!dst) return 5;
    if (argc == 5 && !(trace_file = fopen(argv[4], "wb"))) return 7;
    size_t n, total = 0;
    while ((n = fread(x, INPUT_COUNT*sizeof(input_t), 32, src))) {
        if (model_forward(x, y, n)) return 8;
        if (fwrite(y, OUTPUT_COUNT*sizeof(float), n, dst) != n) return 9;
        total += n;
    }
    if (ferror(src) || fclose(dst)) return 10;
    if (trace_file) {
        if (fclose(trace_file)) return 11;
        trace_file = NULL;
    }
    printf("samples %zu\nworkspace %zu\ntensors %zu\ndescriptors %zu\n",
           total, workspace_bytes(), tensor_bytes(), descriptor_bytes());
    if (repeats) {
        double times[999];
        rewind(src);
        n = fread(x, INPUT_COUNT*sizeof(input_t), 32, src);
        for (int i = -3; i < repeats; ++i) {
            clock_t start = clock();
            if (model_forward(x, y, n)) return 12;
            if (i >= 0) times[i] = 1000.0*(clock()-start)/CLOCKS_PER_SEC;
        }
        qsort(times, repeats, sizeof(double), order);
        double median = 0.5 * (times[(repeats-1)/2] + times[repeats/2]);
        printf("batch %zu\nbatch_ms %.6f\n", n, median);
    }
    fclose(src);
    return 0;
}
