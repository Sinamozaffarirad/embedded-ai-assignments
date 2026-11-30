#include <stdio.h>

void entry(const float input[1][12][1], float output[1][1]);

int main(int argc, char **argv)
{
    if (argc != 2) {
        fprintf(stderr, "Usage: %s sine_input.bin\n", argv[0]);
        return 1;
    }

    FILE *samples = fopen(argv[1], "rb");
    if (!samples) {
        perror(argv[1]);
        return 1;
    }

    float input[1][12][1];
    float output[1][1];
    size_t count = 0;
    size_t bytes;
    while ((bytes = fread(input, 1, sizeof input, samples)) == sizeof input) {
        entry(input, output);
        printf("%.9g\n", output[0][0]);
        ++count;
    }
    int failed = ferror(samples);
    fclose(samples);
    if (bytes != 0 || count == 0 || failed) {
        fprintf(stderr, "Expected one or more windows of 12 float32 values.\n");
        return 1;
    }
    return 0;
}
