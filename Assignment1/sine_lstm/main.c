#include <stdio.h>

void entry(const float input[1][12][1], float output[1][1]);

int main(int argc, char **argv)
{
    if (argc != 2) {
        fprintf(stderr, "Usage: %s sine_input.bin\n", argv[0]);
        return 1;
    }

    FILE *sample = fopen(argv[1], "rb");
    if (!sample) {
        perror(argv[1]);
        return 1;
    }

    float input[1][12][1];
    size_t bytes = fread(input, 1, sizeof input, sample);
    int extra = fgetc(sample);
    int failed = ferror(sample);
    fclose(sample);
    if (bytes != sizeof input || extra != EOF || failed) {
        fprintf(stderr, "Expected exactly 12 float32 values.\n");
        return 1;
    }

    float output[1][1];
    entry(input, output);
    printf("%.9g\n", output[0][0]);
    return 0;
}
