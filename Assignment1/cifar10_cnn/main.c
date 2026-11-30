#include <stdio.h>

void entry(const float input[1][3][32][32], float output[1][10]);

int main(int argc, char **argv)
{
    if (argc != 2) {
        fprintf(stderr, "Usage: %s cifar10_input.bin\n", argv[0]);
        return 1;
    }

    FILE *samples = fopen(argv[1], "rb");
    if (samples == NULL) {
        perror(argv[1]);
        return 1;
    }

    static float input[1][3][32][32];
    float output[1][10];
    size_t count = 0;
    size_t bytes;
    while ((bytes = fread(input, 1, sizeof input, samples)) == sizeof input) {
        entry(input, output);
        int prediction = 0;
        for (int label = 0; label < 10; ++label) {
            printf("%d %.9g\n", label, output[0][label]);
            if (output[0][label] > output[0][prediction]) {
                prediction = label;
            }
        }
        printf("prediction %d\n", prediction);
        ++count;
    }
    const int read_error = ferror(samples);
    fclose(samples);
    if (bytes != 0 || count == 0 || read_error) {
        fprintf(stderr, "Expected one or more 3x32x32 float32 CIFAR-10 images.\n");
        return 1;
    }
    return 0;
}
