#include <stdio.h>

void entry(const float input[1][3][32][32], float output[1][10]);

int main(int argc, char **argv)
{
    if (argc != 2) {
        fprintf(stderr, "Usage: %s cifar10_input.bin\n", argv[0]);
        return 1;
    }

    FILE *sample = fopen(argv[1], "rb");
    if (sample == NULL) {
        perror(argv[1]);
        return 1;
    }

    static float input[1][3][32][32];
    const size_t bytes = fread(input, 1, sizeof input, sample);
    const int trailing = fgetc(sample);
    const int read_error = ferror(sample);
    fclose(sample);
    if (bytes != sizeof input || trailing != EOF || read_error) {
        fprintf(stderr, "Expected one 3x32x32 float32 CIFAR-10 image.\n");
        return 1;
    }

    float output[1][10];
    entry(input, output);
    int prediction = 0;
    for (int label = 0; label < 10; ++label) {
        printf("%d %.9g\n", label, output[0][label]);
        if (output[0][label] > output[0][prediction]) {
            prediction = label;
        }
    }
    printf("prediction %d\n", prediction);
    return 0;
}
