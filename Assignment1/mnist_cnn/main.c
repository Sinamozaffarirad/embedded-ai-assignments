#include <stdio.h>

void entry(const float input[1][1][28][28], float output[1][10]);

int main(int argc, char **argv)
{
    if (argc != 2) {
        fprintf(stderr, "Usage: %s mnist_input.bin\n", argv[0]);
        return 1;
    }

    FILE *sample = fopen(argv[1], "rb");
    if (sample == NULL) {
        perror(argv[1]);
        return 1;
    }

    float input[1][1][28][28];
    const size_t bytes = fread(input, 1, sizeof input, sample);
    const int trailing = fgetc(sample);
    const int read_error = ferror(sample);
    fclose(sample);
    if (bytes != sizeof input || trailing != EOF || read_error) {
        fprintf(stderr, "Expected one 28x28 float32 image.\n");
        return 1;
    }

    float output[1][10];
    entry(input, output);
    int prediction = 0;
    for (int digit = 0; digit < 10; ++digit) {
        printf("%d %.9g\n", digit, output[0][digit]);
        if (output[0][digit] > output[0][prediction]) {
            prediction = digit;
        }
    }
    printf("prediction %d\n", prediction);
    return 0;
}
