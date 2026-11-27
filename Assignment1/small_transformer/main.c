#include <stdint.h>
#include <stdio.h>

enum { sequence_length = 32, vocabulary_size = 2048, class_count = 6 };

void entry(const int64_t input[1][sequence_length], float output[1][class_count]);

int main(int argc, char **argv)
{
    if (argc != 2) {
        fprintf(stderr, "Usage: %s trec_input.bin\n", argv[0]);
        return 1;
    }

    FILE *sample = fopen(argv[1], "rb");
    if (sample == NULL) {
        perror(argv[1]);
        return 1;
    }

    int64_t input[1][sequence_length];
    const size_t bytes = fread(input, 1, sizeof input, sample);
    const int trailing = fgetc(sample);
    const int read_error = ferror(sample);
    fclose(sample);
    if (bytes != sizeof input || trailing != EOF || read_error) {
        fprintf(stderr, "Expected 32 int64 token IDs.\n");
        return 1;
    }
    for (int i = 0; i < sequence_length; ++i) {
        if (input[0][i] < 0 || input[0][i] >= vocabulary_size) {
            fprintf(stderr, "Token ID outside the model vocabulary.\n");
            return 1;
        }
    }

    float output[1][class_count];
    entry(input, output);
    int prediction = 0;
    for (int label = 0; label < class_count; ++label) {
        printf("%d %.9g\n", label, output[0][label]);
        if (output[0][label] > output[0][prediction]) {
            prediction = label;
        }
    }
    printf("prediction %d\n", prediction);
    return 0;
}
