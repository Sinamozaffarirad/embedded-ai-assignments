#ifndef MODEL_H
#define MODEL_H
#include <stdint.h>
#include <stdio.h>
#define INPUT_COUNT 12
#define OUTPUT_COUNT 3072
#define STEPS 12
#define DIM 64
#define VOCAB 256
typedef int64_t input_t;
extern FILE *trace_file;
int model_forward(const input_t *x, float *y, size_t batch);
size_t target_weight_bytes(void);
size_t tensor_bytes(void);
size_t descriptor_bytes(void);
size_t workspace_bytes(void);
#endif
