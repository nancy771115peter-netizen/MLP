#ifndef PIXEL_H
#define PIXEL_H
#include "data.h"
#include <stdint.h>

/* W1 的内存布局为 [像素][隐藏节点]，模型文件仍为 [隐藏节点][像素]。 */
typedef struct {
    double *images, *transposed, *scratch, *state;
    int *labels, *order, *held_out;
    int hidden, n_train, n_val, batch;
    double momentum;
    uint32_t order_rng, image_rng;
    uint64_t split_id;
} PixelRun;

int pixel_open(PixelRun *run, const char *path, const unsigned char *training,
               int count, int hidden, int batch, double momentum, int seed,
               const double *input_weights);
void pixel_close(PixelRun *run);
int pixel_epoch(PixelRun *run, double *w1, double *w2, double *b1, double *b2,
                int shuffle, double augmentation, double rate, double *loss);
int pixel_validate(PixelRun *run, double *w2, double *b1, double *b2,
                   double *loss, double *accuracy);
#endif
