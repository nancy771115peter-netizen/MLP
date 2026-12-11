#ifndef MODEL_IO_H
#define MODEL_IO_H

#include <stddef.h>

#define MODEL_MAX_HIDDEN 2048
#define MODEL_PATH_CAPACITY 4096

/* Owns one allocation; initialize with {0}, never copy this struct by value.
 * Arrays use W1[hidden,1024], W2[40,hidden], b1[hidden], b2[40]. */
typedef struct {
    int hidden;
    double *storage;
    double *weight_in, *weight_mid, *bias_hid, *bias_out;
} ModelSnapshot;

typedef struct {
    int best_epoch, max_epochs, patience;
    int seed, batch_size, training_samples, validation_samples;
    double learning_rate, min_delta, validation_loss;
} ModelMetadata;

/* All functions except release return 1 on success and 0 on failure.
 * create/load require an empty {0} output and transfer ownership on success.
 * Failed create/load/capture/restore leave caller outputs unchanged.
 * capture/restore arrays must be distinct, match hidden, and have full sizes.
 * No API initializes random weights or performs neural-network computation. */
int model_snapshot_create(ModelSnapshot *model, int hidden);
void model_snapshot_release(ModelSnapshot *model);
int model_snapshot_capture(ModelSnapshot *model,
    const double *weight_in, const double *weight_mid,
    const double *bias_hid, const double *bias_out);
int model_snapshot_restore(const ModelSnapshot *model,
    double *weight_in, double *weight_mid, double *bias_hid, double *bias_out);

/* Format v1: strict ASCII tokens, hexadecimal double values, fixed tanh /
 * Softmax / logits_lse_v1 / pixel_div_255 / SGD conventions. This is a model
 * export, not a resumable training checkpoint. The stored batch size
 * distinguishes per-example and mini-batch SGD. No optimizer/RNG state.
 * Numeric locale must be C (the application's default).
 * Save replaces the caller-owned path only after a complete verified write.
 * A pre-existing path.tmp causes failure and is never removed or overwritten.
 * Atomic replacement is not a promise of power-loss durability. */
int model_save(const char *path, const ModelSnapshot *model,
                const ModelMetadata *metadata);
int model_load(const char *path, ModelSnapshot *model, ModelMetadata *metadata);

/* Atomically reserve an independent run directory and return its best.mlp
 * path. Creates the parent directory if absent; its own parent must exist.
 * Parent directories and previous runs are never removed or overwritten.
 * Paths use the existing Windows ANSI/CP936 convention on Windows. */
int model_create_run(const char *parent, char *path, size_t capacity);

#endif
