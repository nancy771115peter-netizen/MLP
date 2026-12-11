#ifndef _WIN32
#define _POSIX_C_SOURCE 200809L
#endif
#include "model_io.h"
#include "data.h"
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#ifdef _WIN32
#include <direct.h>
#include <io.h>
#include <process.h>
#include <windows.h>
#else
#include <unistd.h>
#endif

static size_t parameter_count(int hidden)
{
    return (size_t)DATA_PIXELS * (size_t)hidden +
           (size_t)DATA_CLASSES * (size_t)hidden + (size_t)hidden + DATA_CLASSES;
}

static int empty_model(const ModelSnapshot *model)
{
    return model != NULL && model->hidden == 0 && model->storage == NULL &&
           model->weight_in == NULL && model->weight_mid == NULL &&
           model->bias_hid == NULL && model->bias_out == NULL;
}

static int valid_shape(const ModelSnapshot *model)
{
    return model != NULL && model->hidden > 0 && model->hidden <= MODEL_MAX_HIDDEN &&
           model->storage != NULL && model->weight_in == model->storage &&
           model->weight_mid == model->weight_in + (size_t)DATA_PIXELS * (size_t)model->hidden &&
           model->bias_hid == model->weight_mid + (size_t)DATA_CLASSES * (size_t)model->hidden &&
           model->bias_out == model->bias_hid + model->hidden;
}

static int finite_values(const double *values, size_t count)
{
    if(values == NULL) return 0;
    for(size_t i = 0; i < count; i++)
        if(!isfinite(values[i])) return 0;
    return 1;
}

static int valid_model(const ModelSnapshot *model)
{
    return valid_shape(model) && finite_values(model->storage, parameter_count(model->hidden));
}

static int valid_metadata(const ModelMetadata *meta)
{
    return meta != NULL && meta->max_epochs > 0 && meta->max_epochs <= 10000 &&
           meta->best_epoch > 0 && meta->best_epoch <= meta->max_epochs &&
           meta->patience >= 0 && meta->patience <= 10000 && meta->seed == 42 &&
           meta->batch_size == 1 && meta->training_samples > 0 && meta->validation_samples > 0 &&
           isfinite(meta->momentum) && meta->momentum >= 0.0 && meta->momentum < 1.0 &&
           isfinite(meta->learning_rate) && meta->learning_rate > 0.0 &&
           isfinite(meta->min_delta) && meta->min_delta >= 0.0 &&
           isfinite(meta->validation_loss) && meta->validation_loss >= 0.0;
}

int model_snapshot_create(ModelSnapshot *model, int hidden)
{
    if(!empty_model(model) || hidden <= 0 || hidden > MODEL_MAX_HIDDEN) return 0;
    size_t count = parameter_count(hidden);
    if(count > SIZE_MAX / sizeof(double)) return 0;
    ModelSnapshot result = {0};
    result.storage = calloc(count, sizeof(double));
    if(result.storage == NULL) return 0;
    result.hidden = hidden;
    result.weight_in = result.storage;
    result.weight_mid = result.weight_in + (size_t)DATA_PIXELS * (size_t)hidden;
    result.bias_hid = result.weight_mid + (size_t)DATA_CLASSES * (size_t)hidden;
    result.bias_out = result.bias_hid + hidden;
    *model = result;
    return 1;
}

void model_snapshot_release(ModelSnapshot *model)
{
    if(model == NULL) return;
    free(model->storage);
    memset(model, 0, sizeof(*model));
}

int model_snapshot_capture(ModelSnapshot *model,
    const double *weight_in, const double *weight_mid,
    const double *bias_hid, const double *bias_out)
{
    if(!valid_shape(model)) return 0;
    size_t in_count = (size_t)DATA_PIXELS * (size_t)model->hidden;
    size_t mid_count = (size_t)DATA_CLASSES * (size_t)model->hidden;
    if(!finite_values(weight_in, in_count) || !finite_values(weight_mid, mid_count) ||
       !finite_values(bias_hid, (size_t)model->hidden) || !finite_values(bias_out, DATA_CLASSES))
        return 0;
    memcpy(model->weight_in, weight_in, in_count * sizeof(double));
    memcpy(model->weight_mid, weight_mid, mid_count * sizeof(double));
    memcpy(model->bias_hid, bias_hid, (size_t)model->hidden * sizeof(double));
    memcpy(model->bias_out, bias_out, DATA_CLASSES * sizeof(double));
    return 1;
}

int model_snapshot_restore(const ModelSnapshot *model,
    double *weight_in, double *weight_mid, double *bias_hid, double *bias_out)
{
    if(!valid_model(model) || weight_in == NULL || weight_mid == NULL ||
       bias_hid == NULL || bias_out == NULL) return 0;
    memcpy(weight_in, model->weight_in, (size_t)DATA_PIXELS * (size_t)model->hidden * sizeof(double));
    memcpy(weight_mid, model->weight_mid, (size_t)DATA_CLASSES * (size_t)model->hidden * sizeof(double));
    memcpy(bias_hid, model->bias_hid, (size_t)model->hidden * sizeof(double));
    memcpy(bias_out, model->bias_out, DATA_CLASSES * sizeof(double));
    return 1;
}

/* Bounded token parser avoids out-of-range scanf integer conversions.
 * ASCII whitespace is accepted, embedded NULs and oversized tokens rejected. */
static int token(FILE *fp, char text[128])
{
    int ch;
    do { ch = fgetc(fp); } while(ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n');
    if(ch == EOF) return ferror(fp) ? -1 : 0;
    size_t length = 0;
    do
    {
        if(ch < 33 || ch > 126 || length == 127) return -1;
        text[length++] = (char)ch;
        ch = fgetc(fp);
    } while(ch != EOF && ch != ' ' && ch != '\t' && ch != '\r' && ch != '\n');
    if(ferror(fp)) return -1;
    text[length] = '\0';
    return 1;
}

static int expect(FILE *fp, const char *value)
{
    char text[128];
    return token(fp, text) == 1 && strcmp(text, value) == 0;
}

static int read_integer(FILE *fp, int *value)
{
    char text[128];
    if(token(fp, text) != 1) return 0;
    for(size_t i = 0; text[i] != '\0'; i++)
        if(text[i] < '0' || text[i] > '9') return 0;
    errno = 0;
    char *end;
    unsigned long parsed = strtoul(text, &end, 10);
    if(errno == ERANGE || *end != '\0' || parsed > INT_MAX) return 0;
    *value = (int)parsed;
    return 1;
}

static int read_double(FILE *fp, double *value)
{
    char text[128], *end;
    if(token(fp, text) != 1) return 0;
    errno = 0;
    double parsed = strtod(text, &end);
    /* Exact nonzero subnormals are valid; reject underflow to zero. */
    if(end == text || *end != '\0' || !isfinite(parsed) ||
       (errno == ERANGE && parsed == 0.0)) return 0;
    *value = parsed;
    return 1;
}

static int integer_field(FILE *fp, const char *name, int *value)
{
    return expect(fp, name) && read_integer(fp, value);
}

static int double_field(FILE *fp, const char *name, double *value)
{
    return expect(fp, name) && read_double(fp, value);
}

int model_load(const char *path, ModelSnapshot *model, ModelMetadata *metadata)
{
    if(path == NULL || !empty_model(model) || metadata == NULL) return 0;
    FILE *fp = fopen(path, "rb");
    if(fp == NULL) return 0;
    ModelSnapshot result = {0};
    ModelMetadata meta = {0};
    int input = 0, hidden = 0, output = 0, count = 0;
    int version = 0;
    int valid = expect(fp, "MLP_MODEL") && read_integer(fp, &version) &&
        (version == 1 || version == 2) &&
        expect(fp, "architecture") && read_integer(fp, &input) &&
        read_integer(fp, &hidden) && read_integer(fp, &output) &&
        input == DATA_PIXELS && output == DATA_CLASSES &&
        hidden > 0 && hidden <= MODEL_MAX_HIDDEN &&
        expect(fp, "activation") && expect(fp, "tanh") && expect(fp, "softmax") &&
        expect(fp, "preprocess") && expect(fp, "pixel_div_255") &&
        expect(fp, "loss") && expect(fp, "logits_lse_v1") &&
        expect(fp, "optimizer") &&
        ((version == 1 && expect(fp, "sgd")) ||
         (version == 2 && expect(fp, "momentum") &&
          double_field(fp, "momentum", &meta.momentum) && meta.momentum > 0.0)) &&
        integer_field(fp, "seed", &meta.seed) &&
        integer_field(fp, "batch_size", &meta.batch_size) &&
        integer_field(fp, "max_epochs", &meta.max_epochs) &&
        integer_field(fp, "patience", &meta.patience) &&
        double_field(fp, "learning_rate", &meta.learning_rate) &&
        double_field(fp, "min_delta", &meta.min_delta) &&
        integer_field(fp, "best_epoch", &meta.best_epoch) &&
        double_field(fp, "validation_loss", &meta.validation_loss) &&
        integer_field(fp, "training_samples", &meta.training_samples) &&
        integer_field(fp, "validation_samples", &meta.validation_samples) &&
        valid_metadata(&meta) && integer_field(fp, "parameters", &count) &&
        (size_t)count == parameter_count(hidden) && model_snapshot_create(&result, hidden);
    if(valid)
        for(size_t i = 0; i < parameter_count(hidden); i++)
            if(!read_double(fp, &result.storage[i])) { valid = 0; break; }
    char extra[128];
    valid = valid && expect(fp, "end") && token(fp, extra) == 0;
    if(fclose(fp) != 0) valid = 0;
    if(!valid)
    {
        model_snapshot_release(&result);
        errno = EINVAL;
        return 0;
    }
    *model = result;
    *metadata = meta;
    return 1;
}

static FILE *open_exclusive(const char *path)
{
#ifdef _WIN32
    int fd = _open(path, _O_WRONLY | _O_CREAT | _O_EXCL | _O_BINARY, _S_IREAD | _S_IWRITE);
    if(fd < 0) return NULL;
    FILE *fp = _fdopen(fd, "wb");
    if(fp == NULL) { _close(fd); remove(path); }
#else
    int fd = open(path, O_WRONLY | O_CREAT | O_EXCL, 0600);
    if(fd < 0) return NULL;
    FILE *fp = fdopen(fd, "wb");
    if(fp == NULL) { close(fd); remove(path); }
#endif
    return fp;
}

static int same_metadata(const ModelMetadata *a, const ModelMetadata *b)
{
    return a->best_epoch == b->best_epoch && a->max_epochs == b->max_epochs &&
        a->patience == b->patience && a->seed == b->seed && a->batch_size == b->batch_size &&
        a->training_samples == b->training_samples && a->validation_samples == b->validation_samples &&
        a->learning_rate == b->learning_rate && a->min_delta == b->min_delta &&
        a->validation_loss == b->validation_loss && a->momentum == b->momentum;
}

int model_save(const char *path, const ModelSnapshot *model, const ModelMetadata *meta)
{
    if(path == NULL || *path == '\0' || !valid_model(model) || !valid_metadata(meta)) return 0;
    char temporary[MODEL_PATH_CAPACITY];
    int length = snprintf(temporary, sizeof(temporary), "%s.tmp", path);
    if(length < 0 || (size_t)length >= sizeof(temporary)) return 0;
    FILE *fp = open_exclusive(temporary);
    if(fp == NULL) return 0;
    // Preserve legacy version 1 formatting for ordinary SGD models.
    int uses_momentum = meta->momentum > 0.0;
    int valid = fprintf(fp,
        "MLP_MODEL %d\narchitecture %d %d %d\nactivation tanh softmax\n"
        "preprocess pixel_div_255\nloss logits_lse_v1\noptimizer %s\n",
        uses_momentum ? 2 : 1, DATA_PIXELS, model->hidden, DATA_CLASSES,
        uses_momentum ? "momentum" : "sgd") >= 0;
    if(valid && uses_momentum) valid = fprintf(fp, "momentum %a\n", meta->momentum) >= 0;
    valid = valid && fprintf(fp,
        "seed %d\nbatch_size %d\nmax_epochs %d\npatience %d\n"
        "learning_rate %a\nmin_delta %a\nbest_epoch %d\nvalidation_loss %a\n"
        "training_samples %d\nvalidation_samples %d\nparameters %zu\n",
        meta->seed, meta->batch_size,
        meta->max_epochs, meta->patience, meta->learning_rate, meta->min_delta,
        meta->best_epoch, meta->validation_loss, meta->training_samples,
        meta->validation_samples, parameter_count(model->hidden)) >= 0;
    for(size_t i = 0; valid && i < parameter_count(model->hidden); i++)
        valid = fprintf(fp, "%a\n", model->storage[i]) >= 0;
    if(valid) valid = fputs("end\n", fp) != EOF;
    if(fflush(fp) != 0) valid = 0;
    if(fclose(fp) != 0) valid = 0;

    /* Read back before replacing any previously valid export. */
    ModelSnapshot verified = {0};
    ModelMetadata verified_meta = {0};
    if(valid)
        valid = model_load(temporary, &verified, &verified_meta) &&
                verified.hidden == model->hidden && same_metadata(meta, &verified_meta) &&
                memcmp(model->storage, verified.storage,
                       parameter_count(model->hidden) * sizeof(double)) == 0;
    model_snapshot_release(&verified);
    if(valid)
    {
#ifdef _WIN32
        valid = MoveFileExA(temporary, path, MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH) != 0;
#else
        valid = rename(temporary, path) == 0;
#endif
    }
    if(!valid) remove(temporary);
    return valid;
}

static int make_directory(const char *path)
{
#ifdef _WIN32
    return _mkdir(path);
#else
    return mkdir(path, 0700);
#endif
}

int model_create_run(const char *parent, char *path, size_t capacity)
{
    if(parent == NULL || *parent == '\0' || path == NULL ||
       strlen(parent) > MODEL_PATH_CAPACITY - 100) return 0;
    time_t now = time(NULL);
    if(now == (time_t)-1) return 0;
#ifdef _WIN32
    long process_id = (long)_getpid();
#else
    long process_id = (long)getpid();
#endif
    if(make_directory(parent) != 0)
    {
        struct stat info;
        if(errno != EEXIST || stat(parent, &info) != 0 || !S_ISDIR(info.st_mode)) return 0;
    }
    for(int attempt = 0; attempt < 1000; attempt++)
    {
        char directory[MODEL_PATH_CAPACITY], candidate[MODEL_PATH_CAPACITY];
        int n = snprintf(directory, sizeof(directory), "%s/run-%" PRIdMAX "-%ld-%d",
                         parent, (intmax_t)now, process_id, attempt);
        if(n < 0 || (size_t)n >= sizeof(directory)) return 0;
        n = snprintf(candidate, sizeof(candidate), "%s/best.mlp", directory);
        if(n < 0 || (size_t)n >= sizeof(candidate) || (size_t)n >= capacity) return 0;
        if(make_directory(directory) == 0)
        {
            memcpy(path, candidate, (size_t)n + 1);
            return 1;
        }
        if(errno != EEXIST) return 0;
    }
    return 0;
}
