#include "pixel.h"
#include "mlp.h"
#include "model_io.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

enum { P = DATA_PIXELS, K = DATA_CLASSES, SIDE = 32 };
_Static_assert(P == SIDE * SIDE, "expected 32 x 32 grayscale images");

/* 划分仍使用原有 srand(42)。打乱和图像变换各有一个随机序列，
   因而两组对照仅开关增强时，样本的顺序完全一致。 */
static uint32_t draw(uint32_t *state)
{
    uint32_t x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    return *state = x;
}

static void shuffle_order(PixelRun *r)
{
    for(int i = r->n_train; i > 1; --i) {
        uint32_t n = (uint32_t)i, limit = UINT32_MAX - UINT32_MAX % n;
        uint32_t x;
        do { x = draw(&r->order_rng); } while(x > limit);
        int j = (int)(x % n);
        int tmp = r->order[i-1];
        r->order[i-1] = r->order[j];
        r->order[j] = tmp;
    }
}

static double symmetric(uint32_t *state, double radius)
{
    return radius * (2.0 * draw(state) / UINT32_MAX - 1.0);
}

/* 以图像中心为原点做逆变换和双线性插值。只改临时副本，边界外补零。 */
static void transform(const double *src, double *dst, double strength, uint32_t *rng)
{
    double dx = symmetric(rng, 1.7 * strength);
    double dy = symmetric(rng, 1.7 * strength);
    double sx = 1.0 + symmetric(rng, 0.14 * strength);
    double sy = 1.0 + symmetric(rng, 0.14 * strength);
    double tilt = symmetric(rng, 0.14 * strength);
    double shear = symmetric(rng, 0.13 * strength);
    for(int y = 0; y < SIDE; y++) {
        double u = 15.5 + dx - 15.5 * sx + (tilt + shear) * (y - 15.5);
        double v = 15.5 + dy + 15.5 * tilt + sy * (y - 15.5);
        for(int x = 0; x < SIDE; x++, u += sx, v -= tilt) {
            int i = (int)floor(u), j = (int)floor(v);
            double a = u - i, b = v - j;
            double value = 0;
            if((unsigned)i < SIDE-1 && (unsigned)j < SIDE-1) {
                const double *p = src + j*SIDE + i;
                value = (1-b)*((1-a)*p[0] + a*p[1])
                        + b*((1-a)*p[SIDE] + a*p[SIDE+1]);
            } else if(i >= -1 && i < SIDE && j >= -1 && j < SIDE) {
                for(int t = 0; t < 2; t++)
                    for(int s = 0; s < 2; s++)
                        if((unsigned)(j+t) < SIDE && (unsigned)(i+s) < SIDE)
                            value += src[(j+t)*SIDE+i+s] * (s ? a : 1-a) * (t ? b : 1-b);
            }
            dst[y*SIDE + x] = value;
        }
    }
}

void pixel_close(PixelRun *r)
{
    free(r->images);
    free(r->transposed);
    free(r->scratch);
    free(r->state);
    free(r->labels);
    free(r->order);
    free(r->held_out);
    *r = (PixelRun){0};
}

int pixel_open(PixelRun *r, const char *path, const unsigned char *training,
               int count, int h, int batch, double momentum, int seed, const double *w1)
{
    if(!r || !training || !w1 || count < 2 || h < 1 || h > MODEL_MAX_HIDDEN ||
       batch < 1 || !isfinite(momentum) || momentum < 0 || momentum >= 1 ||
       (batch != 1 && momentum != 0) || (size_t)count > SIZE_MAX / P / sizeof(double))
        return 0;
    FILE *fp = open_data(path);
    if(!fp) return 0;
    *r = (PixelRun){.hidden=h, .batch=batch, .momentum=momentum,
                    .order_rng=(uint32_t)seed ^ 0x9e3779b9u,
                    .image_rng=(uint32_t)seed ^ 0x85ebca6bu,
                    .split_id=UINT64_C(14695981039346656037)};
    r->images = malloc((size_t)count * P * sizeof(double));
    r->labels = malloc((size_t)count * sizeof(int));
    r->order = malloc((size_t)count * sizeof(int));
    r->held_out = malloc((size_t)count * sizeof(int));
    r->transposed = malloc(P * h * sizeof(double));
    r->scratch = malloc(2 * h * sizeof(double));
    if(batch > 1 || momentum > 0)
        r->state = calloc((P + K + 1)*h + K, sizeof(double));
    if(!r->images || !r->labels || !r->order || !r->held_out || !r->transposed ||
       !r->scratch || ((batch > 1 || momentum > 0) && !r->state)) goto bad;
    for(int i = 0; i < count; i++) {
        if(training[i] > 1 ||
           read_sample(fp, r->labels+i, r->images+(size_t)i*P) != DATA_OK) goto bad;
        if(training[i]) r->order[r->n_train++] = i;
        else r->held_out[r->n_val++] = i;
        r->split_id = (r->split_id ^ training[i]) * UINT64_C(1099511628211);
    }
    double last[P];
    int label;
    if(!r->n_train || !r->n_val || read_sample(fp, &label, last) != DATA_EOF) goto bad;
    for(int p = 0; p < P; p++)
        for(int j = 0; j < h; j++) r->transposed[p*h+j] = w1[j*P+p];
    close_data(fp);
    return 1;
bad:
    close_data(fp);
    pixel_close(r);
    return 0;
}

/* 遍历像素时连续访问一整行隐藏节点。输入为零的项对加权和没有贡献。
   像素累加顺序与原始逐行点积一致，最后再加偏置。 */
static double predict(PixelRun *r, int target, const double *x,
                      const double *w2, const double *b1, const double *b2, double *out)
{
    int h = r->hidden;
    double *restrict a = r->scratch;
    memset(a, 0, h * sizeof(double));
    for(int i = 0; i < P; i++) {
        if(x[i] == 0) continue;
        const double *row = r->transposed + i*h;
        for(int j = 0; j < h; j++) a[j] += x[i] * row[j];
    }
    for(int j = 0; j < h; j++) a[j] += b1[j];
    if(!finite_array(a, h)) return NAN;
    apply_hidden_activation(a, a, h);
    double z[K];
    for(int k = 0; k < K; k++) {
        double sum = 0;
        for(int j = 0; j < h; j++) sum += w2[k*h+j] * a[j];
        z[k] = sum + b2[k];
    }
    softmax(z, out, K);
    return loss_from_logits(z, K, target);
}

int pixel_validate(PixelRun *r, double *w2, double *b1, double *b2,
                   double *loss, double *accuracy)
{
    int correct = 0;
    double total = 0;
    for(int i = 0; i < r->n_val; i++) {
        int n = r->held_out[i], y = r->labels[n], pred = 0;
        double out[K];
        total += predict(r, y, r->images + (size_t)n*P, w2, b1, b2, out);
        if(!isfinite(total)) return -1;
        for(int k = 1; k < K; k++) if(out[k] > out[pred]) pred = k;
        correct += pred == y;
    }
    *loss = total / r->n_val;
    *accuracy = (double)correct / r->n_val;
    return r->n_val;
}

/* 一行外积的梯度是 scale * delta[j]。单样本立即更新，批量只累加；
   动量中的 state 是速度，跨样本和轮次保留，即使像素为零也要衰减。 */
static inline int update_row(double *restrict weights, double *restrict state,
                             const double *restrict delta, int n, double scale,
                             double rate, double beta)
{
    int bad = 0;
    if(!state) {
        for(int j = 0; j < n; j++) {
            weights[j] -= rate * (scale * delta[j]);
            bad |= !isfinite(weights[j]);
        }
    } else if(beta == 0) {
        for(int j = 0; j < n; j++) {
            state[j] += scale * delta[j];
            bad |= !isfinite(state[j]);
        }
    } else {
        for(int j = 0; j < n; j++) {
            state[j] = beta * state[j] + scale * delta[j];
            weights[j] -= rate * state[j];
            bad |= !isfinite(weights[j]) | !isfinite(state[j]);
        }
    }
    return !bad;
}

static int flush_batch(double *restrict weights, double *restrict sum, int n, double step)
{
    int bad = 0;
    for(int i = 0; i < n; i++) {
        weights[i] -= step * sum[i];
        sum[i] = 0;
        bad |= !isfinite(weights[i]);
    }
    return !bad;
}

int pixel_epoch(PixelRun *r, double *w1, double *w2, double *b1, double *b2,
                int shuffle, double augmentation, double rate, double *loss)
{
    int h = r->hidden, pending = 0;
    double total = 0, beta = r->momentum;
    double *a = r->scratch, *dh = a+h, *state = r->state;
    double *sw2 = state ? state + P*h : NULL;
    double *sb1 = state ? sw2 + K*h : NULL;
    double *sb2 = state ? sb1 + h : NULL;
    if(!isfinite(rate) || rate <= 0 || !isfinite(augmentation) ||
       augmentation < 0 || augmentation > 2) return -1;
    if(shuffle) shuffle_order(r);
    for(int t = 0; t < r->n_train; t++) {
        int n = r->order[t], y = r->labels[n];
        double image[P], delta[K];
        const double *x = r->images + (size_t)n * P;
        /* 保留约 1/5 的原图，避免连续训练时只看到插值后的笔画。 */
        if(augmentation > 0 && draw(&r->image_rng) % 5 != 0) {
            transform(x, image, augmentation, &r->image_rng);
            x = image;
        }
        total += predict(r, y, x, w2, b1, b2, delta);
        if(!isfinite(total)) return -1;
        delta[y] -= 1;
        /* 必须先用未更新的 W2 求隐藏层误差。 */
        calculate_hidden_delta(w2, delta, a, dh, h, K);
        if(!finite_array(dh, h) || !finite_array(delta, K)) return -1;
        for(int p = 0; p < P; p++) {
            if(x[p] == 0 && beta == 0) continue;
            if(!update_row(r->transposed+p*h, state ? state+p*h : NULL,
                           dh, h, x[p], rate, beta)) return -1;
        }
        for(int k = 0; k < K; k++)
            if(!update_row(w2+k*h, sw2 ? sw2+k*h : NULL, a, h, delta[k], rate, beta))
                return -1;
        if(!update_row(b1, sb1, dh, h, 1, rate, beta) ||
           !update_row(b2, sb2, delta, K, 1, rate, beta)) return -1;
        if(r->batch > 1 && (++pending == r->batch || t+1 == r->n_train)) {
            double step = rate / pending;
            if(!flush_batch(r->transposed, state, P*h, step) ||
               !flush_batch(w2, sw2, K*h, step) || !flush_batch(b1, sb1, h, step) ||
               !flush_batch(b2, sb2, K, step)) return -1;
            pending = 0;
        }
    }
    for(int j = 0; j < h; j++)
        for(int i = 0; i < P; i++) w1[j*P+i] = r->transposed[i*h+j];
    *loss = total / r->n_train;
    return r->n_train;
}
