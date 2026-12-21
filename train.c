/*本文件统一实现逐样本 SGD、小批量 SGD 和动量法的训练与评估。*/
#include "train.h"
#include "pixel.h"
#include <math.h>
#include <stdlib.h>

/*——————————————训练状态、洗牌和图像增强——————————————*/
int trainer_init(Trainer *t, Network *net, int batch_size, double momentum, int seed)
{
    if(!t || t->net || !network_valid(net) || batch_size < 1 || seed <= 0 ||
       !isfinite(momentum) || momentum < 0 || momentum >= 1 ||
       (batch_size > 1 && momentum != 0)) return 0;

    // 种子是正的有符号整数，与最高位为 1 的两个不同常量异或，得到两个非零初值
    Trainer run = {
        .net = net, .batch_size = batch_size, .momentum = momentum,
        .order_rng = (uint32_t)seed ^ 0x9e3779b9u,
        .image_rng = (uint32_t)seed ^ 0x85ebca6bu
    };
    run.scratch = malloc((2u * net->hidden + (size_t)net->outputs) * sizeof(double));
    if(!run.scratch) return 0;
    // 梯度和、速度的形状都与网络参数相同，各段的初值均为零
    if((batch_size > 1 || momentum > 0) &&
       !network_create(&run.state, net->inputs, net->hidden, net->outputs))
    {
        free(run.scratch);
        return 0;
    }
    *t = run;
    return 1;
}

void trainer_release(Trainer *t)
{
    network_release(&t->state);
    free(t->scratch);
    *t = (Trainer){0};
}

// xorshift32 的起始状态必须非零，每次调用后将新状态写回原位置
static inline uint32_t next_random(uint32_t *state)
{
    uint32_t x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    return *state = x;
}

// Fisher-Yates 洗牌。每次从尚未排定的前 i 个下标中随机选一个，放到第 i 个位置
static void shuffle_order(int *order, int count, uint32_t *rng)
{
    for(int i = count; i > 1; --i)
    {
        // 非零状态下 next_random 的结果为 1 到 UINT32_MAX。只接受前 limit 个数，
        // 使可选数的总量恰好是 i 的整数倍，取余后每个下标被选中的机会相同
        uint32_t n = (uint32_t)i, limit = UINT32_MAX - UINT32_MAX % n;
        uint32_t x;
        do { x = next_random(rng); } while(x > limit);
        int j = (int)(x % n);
        int tmp = order[i-1];
        order[i-1] = order[j];
        order[j] = tmp;
    }
}

// 将随机数缩放到以 0 为中心、最大偏移量为 radius 的范围内
static double symmetric(uint32_t *state, double radius)
{
    return radius * (2.0 * next_random(state) / UINT32_MAX - 1.0);
}

// 分步取随机数，保证同一种子下六个参数的抽取顺序固定
static ImageTransform random_transform(uint32_t *rng, double strength)
{
    ImageTransform map;
    map.dx = symmetric(rng, 1.7 * strength);
    map.dy = symmetric(rng, 1.7 * strength);
    map.sx = 1.0 + symmetric(rng, 0.14 * strength);
    map.sy = 1.0 + symmetric(rng, 0.14 * strength);
    map.tilt = symmetric(rng, 0.14 * strength);
    map.shear = symmetric(rng, 0.13 * strength);
    return map;
}

/*——————————————三种参数更新方式——————————————*/
// 处理一行 n 个参数，第 j 个参数的梯度为 scale * delta[j]，无需先生成完整梯度矩阵
// state 为空时直接更新，有状态时由 beta 区分批内累加和动量更新
// 循环内用 bad 记录是否出现过无穷大或非数值，整行均为有限值时返回 1
static inline int update_row(double *restrict weights, double *restrict state,
                             const double *restrict delta, int n, double scale,
                             double rate, double beta)
{
    int bad = 0;
    if(!state)
    {
        // 逐样本 SGD 每读完一条样本，就沿负梯度方向走一步
        for(int j = 0; j < n; j++)
        {
            weights[j] -= rate * (scale * delta[j]);
            bad |= !isfinite(weights[j]);
        }
    }
    else if(beta == 0)
    {
        for(int j = 0; j < n; j++)
        {
            // 小批量法先累加各样本的梯度，整批样本共用同一组权重
            state[j] += scale * delta[j];
            bad |= !isfinite(state[j]);
        }
    }
    else
    {
        for(int j = 0; j < n; j++)
        {
            // 动量法保留上次速度的 beta 倍，再加本次梯度。学习率只乘在更新量上
            state[j] = beta * state[j] + scale * delta[j];
            weights[j] -= rate * state[j];
            bad |= !isfinite(weights[j]) | !isfinite(state[j]);
        }
    }
    return !bad;
}

// 四组参数在内存中连续排列，可用一个循环完成整批更新，并将梯度和清零
static int flush_batch(Trainer *t, double rate)
{
    if(!t->pending) return 1;
    // 最后一个批次可能未满，用实际累加的样本数求均值
    double step = rate / t->pending;
    double *weights = t->net->storage, *sum = t->state.storage;
    size_t count = parameter_count(t->net);
    int bad = 0;
    for(size_t i = 0; i < count; i++)
    {
        weights[i] -= step * sum[i];
        sum[i] = 0.0;
        bad |= !isfinite(weights[i]);
    }
    t->pending = 0;
    return !bad;
}

/*——————————————单个样本的训练——————————————*/
double train_step(Trainer *t, const double *x, int target, double rate)
{
    if(!t || !t->net || !x || !isfinite(rate) || rate <= 0.0) return NAN;
    Network *net = t->net, *state = &t->state;
    int h = net->hidden, k_count = net->outputs;
    double *a = t->scratch, *dh = a + h, *out = dh + h;
    double beta = t->momentum;
    double loss = forward_pass(net, x, target, a, out);
    // 两层误差必须在任何参数更新之前全部算完，此后 out 由概率变为输出层误差
    if(!isfinite(loss) || !backpropagate(net, target, a, out, dh)) return NAN;

    // 转置后的第一层第 p 行梯度为 x[p] * dh。像素为零时本次梯度为零，
    // 但动量法仍要衰减历史速度并用它更新权重，只有 beta 为零时才能跳过
    for(int p = 0; p < net->inputs; p++)
    {
        if(x[p] == 0 && beta == 0) continue;
        size_t offset = (size_t)p*h;
        if(!update_row(net->weight_in + offset, state->weight_in ? state->weight_in + offset : NULL,
                       dh, h, x[p], rate, beta)) return NAN;
    }
    // 第二层第 k 行的梯度为 out[k] * a，偏置的梯度等于对应层的误差
    for(int k = 0; k < k_count; k++)
    {
        size_t offset = (size_t)k*h;
        if(!update_row(net->weight_mid + offset, state->weight_mid ? state->weight_mid + offset : NULL,
                       a, h, out[k], rate, beta)) return NAN;
    }
    if(!update_row(net->bias_hid, state->bias_hid, dh, h, 1.0, rate, beta) ||
       !update_row(net->bias_out, state->bias_out, out, k_count, 1.0, rate, beta)) return NAN;

    // 逐样本法已在 update_row 中更新。小批量法只有在这一批凑齐时才更新
    if(t->batch_size > 1 && ++t->pending == t->batch_size && !flush_batch(t, rate))
        return NAN;
    return loss;
}

/*——————————————单轮训练——————————————*/
static int matches_dataset(const Network *net)
{
    return net && net->inputs == DATA_PIXELS && net->outputs == DATA_CLASSES;
}

int train_epoch(Trainer *t, const Dataset *data, DataSplit *split,
                int shuffle, double augmentation, double rate, double *loss)
{
    if(!t || !matches_dataset(t->net) || t->pending || !data || !data->rows ||
       !split || !split->training || split->n_train <= 0 || split->n_train > data->count ||
       !loss || !isfinite(augmentation) || augmentation < 0 || augmentation > 2) return -1;

    if(shuffle) shuffle_order(split->training, split->n_train, &t->order_rng);
    double total = 0.0;
    for(int i = 0; i < split->n_train; i++)
    {
        int index = split->training[i];
        if(index < 0 || index >= data->count) return -1;
        const Sample *sample = &data->rows[index];
        const double *x = sample->pixels;
        double image[DATA_PIXELS];
        // 开启增强后仍保留约五分之一的原图。新图只在处理当前样本时使用
        if(augmentation > 0 && next_random(&t->image_rng) % 5 != 0)
        {
            ImageTransform map = random_transform(&t->image_rng, augmentation);
            transform_image(x, image, map);
            x = image;
        }
        total += train_step(t, x, sample->label, rate);
        if(!isfinite(total)) return -1;
    }
    // 处理末尾不足一批的样本。动量法的速度保存在 state 中，不在轮末清零
    if(!flush_batch(t, rate)) return -1;
    *loss = total / split->n_train;
    return split->n_train;
}

/*——————————————验证集和测试集共用的评估流程——————————————*/
int evaluate_dataset(const Network *net, const Dataset *data, const int *indices,
                     int count, double *loss, double *accuracy)
{
    if(!matches_dataset(net) || !network_valid(net) || !data || !data->rows ||
       count <= 0 || count > data->count || (!indices && count != data->count) ||
       !loss || !accuracy || loss == accuracy) return -1;
    // 整次评估复用一份激活值和概率数组，无须申请梯度或动量空间
    double *a = malloc((size_t)net->hidden * sizeof(double));
    if(!a) return -1;
    int correct = 0;
    double total = 0.0, out[DATA_CLASSES];
    for(int i = 0; i < count; i++)
    {
        int index = indices ? indices[i] : i;
        if(index < 0 || index >= data->count) goto error;
        const Sample *sample = &data->rows[index];
        total += forward_pass(net, sample->pixels, sample->label, a, out);
        if(!isfinite(total)) goto error;
        // 若多个类别并列，保留编号最小的一个
        int predicted = 0;
        for(int k = 1; k < DATA_CLASSES; k++)
            if(out[k] > out[predicted]) predicted = k;
        correct += predicted == sample->label;
    }
    free(a);
    *loss = total / count;
    *accuracy = (double)correct / count;
    return count;
error:
    free(a);
    return -1;
}
