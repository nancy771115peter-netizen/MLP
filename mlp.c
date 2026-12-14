/*本文件实现单隐藏层网络。训练、验证、测试和梯度校验共用同一组传播函数。*/
#include "mlp.h"
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/*——————————————网络参数的分配和复制——————————————*/
// 第一组权重有 inputs * hidden 个元素，第二组有 outputs * hidden 个元素
static size_t count_for(int inputs, int hidden, int outputs)
{
    if(inputs <= 0 || outputs <= 0 || hidden <= 0 || hidden > MODEL_MAX_HIDDEN)
        return 0;
    // 先用较宽的整数计算，避免在 32 位系统上将过大的申请长度截断
    uint64_t count = ((uint64_t)inputs + outputs + 1) * hidden + outputs;
    return count <= SIZE_MAX / sizeof(double) ? (size_t)count : 0;
}

size_t parameter_count(const Network *net)
{
    return count_for(net->inputs, net->hidden, net->outputs);
}

int network_create(Network *net, int inputs, int hidden, int outputs)
{
    size_t count = count_for(inputs, hidden, outputs);
    if(!net || net->storage || !count) return 0;
    double *storage = calloc(count, sizeof(double));
    if(!storage) return 0;

    // 一次分配后按 W1、W2、b1、b2 分段，模型备份和批内梯度都沿用该次序
    net->inputs = inputs;
    net->hidden = hidden;
    net->outputs = outputs;
    net->storage = storage;
    net->weight_in = storage;
    net->weight_mid = net->weight_in + (size_t)inputs * hidden;
    net->bias_hid = net->weight_mid + (size_t)outputs * hidden;
    net->bias_out = net->bias_hid + hidden;
    return 1;
}

void network_release(Network *net)
{
    if(!net) return;
    free(net->storage);
    *net = (Network){0};
}

// 参数、激活值和误差都必须是有限数，遇到无穷大或非数值立即停止
static int finite_array(const double *values, size_t count)
{
    for(size_t i = 0; i < count; i++)
        if(!isfinite(values[i])) return 0;
    return 1;
}

static int valid_layout(const Network *net)
{
    return net && net->storage && parameter_count(net) &&
           net->weight_in == net->storage &&
           net->weight_mid == net->weight_in + (size_t)net->inputs * net->hidden &&
           net->bias_hid == net->weight_mid + (size_t)net->outputs * net->hidden &&
           net->bias_out == net->bias_hid + net->hidden;
}

int network_valid(const Network *net)
{
    return valid_layout(net) && finite_array(net->storage, parameter_count(net));
}

// 先检查源模型再复制，失败时上一次保存的最佳参数仍然有效
int network_copy(Network *dest, const Network *src)
{
    if(!valid_layout(dest) || !network_valid(src) || dest->inputs != src->inputs ||
       dest->hidden != src->hidden || dest->outputs != src->outputs) return 0;
    if(dest->storage != src->storage)
        memcpy(dest->storage, src->storage, parameter_count(src) * sizeof(double));
    return 1;
}

/*——————————————初始化两层权重——————————————*/
static double random_weight(double scale)
{
    double random = (double)rand() / RAND_MAX;
    return (-0.1 + random * 0.2) * scale;
}

void init_weights(Network *net, int xavier)
{
    int h = net->hidden;
    // Xavier 初始化将均匀分布的半宽从 0.1 调到 sqrt(6 / (输入数 + 输出数))
    double first = xavier ? sqrt(6.0 / (net->inputs + (double)h)) / 0.1 : 1.0;
    double second = xavier ? sqrt(6.0 / (net->outputs + (double)h)) / 0.1 : 1.0;
    // 按原实验的隐藏节点顺序取随机数，直接写入转置位置。同一随机种子仍对应同一组连接
    for(int j = 0; j < h; j++)
        for(int p = 0; p < net->inputs; p++)
            net->weight_in[(size_t)p*h + j] = random_weight(first);
    for(size_t i = 0; i < (size_t)net->outputs*h; i++)
        net->weight_mid[i] = random_weight(second);
}

/*——————————————前向传播和交叉熵——————————————*/
// Softmax 和交叉熵共用一次指数求和。先保存真实类别的得分，再把得分数组改写为概率
static double softmax_cross_entropy(double *scores, int n, int target)
{
    if(!finite_array(scores, n)) return NAN;
    double maximum = scores[0], correct = scores[target], sum = 0.0;
    for(int k = 1; k < n; k++)
        if(scores[k] > maximum) maximum = scores[k];

    // 减去最高分后每项均不超过 1，且至少有一项等于 1
    for(int k = 0; k < n; k++)
    {
        scores[k] = exp(scores[k] - maximum);
        sum += scores[k];
    }
    for(int k = 0; k < n; k++) scores[k] /= sum;
    // 从原始得分求交叉熵，避免真实类别概率舍入为零后对零取对数
    double loss = (maximum - correct) + log(sum);
    return isfinite(loss) ? loss : NAN;
}

double forward_pass(const Network *net, const double *x, int target, double *a, double *out)
{
    if((unsigned)target >= (unsigned)net->outputs) return NAN;
    int h = net->hidden;
    memset(a, 0, (size_t)h * sizeof(double));
    // 一个像素对应连续的 h 个权重。背景像素为零时，可以跳过这一整行
    for(int p = 0; p < net->inputs; p++)
    {
        if(x[p] == 0.0) continue;
        const double *row = net->weight_in + (size_t)p*h;
        for(int j = 0; j < h; j++) a[j] += x[p] * row[j];
    }
    for(int j = 0; j < h; j++) a[j] += net->bias_hid[j];
    if(!finite_array(a, h)) return NAN;
    // 隐藏层激活值随后用于计算输出层得分和 tanh 的导数
    for(int j = 0; j < h; j++) a[j] = tanh(a[j]);
    for(int k = 0; k < net->outputs; k++)
    {
        const double *row = net->weight_mid + (size_t)k*h;
        double sum = 0.0;
        for(int j = 0; j < h; j++) sum += row[j] * a[j];
        out[k] = sum + net->bias_out[k];
    }
    return softmax_cross_entropy(out, net->outputs, target);
}

/*——————————————反向传播——————————————*/
int backpropagate(const Network *net, int target, const double *a, double *out, double *dh)
{
    if((unsigned)target >= (unsigned)net->outputs) return 0;
    // 输出层误差等于预测概率减去独热标签，只有真实类别的分量需要减 1
    out[target] -= 1.0;
    int h = net->hidden;
    memset(dh, 0, (size_t)h * sizeof(double));
    // 必须用更新前的 W2 将输出层误差传回隐藏层，逐行累加 W2 的转置与 out 的乘积
    for(int k = 0; k < net->outputs; k++)
    {
        const double *row = net->weight_mid + (size_t)k*h;
        for(int j = 0; j < h; j++) dh[j] += row[j] * out[k];
    }
    // tanh 的导数为 1 减去激活值的平方
    for(int j = 0; j < h; j++) dh[j] *= 1.0 - a[j] * a[j];
    return finite_array(dh, h) && finite_array(out, net->outputs);
}
