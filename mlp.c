/*本文件完成核心的数据计算、传播、更新函数
主要分为前向传播和反向传播两大部分*/
#include "mlp.h"
#include "data.h"
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
/*——————————————前向传播部分——————————————*/
//交叉熵损失函数
double loss(
    double *label,
    int size,
    double *predict)
{
    double cross_loss = 0.0;
    for(int i = 0; i < size; i++)
    {
        // 标签权重为 0 的项对交叉熵贡献为 0，先跳过以免计算 log(0)。
        if(label[i] == 0.0)
            continue;
        if(predict[i] <= 0.0)
            return INFINITY;
        cross_loss -= label[i] * log(predict[i]);
    }
    return cross_loss;
}

/* Stable one-hot cross entropy; no probability clipping. */
int finite_array(const double *values, int size)
{
    if(values == NULL || size <= 0) return 0;
    for(int i = 0; i < size; i++)
        if(!isfinite(values[i])) return 0;
    return 1;
}

double loss_from_logits(const double *logits, int size, int target)
{
    if(!finite_array(logits, size) || target < 0 || target >= size) return NAN;
    double maximum = logits[0], sum = 0.0;
    for(int i = 1; i < size; i++)
        if(logits[i] > maximum) maximum = logits[i];
    for(int i = 0; i < size; i++) sum += exp(logits[i] - maximum);
    double result = (maximum - logits[target]) + log(sum);
    return isfinite(result) ? result : NAN;
}

//初始化权重
void init_weight(
    double *weight,
    int size)
{
    //随机种子在调用的时候再固定，那样只用执行一次
    for(int i = 0; i < size; i++)
    {
        double random = (double)rand() / RAND_MAX;
        weight[i] = -0.1 + random * 0.2;  //把权重初始化到-0.1~0.1
    }
}

//softmax回归函数
void softmax(double *z,
             double *out,
             int size)
{
    // 输入没有元素时提前返回，避免访问 z[0]。
    if(size <= 0)
        return;
    double sum = 0.0, max = z[0];
    for(int i = 1; i < size; i++)   //找出最大值
        if(z[i] > max)
            max = z[i];
    for(int i = 0; i < size; i++)
    {
        out[i] = exp(z[i] - max);  //减去最大值，防止溢出
        sum += out[i];
    }
    for(int i = 0; i < size; i++)
        out[i] /= sum;
}

//激活函数
void apply_hidden_activation(
    double *z,
    double *a,
    int size)
{
    for(int i = 0; i < size; i++)
        a[i] = tanh(z[i]);
}

// 初始化网络权重
int init_network(
    double **weight_in, double **weight_mid,
    double **bias_hid, double **bias_out,
    int size_in, int size_hid, int size_out)
{
    if(weight_in == NULL || weight_mid == NULL ||
            bias_hid == NULL || bias_out == NULL)
        return 0;
    // 防止多个输出参数指向同一个地址
    if(weight_in == weight_mid || weight_in == bias_hid || weight_in == bias_out ||
            weight_mid == bias_hid || weight_mid == bias_out || bias_hid == bias_out)
        return 0;
    // 全部置空，便于失败时统一释放
    *weight_in = NULL;
    *weight_mid = NULL;
    *bias_hid = NULL;
    *bias_out = NULL;
    // 检查维度
    if(size_in <= 0 || size_hid <= 0 || size_out <= 0 ||
            size_in > INT_MAX / size_hid || size_out > INT_MAX / size_hid)
        return 0;
    int input_count = size_in * size_hid;
    int output_count = size_hid * size_out;
    // 检查内存大小是否可能溢出
    if((uintmax_t)input_count > SIZE_MAX / sizeof(double) ||
            (uintmax_t)output_count > SIZE_MAX / sizeof(double))
        return 0;
    // 申请输入层到隐藏层的权重
    *weight_in = malloc((size_t)input_count * sizeof(double));
    // 申请隐藏层到输出层的权重
    *weight_mid = malloc((size_t)output_count * sizeof(double));
    // 申请偏置，并初始化为 0
    *bias_hid = calloc((size_t)size_hid, sizeof(double));
    *bias_out = calloc((size_t)size_out, sizeof(double));
    // 只要有一个申请失败，就全部释放
    if(*weight_in == NULL || *weight_mid == NULL ||
            *bias_hid == NULL || *bias_out == NULL)
    {
        free(*weight_in);
        free(*weight_mid);
        free(*bias_hid);
        free(*bias_out);
        *weight_in = NULL;
        *weight_mid = NULL;
        *bias_hid = NULL;
        *bias_out = NULL;
        return 0;
    }
    // 初始化权重
    init_weight(*weight_in, input_count);
    init_weight(*weight_mid, output_count);
    return 1;
}

// 矩阵与向量相乘
void matrix_vector_multiply(
    double *A, int m, int n,
    double *x, double *y)
{
    for(int i = 0; i < m; i++)
    {
        y[i] = 0.0;
        for(int j = 0; j < n; j++)
            y[i] += A[i * n + j] * x[j];
    }
}

// 前向传播（一个隐藏层，新增偏置！）
void forward_pass(
    double *in, int size_in,
    double *hid, double *hid_stim, int size_hid,
    double *out0, double *out, int size_out,
    double *weight_in, double *weight_mid,
    double *bias_hid, double *bias_out)
/*各个数组大小：
weight_in ：size_hid * size_in
in ：size_in
hid&hid_stim：size_hid
out0&out：size_out
weight_mid ：size_out * size_hid
*/
{
    // 输入层 -> 隐藏层
    matrix_vector_multiply(weight_in, size_hid, size_in, in, hid);
    // 加隐藏层偏置
    for(int i = 0; i < size_hid; i++)
        hid[i] += bias_hid[i];
    // 隐藏层激活
    apply_hidden_activation(hid, hid_stim, size_hid);
    // 隐藏层 -> 输出层
    matrix_vector_multiply(weight_mid, size_out, size_hid, hid_stim, out0);
    // 加输出层偏置
    for(int i = 0; i < size_out; i++)
        out0[i] += bias_out[i];
    // softmax处理
    softmax(out0, out, size_out);
}
/*——————————————反向传播部分——————————————*/
// 注：train_epoch 负责 SGD/mini-batch 更新时机；本文件只计算梯度和执行更新。
// 计算隐藏层误差信号（便于扩充隐藏层）
void calculate_hidden_delta(
    double *weight_next,    //当前层到下一层的权重
    double *delta_next,     //下一层误差信号
    double *stim_curr,      //当前层激活输出
    double *delta_curr,     //当前层误差信号
    int size_curr, int size_next)
{
    for(int i = 0; i < size_curr; i++)
    {
        delta_curr[i] = 0.0;
        for(int j = 0; j < size_next; j++)
            delta_curr[i] += weight_next[j * size_curr + i] * delta_next[j];
        delta_curr[i] *= (1.0 - stim_curr[i] * stim_curr[i]);
    }
}

//反向传播，计算梯度（一个隐藏层）
void backpropagate(
    double *label, double *out, double *in, double *hid_stim,
    double *weight_mid,
    double *delta_out, double *delta_hid,
    double *grad_mid, double *grad_in, double *grad_bias_hid, double *grad_bias_out,
    int size_out, int size_hid, int size_in)
{
    // 计算输出层误差信号
    for(int i = 0; i < size_out; i++)
        delta_out[i] = out[i] - label[i];
    //隐藏层到输出层权重梯度
    for(int i = 0; i < size_out; i++)
        for(int j = 0; j < size_hid; j++)
            grad_mid[i * size_hid + j] = delta_out[i] * hid_stim[j];
    //隐层到输出偏置梯度
    for(int i = 0; i < size_out; i++)
        grad_bias_out[i] = delta_out[i];
    //隐藏层到输出误差信号
    calculate_hidden_delta(weight_mid, delta_out, hid_stim, delta_hid, size_hid, size_out);
    //输入层到隐藏层权重梯度
    for(int i = 0; i < size_hid; i++)
        for(int j = 0; j < size_in; j++)
            grad_in[i * size_in + j] = delta_hid[i] * in[j];
    //隐藏层偏置梯度
    for(int i = 0; i < size_hid; i++)
        grad_bias_hid[i] = delta_hid[i];
}
//梯度下降，更新权重
void apply_gradient_update(
    double *weight, double *grad,
    int size, double learning_rate)    //learning_rate:学习率
{
    for(int i = 0; i < size; i++)
        weight[i] -= learning_rate * grad[i];
}
