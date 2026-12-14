/*本文件实现单隐藏层网络的初始化、前向传播、交叉熵计算、反向传播和参数更新。*/
#include "mlp.h"
#include "data.h"
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
/*——————————————损失计算和数值检查——————————————*/
// 用各类别的预测概率计算交叉熵，真实标签决定每一项的权重
double loss(
    double *label,
    int size,
    double *predict)
{
    double cross_loss = 0.0;
    for(int i = 0; i < size; i++)
    {
        // 标签为零的项对损失没有贡献，直接跳过，避免对零取对数
        if(label[i] == 0.0)
            continue;
        // 标签非零而预测概率不为正时，无法得到有限的交叉熵
        if(predict[i] <= 0.0)
            return INFINITY;
        cross_loss -= label[i] * log(predict[i]);
    }
    return cross_loss;
}

// 逐个检查数组元素，空数组、无穷大或非数值都会使检查失败
int finite_array(const double *values, int size)
{
    if(values == NULL || size <= 0) return 0;
    for(int i = 0; i < size; i++)
        if(!isfinite(values[i])) return 0;
    return 1;
}

// 训练和评估直接用输出层得分求交叉熵，避免真实类别的概率太小而被舍入为零
double loss_from_logits(const double *logits, int size, int target)
{
    if(!finite_array(logits, size) || target < 0 || target >= size) return NAN;
    double maximum = logits[0], sum = 0.0;
    for(int i = 1; i < size; i++)
        if(logits[i] > maximum) maximum = logits[i];
    // 各项先减去最高分再求指数，至少有一项为 1，求和后可以安全取对数
    for(int i = 0; i < size; i++) sum += exp(logits[i] - maximum);
    // 补回先前减去的最高分，再减去真实类别的得分
    double result = (maximum - logits[target]) + log(sum);
    return isfinite(result) ? result : NAN;
}

/*——————————————网络初始化和前向传播——————————————*/
// 随机初始化一组权重
void init_weight(
    double *weight,
    int size)
{
    // 沿用主程序设置的随机种子，避免两组权重从同一串随机数开始取值
    for(int i = 0; i < size; i++)
    {
        double random = (double)rand() / RAND_MAX;
        weight[i] = -0.1 + random * 0.2;  // 把随机数从区间 [0, 1] 映射到 [-0.1, 0.1]
    }
}

// 对输出层的得分做指数归一化，得到各类别的预测概率
void softmax(double *z,
             double *out,
             int size)
{
    // 没有元素时直接返回，避免读取不存在的首项
    if(size <= 0)
        return;
    double sum = 0.0, max = z[0];
    for(int i = 1; i < size; i++)   // 先找出最高得分
        if(z[i] > max)
            max = z[i];
    for(int i = 0; i < size; i++)
    {
        out[i] = exp(z[i] - max);  // 减去最高分后，指数值不会超过 1
        sum += out[i];
    }
    // 每一项除以所有指数值的和，使各类别概率之和为 1
    for(int i = 0; i < size; i++)
        out[i] /= sum;
}

// 隐藏层使用双曲正切函数，将加上偏置后的结果映射到 -1 和 1 之间
void apply_hidden_activation(
    double *z,
    double *a,
    int size)
{
    for(int i = 0; i < size; i++)
        a[i] = tanh(z[i]);
}

// 为两组权重和两组偏置分别申请内存并设置初值
int init_network(
    double **weight_in, double **weight_mid,
    double **bias_hid, double **bias_out,
    int size_in, int size_hid, int size_out)
{
    if(weight_in == NULL || weight_mid == NULL ||
            bias_hid == NULL || bias_out == NULL)
        return 0;
    // 四个输出地址必须互不相同，避免后写入的地址覆盖先前申请的内存地址
    if(weight_in == weight_mid || weight_in == bias_hid || weight_in == bias_out ||
            weight_mid == bias_hid || weight_mid == bias_out || bias_hid == bias_out)
        return 0;
    // 先清空四个指针，保证尺寸检查失败时不会留下无效地址
    *weight_in = NULL;
    *weight_mid = NULL;
    *bias_hid = NULL;
    *bias_out = NULL;
    // 各层神经元个数必须为正，两个权重矩阵的元素个数不能超出整数范围
    if(size_in <= 0 || size_hid <= 0 || size_out <= 0 ||
            size_in > INT_MAX / size_hid || size_out > INT_MAX / size_hid)
        return 0;
    int input_count = size_in * size_hid;
    int output_count = size_hid * size_out;
    // 申请内存前检查元素个数乘以每个元素的字节数是否会溢出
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
    // 任一数组申请失败，就释放已经申请的内存并将指针清空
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
    // 两个权重矩阵分别取随机初值，偏置保留为零
    init_weight(*weight_in, input_count);
    init_weight(*weight_mid, output_count);
    return 1;
}

// 矩阵按行存放，每一行与输入向量的内积对应一个神经元的加权和
void matrix_vector_multiply(
    double *A, int m, int n,
    double *x, double *y)
{
    for(int i = 0; i < m; i++)
    {
        y[i] = 0.0;
        // 行号乘以列数得到本行起点，再加列号找到对应权重
        for(int j = 0; j < n; j++)
            y[i] += A[i * n + j] * x[j];
    }
}

// 对一条样本做前向传播，保留中间结果供反向传播使用
void forward_pass(
    double *in, int size_in,
    double *hid, double *hid_stim, int size_hid,
    double *out0, double *out, int size_out,
    double *weight_in, double *weight_mid,
    double *bias_hid, double *bias_out)
/*两个权重矩阵都按行存放，每一行对应接收信号的一个神经元。
第一组的行数为隐藏层大小，列数为输入层大小。
第二组的行数为输出层大小，列数为隐藏层大小。*/
{
    // 每个隐藏层神经元各取一行权重，与输入像素相乘后求和
    matrix_vector_multiply(weight_in, size_hid, size_in, in, hid);
    // 在加权和上加上各神经元自己的偏置
    for(int i = 0; i < size_hid; i++)
        hid[i] += bias_hid[i];
    // 单独保存激活后的值，反向传播时用它计算双曲正切函数的导数
    apply_hidden_activation(hid, hid_stim, size_hid);
    // 将隐藏层的激活值作为输出层的输入
    matrix_vector_multiply(weight_mid, size_out, size_hid, hid_stim, out0);
    // 加上输出层偏置，得到各类别归一化前的得分
    for(int i = 0; i < size_out; i++)
        out0[i] += bias_out[i];
    // 将得分转换为概率，同时保留原始得分供交叉熵计算使用
    softmax(out0, out, size_out);
}
/*——————————————反向传播部分——————————————*/
// 反向传播只计算当前样本的梯度，何时更新参数由训练函数决定
// 沿连接权重把下一层的误差信号传回当前层
void calculate_hidden_delta(
    double *weight_next,    // 当前层到下一层的权重，每行对应下一层的一个神经元
    double *delta_next,     // 下一层的误差信号
    double *stim_curr,      // 当前层激活后的值
    double *delta_curr,     // 存放当前层的误差信号
    int size_curr, int size_next)
{
    // 按输出节点顺序累加，内层连续读取同一行，保持各项相加顺序。
    for(int i = 0; i < size_curr; i++) delta_curr[i] = 0.0;
    for(int j = 0; j < size_next; j++)
        for(int i = 0; i < size_curr; i++)
            delta_curr[i] += weight_next[j * size_curr + i] * delta_next[j];
    for(int i = 0; i < size_curr; i++)
        delta_curr[i] *= 1.0 - stim_curr[i] * stim_curr[i];
}

// 根据同一次前向传播的结果，分别计算两层的权重梯度和偏置梯度
void backpropagate(
    double *label, double *out, double *in, double *hid_stim,
    double *weight_mid,
    double *delta_out, double *delta_hid,
    double *grad_mid, double *grad_in, double *grad_bias_hid, double *grad_bias_out,
    int size_out, int size_hid, int size_in)
{
    // 指数归一化与交叉熵配合使用时，输出层的误差信号等于预测概率减去真实标签
    for(int i = 0; i < size_out; i++)
        delta_out[i] = out[i] - label[i];
    // 输出层的权重梯度等于该类别的误差信号乘以相连的隐藏层激活值
    for(int i = 0; i < size_out; i++)
        for(int j = 0; j < size_hid; j++)
            grad_mid[i * size_hid + j] = delta_out[i] * hid_stim[j];
    // 输出层每个偏置的梯度就是对应类别的误差信号
    for(int i = 0; i < size_out; i++)
        grad_bias_out[i] = delta_out[i];
    // 使用更新前的权重，将输出层误差传回隐藏层
    calculate_hidden_delta(weight_mid, delta_out, hid_stim, delta_hid, size_hid, size_out);
    // 隐藏层的权重梯度等于该神经元的误差信号乘以相连的输入像素值
    for(int i = 0; i < size_hid; i++)
        for(int j = 0; j < size_in; j++)
            grad_in[i * size_in + j] = delta_hid[i] * in[j];
    // 隐藏层每个偏置的梯度就是对应神经元的误差信号
    for(int i = 0; i < size_hid; i++)
        grad_bias_hid[i] = delta_hid[i];
}
// 沿梯度的反方向更新一组参数，权重和偏置都使用这个函数
void apply_gradient_update(
    double *weight, double *grad,
    int size, double learning_rate)    // 参数个数和本次更新使用的学习率
{
    for(int i = 0; i < size; i++)
        weight[i] -= learning_rate * grad[i];
}
