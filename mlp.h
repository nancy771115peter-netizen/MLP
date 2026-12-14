/*本文件声明网络初始化、前向传播、损失计算和反向传播所用的函数。*/
#ifndef MLP_H
#define MLP_H

// 用数组的总字节数除以单个元素的字节数，只适用于数组，不能用于指针
#define ARRAY_SIZE(a) (sizeof(a) / sizeof((a)[0]))

/*——————————————损失计算和数值检查——————————————*/
// 根据真实标签和各类别的预测概率计算交叉熵，跳过标签为零的项
double loss(double *label, int size, double *predict);

// 根据输出层归一化前的值和真实类别编号计算交叉熵
// 先减去最高分再求指数，避免溢出，类别越界或数值无效时返回非数值
double loss_from_logits(const double *logits, int size, int target);

// 数组非空且每个元素都是有限数时返回 1，否则返回 0
int finite_array(const double *values, int size);

/*——————————————网络初始化和前向传播——————————————*/
// 将权重随机初始化到区间 [-0.1, 0.1] 内，随机种子由调用者事先设置
void init_weight(double *weight, int size);

// 将输出层各类别的得分转换为预测概率，各类别的概率之和为 1
void softmax(double *z, double *out, int size);

// 对隐藏层各神经元的输入分别求双曲正切，得到激活后的值
void apply_hidden_activation(double *z, double *a, int size);

// 分别为两层权重和两层偏置申请内存，随机初始化权重，并将偏置清零
// 传入四个不同的指针变量的地址，各指针应事先置空
// 失败返回 0，成功返回 1，成功后由调用者分别释放这四个数组
int init_network(
    double **weight_in, double **weight_mid,
    double **bias_hid, double **bias_out,
    int size_in, int size_hid, int size_out);

// 矩阵按行存放，每一行与输入向量做内积，结果依次写入输出向量
// 输入向量的长度等于矩阵的列数，输出向量的长度等于矩阵的行数
void matrix_vector_multiply(
    double *A, int m, int n,
    double *x, double *y);

// 将一条样本从输入层传到隐藏层，再传到输出层
// 依次保存隐藏层激活前后的值、输出层归一化前的得分和各类别的预测概率
void forward_pass(
    double *in, int size_in,
    double *hid, double *hid_stim, int size_hid,
    double *out0, double *out, int size_out,
    double *weight_in, double *weight_mid,
    double *bias_hid, double *bias_out);

/*——————————————反向传播和参数更新——————————————*/
// 将下一层的误差信号按连接权重加权求和，再乘以当前层激活函数的导数
void calculate_hidden_delta(
    double *weight_next, double *delta_next,
    double *stim_curr, double *delta_curr,
    int size_curr, int size_next);

// 预测概率减去独热标签得到输出层误差信号，再用更新前的权重把误差传回隐藏层
// 分别写入两层权重和偏置的梯度，保留原来的参数值
void backpropagate(
    double *label, double *out, double *in, double *hid_stim,
    double *weight_mid,
    double *delta_out, double *delta_hid,
    double *grad_mid, double *grad_in, double *grad_bias_hid, double *grad_bias_out,
    int size_out, int size_hid, int size_in);

// 将每个参数减去学习率与相应梯度的乘积，直接更新原数组
void apply_gradient_update(
    double *weight, double *grad,
    int size, double learning_rate);

#endif
