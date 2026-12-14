/*本文件声明单隐藏层 MLP 的参数布局、初始化、前向传播和反向传播接口。*/
#ifndef MLP_H
#define MLP_H

#include <stddef.h>

#define ARRAY_SIZE(a) (sizeof(a) / sizeof((a)[0]))
#define MODEL_MAX_HIDDEN 2048  // 课程模型允许的最大隐藏层宽度

// 全部计算共用这一种布局。普通网络和梯度校验的小网络只在维度上有区别
typedef struct
{
    int inputs, hidden, outputs;  // 输入、隐藏和输出节点数
    double *storage;             // 四组参数共用的连续内存，只有此指针需要释放
    double *weight_in;           // W1 按 [输入像素][隐藏节点] 存放
    double *weight_mid;          // W2 按 [输出类别][隐藏节点] 存放
    double *bias_hid, *bias_out; // 两组偏置分别对应隐藏节点和输出类别
} Network;

/*——————————————参数管理——————————————*/
// 使用前将 Network 置零。按给定维度申请四组参数并清零，成功返回 1，失败返回 0
int network_create(Network *net, int inputs, int hidden, int outputs);
void network_release(Network *net);

// 只对刚创建的网络调用。权重默认均匀分布在 [-0.1, 0.1]，xavier 非零时按层宽调整
void init_weights(Network *net, int xavier);

// 取得已创建网络的参数总数。复制时要求目标已分配、维度一致且源参数全部有效
size_t parameter_count(const Network *net);
int network_copy(Network *dest, const Network *src);
int network_valid(const Network *net);

/*——————————————前向传播和反向传播——————————————*/
// x 为输入向量，a 和 out 分别接收隐藏层激活值和预测概率，长度为 hidden 和 outputs
// 返回真实类别 target 的交叉熵。类别越界或计算异常时返回 NAN
double forward_pass(const Network *net, const double *x, int target, double *a, double *out);

// 用同一次前向传播得到的 a 和 out 计算误差。out 原地改为输出层误差，dh 接收隐藏层误差
// 这里不改参数，调用者用误差和前一层的输出逐行计算梯度。成功返回 1，失败返回 0
int backpropagate(const Network *net, int target, const double *a, double *out, double *dh);

#endif
