/*本文件声明训练状态、逐样本更新、单轮训练和统一的模型评估接口。*/
#ifndef TRAIN_H
#define TRAIN_H

#include "data.h"
#include "mlp.h"

typedef struct
{
    Network *net;                // 借用调用者的网络，训练直接修改其中的参数
    Network state;               // 小批量法存梯度和，动量法存速度，普通 SGD 无须分配
    int batch_size, pending;     // 批量上限以及当前已累计的样本数
    double momentum;             // 动量系数，取值在 [0, 1) 内
    double *scratch;             // 依次存放隐藏层激活值、隐藏层误差和输出层概率或误差
    uint32_t order_rng, image_rng;  // 两组独立的随机数状态分别用于洗牌和图像变换
} Trainer;

/*——————————————训练和参数更新——————————————*/
// 调用前将 Trainer 置零。batch_size 大于 1 时使用小批量法，此时 momentum 必须为零
// 成功返回 1，失败返回 0。训练结束后释放临时数组和优化器状态，网络由调用者释放
int trainer_init(Trainer *trainer, Network *net, int batch_size, double momentum, int seed);
void trainer_release(Trainer *trainer);

// 完成一个样本的前向和反向传播，返回更新前的交叉熵，出错返回 NAN
// 逐样本法立即更新参数，小批量法累加梯度，达到批量上限时更新
double train_step(Trainer *trainer, const double *x, int target, double rate);

// 遍历训练下标，最后一批未满也按实际样本数更新。shuffle 非零时先打乱训练下标
// augmentation 取 0 到 2，零表示不增强。rate 为本轮学习率，loss 接收平均交叉熵
// 成功返回训练样本数，出错返回 -1。已执行的更新不会撤销，应停止本次训练
int train_epoch(Trainer *trainer, const Dataset *data, DataSplit *split,
                int shuffle, double augmentation, double rate, double *loss);

/*——————————————冻结参数后评估——————————————*/
// indices 给出 count 个验证样本的下标。传入 NULL 时要求 count 等于数据集大小，评估全部样本
// 只使用缓存原图，不洗牌、不增强、不改参数。成功返回评估样本数，准确率在 0 到 1 之间
// 出错返回 -1，不改写平均损失和准确率
int evaluate_dataset(const Network *net, const Dataset *data, const int *indices,
                     int count, double *loss, double *accuracy);

#endif
