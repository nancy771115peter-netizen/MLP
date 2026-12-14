/*本文件声明模型参数的备份、恢复和文件读写函数。*/
#ifndef MODEL_IO_H
#define MODEL_IO_H

#include <stddef.h>  // 提供表示缓冲区大小的无符号整数类型

#define MODEL_MAX_HIDDEN 2048       // 隐藏层允许的最多神经元个数
#define MODEL_PATH_CAPACITY 4096    // 模型路径缓冲区的字节数，包含字符串结束符

/*——————————————模型参数和训练记录——————————————*/
// 四组参数共用一块内存，使用前将结构体置零，不能直接复制结构体，以免重复释放
// 输入层到隐藏层的权重每行有 1024 个元素，每行对应一个隐藏层神经元
// 隐藏层到输出层的权重共 40 行，每行对应一个汉字类别，列数等于隐藏层神经元个数
typedef struct {
    int hidden;           // 隐藏层神经元个数
    double *storage;      // 存放四组参数的连续内存的起始地址
    double *weight_in, *weight_mid, *bias_hid, *bias_out;  // 依次指向两组权重、隐藏层偏置和输出层偏置
} ModelSnapshot;

// 随模型一起保存训练设置和最佳轮次的验证结果，便于比较不同实验
typedef struct {
    int best_epoch, max_epochs, patience;                        // 最佳轮次、最大训练轮数和等待轮数
    int seed, batch_size, training_samples, validation_samples;  // 随机种子、批量大小、训练样本数和验证样本数
    double learning_rate, min_delta, validation_loss;            // 学习率、最小改善量和最佳轮次的验证损失
    double momentum;                                             // 动量系数，读取第一版模型时为 0
} ModelMetadata;

/*——————————————模型的备份和恢复——————————————*/
// 以下有整型返回值的函数均在成功时返回 1，失败时返回 0
// 创建和读取模型时须传入已清零的空结构体，成功后由调用者负责释放
// 根据隐藏层大小为模型副本申请内存，网络权重由训练程序另行初始化
int model_snapshot_create(ModelSnapshot *model, int hidden);

// 释放四组参数共用的内存，将隐藏层大小和各指针清零
void model_snapshot_release(ModelSnapshot *model);

// 将当前网络的权重和偏置复制到模型副本中，后续训练不会改动已备份的数值
// 备份和恢复时，四个数组须互不重叠，长度分别与模型中对应的数组一致
int model_snapshot_capture(ModelSnapshot *model,
    const double *weight_in, const double *weight_mid,
    const double *bias_hid, const double *bias_out);

// 将备份的参数复制回网络，供测试使用
// 创建、备份、恢复或读取模型失败时，调用者原有的输出保持不变
int model_snapshot_restore(const ModelSnapshot *model,
    double *weight_in, double *weight_mid, double *bias_hid, double *bias_out);

/*——————————————模型文件的保存和读取——————————————*/
// 第一版保存普通随机梯度下降的模型，第二版还记录动量系数，但不保存各参数的速度
// 文件按固定顺序保存文本字段，浮点数写成十六进制，读写时使用程序默认的小数点格式
// 文件供识别和测试使用，未保存优化器和随机数生成器的状态，无法从中断处接着训练
// 先写临时文件，读回核对无误后才替换目标文件，替换成功仍不能保证断电后数据完整
// 如果同名临时文件已存在，直接返回失败，保留原文件和临时文件
int model_save(const char *path, const ModelSnapshot *model,
                const ModelMetadata *metadata);

// 核对文件格式、网络结构、训练设置和全部参数，检查通过后再交给调用者
// 模型使用双曲正切激活函数，像素值除以 255，输出层按指数归一化计算类别概率
int model_load(const char *path, ModelSnapshot *model, ModelMetadata *metadata);

// 为本次训练单独创建目录，将最佳模型的保存路径写入缓冲区，容量按字节计算
// 父目录不存在时会创建它，但再上一级目录须已存在，已有的训练目录会保留
// 本项目在本机按代码页 936 传入中文路径，缓冲区长度须计入字符串结束符
int model_create_run(const char *parent, char *path, size_t capacity);

#endif
