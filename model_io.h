/*本文件声明模型文件的保存、读取和训练记录。*/
#ifndef MODEL_IO_H
#define MODEL_IO_H

#include "mlp.h"
#include <stddef.h>  // 提供表示缓冲区大小的无符号整数类型

#define MODEL_PATH_CAPACITY 4096    // 模型路径缓冲区的字节数，包含字符串结束符

/*——————————————模型参数和训练记录——————————————*/
// 随模型一起保存训练设置和最佳轮次的验证结果，便于比较不同实验
typedef struct {
    int best_epoch, max_epochs, patience;                        // 最佳轮次、最大训练轮数和等待轮数
    int seed, batch_size, training_samples, validation_samples;  // 随机种子、批量大小、训练样本数和验证样本数
    double learning_rate, min_delta, validation_loss;            // 学习率、最小改善量和最佳轮次的验证损失
    double momentum;                                             // 动量系数，读取第一版模型时为 0
} ModelMetadata;

/*——————————————模型文件的保存和读取——————————————*/
// 以下函数成功返回 1，失败返回 0。第一版保存逐样本或小批量 SGD 的模型，第二版还记录动量系数，但不保存各参数的速度
// 文件按固定顺序保存文本字段，浮点数写成十六进制，读写时使用程序默认的小数点格式
// 文件供识别和测试使用，未保存优化器和随机数生成器的状态，无法从中断处接着训练
// 先写临时文件，读回核对无误后才替换目标文件，替换成功仍不能保证断电后数据完整
// 如果同名临时文件已存在，直接返回失败，保留原文件和临时文件
int model_save(const char *path, const Network *model,
                const ModelMetadata *metadata);

// 调用前将 Network 置零，成功后由调用者用 network_release 释放。失败不交付部分结果
// 核对文件格式、网络结构、训练设置和全部参数，检查通过后再交给调用者
// 模型使用双曲正切激活函数，像素值除以 255，输出层按指数归一化计算类别概率
int model_load(const char *path, Network *model, ModelMetadata *metadata);

// 为本次训练单独创建目录，将最佳模型的保存路径写入缓冲区，容量按字节计算
// 父目录不存在时会创建它，但再上一级目录须已存在，已有的训练目录会保留
// 本项目在本机按代码页 936 传入中文路径，缓冲区长度须计入字符串结束符
int model_create_run(const char *parent, char *path, size_t capacity);

#endif
