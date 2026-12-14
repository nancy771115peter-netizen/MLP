/*本文件声明原始像素的训练与验证接口。样本只读入一次，各轮训练共用同一份缓存。*/
#ifndef PIXEL_H
#define PIXEL_H
#include "data.h"
#include <stdint.h>

/*——————————————训练期间保留的数据——————————————*/
// 一个 PixelRun 对应一次训练。下列指针指向的内存由 pixel_open 申请，pixel_close 统一释放。
typedef struct {
    // images 按文件顺序保存归一化原图，第 i 幅从 images + i * DATA_PIXELS 开始
    // transposed 按 [像素][隐藏节点] 存放第一层权重，便于一次处理一个像素
    // scratch 前半段存隐藏层激活值，后半段存隐藏层误差，两段各有 hidden 个元素
    // state 在小批量法中存梯度和，在动量法中存速度，逐样本 SGD 不需要这块空间
    double *images, *transposed, *scratch, *state;
    // labels[i] 是第 i 幅原图的类别。order 和 held_out 分别存训练、验证样本的下标
    // 每轮只打乱 order，原图、标签和验证样本的顺序始终保持不变
    int *labels, *order, *held_out;
    // 依次为隐藏节点数、训练样本数、验证样本数和每批最多容纳的样本数
    int hidden, n_train, n_val, batch;
    double momentum;  // 动量系数，取值范围为 [0, 1)，为 0 时不使用动量
    uint32_t order_rng, image_rng;  // 分别用于打乱样本和变换图像，互不影响
    uint64_t split_id;  // 按原顺序计算的划分标记摘要，便于核对各次实验的样本划分
} PixelRun;

/*——————————————读入和释放样本——————————————*/
// 从 path 读入 count 条样本。training 按文件顺序逐条标记，1 表示训练，0 表示验证
// 两组都必须有样本。seed 用于洗牌和图像变换，不改变调用者已经确定的划分
// batch 为 1 时可用逐样本 SGD 或动量法，batch 大于 1 时要求 momentum 为 0
// input_weights 按 [隐藏节点][像素] 排列。函数复制并转置权重，不接管调用者的数组
// 首次调用前将 *run 置零，重新打开前先调用 pixel_close。成功返回 1，失败返回 0
int pixel_open(PixelRun *run, const char *path, const unsigned char *training,
               int count, int hidden, int batch, double momentum, int seed,
               const double *input_weights);

// 释放缓存并清空结构体。run 应指向已初始化或已清零的结构体
void pixel_close(PixelRun *run);

/*——————————————单轮训练和验证——————————————*/
// 用全部训练样本训练一轮。shuffle 非零时先洗牌，为零时沿用当前顺序
// augmentation 为 0 时使用原图，取值越大变换幅度越大，最大为 2。rate 为本轮学习率
// 第一层权重以 run 内部的转置副本为准，轮末写回 w1。w2、b1、b2 在更新时直接修改
// 成功返回训练样本数，*loss 为各样本在本次更新前算出的交叉熵的平均值
// 失败返回 -1，不写 *loss。已执行的更新不会撤销，应停止训练并丢弃本次状态
int pixel_epoch(PixelRun *run, double *w1, double *w2, double *b1, double *b2,
                int shuffle, double augmentation, double rate, double *loss);

// 使用缓存的第一层权重和传入的其余参数，只对验证集原图做前向传播，不更新参数
// 成功返回验证样本数，*loss 为平均交叉熵，*accuracy 为正确样本所占的比例，范围为 0 到 1
// 失败返回 -1，两个输出值保持不变
int pixel_validate(PixelRun *run, double *w2, double *b1, double *b2,
                   double *loss, double *accuracy);
#endif
