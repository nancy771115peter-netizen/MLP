/*本文件规定汉字样本的格式、缓存和分层划分接口。*/
#ifndef DATA_H
#define DATA_H

#include <stdint.h>  // 提供划分摘要所用的无符号整数类型

// 每行先存放类别编号，再按顺序存放一幅汉字图像的像素值
#define DATA_PIXELS      1024    // 每幅图像有 32 行、32 列，共 1024 个像素
#define DATA_CLASSES       40    // 汉字类别编号从 0 到 39
#define DATA_PIXEL_MAX  255.0    // 归一化前的像素最大值
#define DATA_LINE_MAX    8192    // 一行数据的缓冲区大小，包含字符串结束符

// 一条记录同时保存标签和原图，打乱训练下标时两者始终对应
typedef struct
{
    int label;                   // 汉字类别编号
    double pixels[DATA_PIXELS];  // 按行存放，灰度值已除以 255
} Sample;

typedef struct
{
    Sample *rows;   // 按文件原序存放的样本，训练和验证共用同一份缓存
    int count;      // 实际读到的非空样本数
} Dataset;

typedef struct
{
    int *training, *validation;  // 两组互不重叠的样本下标，均从 0 开始
    int n_train, n_val;          // 训练和验证的样本数
    uint64_t split_id;           // 按原文件顺序对分组标记计算的摘要，用于复现实验
} DataSplit;

/*——————————————数据集的读取和划分——————————————*/
// 首次使用前将 Dataset 和 DataSplit 置零。成功返回 1，失败返回 0，不交付不完整的数据
// 按行检查类别、列数和灰度，跳过空行。文件为空或任一行格式错误时读取失败
int load_dataset(const char *path, Dataset *data);

// 按各类样本数分配验证名额，验证总数为样本总数除以 5 后向下取整
// 调用前用 srand 设置划分种子。划分后两组下标都按原文件顺序排列
int split_dataset(const Dataset *data, DataSplit *split);

// 释放对应结构体拥有的内存并清零。释放下标不会释放原图
void release_split(DataSplit *split);
void release_dataset(Dataset *data);

#endif
