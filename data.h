/*本文件规定每条汉字样本的格式，并声明数据文件的打开、读取和关闭函数。*/
#ifndef DATA_H
#define DATA_H

#include <stdio.h>  // 提供文件指针类型

// 每行先存放类别编号，再按顺序存放一幅汉字图像的像素值
#define DATA_PIXELS      1024    // 每幅图像有 32 行、32 列，共 1024 个像素
#define DATA_CSV_COLUMNS 1025    // 首列为类别编号，后面 1024 列为像素值
#define DATA_CLASSES       40    // 汉字类别编号从 0 到 39
#define DATA_PIXEL_MAX  255.0    // 归一化前的像素最大值
#define DATA_LINE_MAX    8192    // 一行数据的缓冲区大小，包含字符串结束符

// 每次读取样本时，根据返回值判断是否继续读取
#define DATA_EOF    0   // 已读到文件末尾，没有新的样本
#define DATA_OK     1   // 成功读入一条完整的样本
#define DATA_ERR   (-1)  // 参数有误、读取失败或样本格式不符合要求

// 以二进制只读方式打开文件，避免把数据中的控制字符误当成文件结尾
// 打开失败时返回空指针
FILE *open_data(const char *path);

// 关闭数据文件，传入空指针时直接返回
void close_data(FILE *fp);

// 跳过空行，只有整行通过检查才写入类别编号和像素数组，遇到错误时保留原值
// 每个像素值除以 255，得到 0 到 1 之间的数值
int read_sample(FILE *fp, int *label, double pixels[DATA_PIXELS]);

#endif
