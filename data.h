#ifndef DATA_H
#define DATA_H

#include <stdio.h>
//数据集规格
#define DATA_PIXELS      1024   //每个汉字像素数
#define DATA_CSV_COLUMNS 1025
#define DATA_CLASSES       40   //类别数
#define DATA_PIXEL_MAX  255.0   //像素原始上限
#define DATA_LINE_MAX    8192   //单行 CSV 缓冲区大小
//返回码
#define DATA_EOF    0  //读到末尾
#define DATA_OK     1  //读取成功
#define DATA_ERR   (-1)   //读取错误（格式非法）

// 以二进制只读模式打开；解析器自行处理 CRLF/LF，避免 Ctrl+Z 提前结束。
FILE *open_data(const char *path);
void close_data(FILE *fp);
int read_sample(FILE *fp, int *label, double pixels[DATA_PIXELS]);

#endif //DATA_H
