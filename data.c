/*本文件按行读取汉字样本，检查类别编号和像素值，再将像素值归一化。*/
#include "data.h"
#include <stdlib.h>
#ifdef _WIN32
/* 每份 CSV 在本程序中仅由一个线程读取。 */
#define next_byte _fgetc_nolock
#else
#define next_byte fgetc
#endif
// 以只读方式打开数据文件，失败时返回空指针
FILE *open_data(const char *path)
{
    if(path == NULL)
        return NULL;
    // 用二进制方式读取，避免把行中的控制字符误当成文件末尾
    FILE *fp = fopen(path, "rb");
    if(fp == NULL)
        fprintf(stderr, "打开数据文件失败: %s\n", path);
    return fp;
}
/*——————————————样本解析和归一化——————————————*/
// 按十进制读取一个整数，字段为空或数值超出允许范围时返回 -1
static int parse_field(char **cursor, int max_value)
{
    char *p = *cursor;
    while(*p == ' ' || *p == '\t') ++p;
    int negative = *p == '-';
    if(negative || *p == '+') ++p;
    if(*p < '0' || *p > '9') return -1;
    int value = 0;
    do {
        // 每次乘 10 前 value 不超过 255，超出范围立即拒绝。
        value = 10 * value + (*p++ - '0');
        if(value > max_value) return -1;
    } while(*p >= '0' && *p <= '9');
    while(*p == ' ' || *p == '\t') ++p;
    *cursor = p;
    return negative && value ? -1 : value;
}

// 首列是类别编号，后面依次是 1024 个像素值
static int parse_line(char *line, int *label, double pixels[DATA_PIXELS])
{
    char *cursor = line;
    int lab = parse_field(&cursor, DATA_CLASSES - 1);
    if(lab < 0)
        return 0;
    // 暂存像素，整行校验通过后再写入输出，避免留下半条样本
    unsigned char values[DATA_PIXELS];
    for(int i = 0; i < DATA_PIXELS; i++)
    {
        // 每个像素前都应有一个逗号，缺少分隔符时整行作废
        if(*cursor != ',')
            return 0;
        cursor++;
        int value = parse_field(&cursor, (int)DATA_PIXEL_MAX);
        if(value < 0)
            return 0;
        values[i] = (unsigned char)value;
    }
    // 读取规定数量的像素后必须到达行尾，防止接受多余字段
    if(*cursor != '\0')
        return 0;
    // 整行检查通过后再除以 255，保留像素灰度之间的相对差异
    for(int i = 0; i < DATA_PIXELS; i++)
        pixels[i] = values[i] / DATA_PIXEL_MAX;
    *label = lab;
    return 1;
}
// 跳过空行，每次只读一条样本，分别报告读取成功、文件结束或数据错误
int read_sample(FILE *fp, int *label, double pixels[DATA_PIXELS])
{
    char line[DATA_LINE_MAX];
    if(fp == NULL || label == NULL || pixels == NULL)  // 文件指针和两个输出地址都不能为空
        return DATA_ERR;
    for(;;)
    {
        size_t length = 0;
        int malformed = 0;
        int ch;
        // 行内的空字符会截断字符串，过长的行也无法完整存入缓冲区
        // 遇到这两种情况仍读到行尾，让下次调用可以读取下一条样本
        while((ch = next_byte(fp)) != EOF && ch != '\n')
        {
            if(ch == '\0' || length == sizeof(line) - 1)
                malformed = 1;
            else if(!malformed)
                line[length++] = (char)ch;
        }
        // 区分读取出错和正常读到文件末尾，避免把损坏的数据当作完整样本
        if(malformed || (ch == EOF && ferror(fp)))
            return DATA_ERR;
        // 文件末尾没有换行符时，仍要解析已经读到的最后一行
        if(length == 0 && ch == EOF)
            return DATA_EOF;
        // 换行符已在读取时去掉，这里再去掉可能保留的回车符
        if(length > 0 && line[length - 1] == '\r')
            length--;
        if(length == 0)
            continue;
        line[length] = '\0';
        return parse_line(line, label, pixels) ? DATA_OK : DATA_ERR;
    }
}
// 关闭数据文件，打开失败时传入的空指针可直接跳过
void close_data(FILE *fp)
{
    if(fp != NULL)
        fclose(fp);
}

