/*本文件完成数据模块的实现,包括：
CSV打开、读取、解析、归一化
*/
#include "data.h"
#include <stdlib.h>
#include <string.h>
//打开CSV
FILE *open_data(const char *path)
{
    if(path == NULL)
        return NULL;
    /* Binary mode keeps embedded Ctrl+Z visible to the CSV validator on Windows. */
    FILE *fp = fopen(path, "rb");
    if(fp == NULL)
        fprintf(stderr, "打开数据文件失败: %s\n", path);
    return fp;
}
//CSV解析和归一化
// 用 strtol 检查字段是否包含整数并验证范围，避免把非法字符当成 0
static int parse_field(char **cursor, int max_value)
{
    char *start = *cursor + strspn(*cursor, " \t");
    if(*start != '+' && *start != '-' && (*start < '0' || *start > '9'))
        return -1;
    char *end;
    long value = strtol(start, &end, 10);
    if(end == start || value < 0 || value > max_value)
        return -1;
    *cursor = end + strspn(end, " \t");
    return (int)value;
}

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
        // 逐个检查分隔符，确保空字段会被识别为错误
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
    for(int i = 0; i < DATA_PIXELS; i++)
        pixels[i] = values[i] / DATA_PIXEL_MAX;
    *label = lab;
    return 1;
}
//读取一条样本
int read_sample(FILE *fp, int *label, double pixels[DATA_PIXELS])
{
    char line[DATA_LINE_MAX];
    if(fp == NULL || label == NULL || pixels == NULL)  //防止读空
        return DATA_ERR;
    for(;;)
    {
        size_t length = 0;
        int malformed = 0;
        int ch;
        // 内嵌的 '\0' 会截断字符串，超长行也无法完整保存
        // 遇到这两种情况仍读到行尾，让下次调用可以读取下一条样本
        while((ch = fgetc(fp)) != EOF && ch != '\n')
        {
            if(ch == '\0' || length == sizeof(line) - 1)
                malformed = 1;
            else if(!malformed)
                line[length++] = (char)ch;
        }
        if(malformed || (ch == EOF && ferror(fp)))
            return DATA_ERR;
        // 最后一行即使没有换行符，只要读到了内容就继续解析。
        if(length == 0 && ch == EOF)
            return DATA_EOF;
        // 去掉 CRLF 的回车，再判断是否为空行。
        if(length > 0 && line[length - 1] == '\r')
            length--;
        if(length == 0)
            continue;
        line[length] = '\0';
        return parse_line(line, label, pixels) ? DATA_OK : DATA_ERR;
    }
}
//关闭CSV
void close_data(FILE *fp)
{
    if(fp != NULL)
        fclose(fp);
}

