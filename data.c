/*本文件读取并缓存原始像素，按类别分层划分训练集和验证集。*/
#include "data.h"
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { DATA_ERR = -1, DATA_EOF = 0, DATA_OK = 1 };

#ifdef _WIN32
/* 每份 CSV 在本程序中仅由一个线程读取。 */
#define next_byte _fgetc_nolock
#else
#define next_byte fgetc
#endif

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
static int parse_line(char *line, Sample *sample)
{
    char *cursor = line;
    int lab = parse_field(&cursor, DATA_CLASSES - 1);
    if(lab < 0)
        return 0;
    // sample 是读取时的临时记录，只有整行合法才会加入缓存
    for(int i = 0; i < DATA_PIXELS; i++)
    {
        // 每个像素前都应有一个逗号，缺少分隔符时整行作废
        if(*cursor != ',')
            return 0;
        cursor++;
        int value = parse_field(&cursor, (int)DATA_PIXEL_MAX);
        if(value < 0)
            return 0;
        sample->pixels[i] = value / DATA_PIXEL_MAX;
    }
    // 读取规定数量的像素后必须到达行尾，防止接受多余字段
    if(*cursor != '\0')
        return 0;
    sample->label = lab;
    return 1;
}

// 跳过空行，每次只读一条样本，分别报告读取成功、文件结束或数据错误
static int read_sample(FILE *fp, Sample *sample)
{
    char line[DATA_LINE_MAX];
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
        return parse_line(line, sample) ? DATA_OK : DATA_ERR;
    }
}

/*——————————————一次读入并缓存数据——————————————*/
void release_dataset(Dataset *data)
{
    free(data->rows);
    *data = (Dataset){0};
}

// 只读一遍 CSV。事先不知道样本总数，缓存满时按原容量的一半扩充
int load_dataset(const char *path, Dataset *data)
{
    if(!path || !data || data->rows) return 0;
    FILE *fp = fopen(path, "rb");
    if(!fp)
    {
        fprintf(stderr, "Could not open dataset: %s\n", path);
        return 0;
    }
    Dataset result = {0};
    Sample sample;
    size_t capacity = 0;
    int status;
    while((status = read_sample(fp, &sample)) == DATA_OK)
    {
        if(result.count == INT_MAX) break;
        if((size_t)result.count == capacity)
        {
            size_t next = capacity ? capacity + capacity / 2 : 64;
            if(next > SIZE_MAX / sizeof(Sample)) break;
            Sample *rows = realloc(result.rows, next * sizeof(Sample));
            if(!rows) break;
            result.rows = rows;
            capacity = next;
        }
        result.rows[result.count++] = sample;
    }
    int closed = fclose(fp) == 0;
    if(!closed || status != DATA_EOF || result.count == 0)
    {
        fprintf(stderr, "Could not load %s after %d samples.\n", path, result.count);
        release_dataset(&result);
        return 0;
    }
    *data = result;
    return 1;
}

/*——————————————分层抽样——————————————*/
// 从 0 到给定上限减 1 的整数中等概率抽取一个下标
static int random_below(int bound)
{
    uintmax_t value, range;
    // 把每次产生的随机数看作一位，用一次能产生的不同数值个数作为进制的基数
    uintmax_t base = (uintmax_t)RAND_MAX + 1;
    do
    {
        value = 0;
        range = 1;
        do
        {
            // 一次取值的范围不够时，再拼入一位随机数
            value = value * base + (uintmax_t)rand();
            range *= base;
        }
        while(range < (uintmax_t)bound);
        // 只保留长度为给定上限整数倍的取值区间，使每个余数对应的取值个数相同
    }
    while(value >= range - range % (uintmax_t)bound);
    return (int)(value % (uintmax_t)bound);
}

// 先按类别计算名额，再从每类样本中随机抽取对应的数量
int split_dataset(const Dataset *data, DataSplit *split)
{
    if(!data || !data->rows || data->count < 5 || !split ||
       split->training || split->validation) return 0;
    int samples = data->count;
    if((size_t)samples > SIZE_MAX / sizeof(int)) return 0;
    int counts[DATA_CLASSES] = {0};
    for(int i = 0; i < samples; i++)
    {
        int label = data->rows[i].label;
        if((unsigned)label >= DATA_CLASSES) return 0;
        counts[label]++;
    }
    // 记录每类分到的验证名额和除以 5 后的余数
    int quotas[DATA_CLASSES], remainders[DATA_CLASSES];
    // 各类样本编号分段存放，分别记录每段的起点和下一个写入位置
    int offsets[DATA_CLASSES + 1] = {0}, cursor[DATA_CLASSES];
    // 验证集总数取原训练集样本数的五分之一，舍去小数部分
    int wanted = samples / 5, allocated = 0;
    // 每类先取五分之一作为验证样本，余下的名额再统一分配
    for(int c = 0; c < DATA_CLASSES; c++)
    {
        quotas[c] = counts[c] / 5;
        remainders[c] = counts[c] % 5;
        allocated += quotas[c];
        // 把这一类的样本数加到起点上，就得到下一类的起点
        offsets[c + 1] = offsets[c] + counts[c];
        cursor[c] = offsets[c];
    }
    // 各类分别取整后，按余数从大到小补足验证集总数
    while(allocated < wanted)
    {
        int best = -1;
        // 每类至少留一条训练样本，余数相同时优先选编号较小的类别
        for(int c = 0; c < DATA_CLASSES; c++)
            if(remainders[c] >= 0 && quotas[c] + 1 < counts[c] &&
                    (best < 0 || remainders[c] > remainders[best])) best = c;
        // 没有符合条件的类别时，无法再补足验证名额
        if(best < 0) return 0;
        quotas[best]++;
        // 余数改为负数，避免同一类别重复获得额外名额
        remainders[best] = -1;
        allocated++;
    }

    // indices 暂时按类别分段。每个样本只需一个标记，选作验证样本时置零
    int *indices = malloc((size_t)samples * sizeof(int));
    unsigned char *training = malloc((size_t)samples);
    DataSplit result = {0};
    result.training = malloc((size_t)(samples - wanted) * sizeof(int));
    result.validation = malloc((size_t)wanted * sizeof(int));
    if(!indices || !training || !result.training || !result.validation)
    {
        free(indices);
        free(training);
        release_split(&result);
        return 0;
    }
    for(int i = 0; i < samples; i++)
        indices[cursor[data->rows[i].label]++] = i;
    memset(training, 1, (size_t)samples);
    for(int c = 0; c < DATA_CLASSES; c++)
    {
        // 从后往前打乱同一类的样本编号，每次从尚未固定的编号中随机抽一个放到当前位置
        for(int j = counts[c] - 1; j > 0; j--)
        {
            int a = offsets[c] + j;
            int b = offsets[c] + random_below(j + 1);
            int temporary = indices[a];
            indices[a] = indices[b];
            indices[b] = temporary;
        }
        for(int j = 0; j < quotas[c]; j++)
            training[indices[offsets[c] + j]] = 0;
    }
    // 扫描原文件下标生成两张表。FNV-1a 摘要只反映划分，训练时洗牌不改变它
    result.split_id = UINT64_C(14695981039346656037);
    for(int i = 0; i < samples; i++)
    {
        if(training[i]) result.training[result.n_train++] = i;
        else result.validation[result.n_val++] = i;
        result.split_id = (result.split_id ^ training[i]) * UINT64_C(1099511628211);
    }
    free(indices);
    free(training);
    *split = result;
    return 1;
}

void release_split(DataSplit *split)
{
    free(split->training);
    free(split->validation);
    *split = (DataSplit){0};
}
