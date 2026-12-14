/*本文件负责备份和恢复网络参数，读写模型文件，并为每次训练创建保存目录。*/
/*——————————————文件操作所需的系统接口——————————————*/
// 在使用可移植系统接口时，先指定接口版本，让系统头文件声明文件描述符转文件流等函数
// 数值 200809 表示采用 2008 年版标准，末尾的字母表示长整型常量
#ifndef _WIN32
#define _POSIX_C_SOURCE 200809L
#endif
#include "model_io.h"  // 模型备份、文件读写和保存路径的声明
#include "data.h"      // 计算参数个数所需的像素数和类别数
#include <errno.h>     // 区分目录已存在、数值越界等错误
#include <fcntl.h>     // 设置文件创建方式，防止覆盖已有的临时文件
#include <inttypes.h>  // 转换整数字段并按对应格式输出时间值
#include <limits.h>    // 检查整数是否超过可表示的范围
#include <math.h>      // 检查权重、偏置和损失是否为有限数
#include <stdio.h>     // 读写模型文件，格式化目录名和文件名
#include <stdlib.h>    // 申请和释放内存，将文本转换成数值
#include <string.h>    // 比较字段名，复制并逐字节核对模型参数
#include <sys/stat.h>  // 检查已有路径是否为目录，指定文件访问权限
#include <time.h>      // 用当前时间生成本次训练的目录名
// 创建目录、取得进程编号和替换文件所用的函数因操作系统而异
#ifdef _WIN32
#include <direct.h>    // 创建目录
#include <io.h>        // 打开和关闭文件，将文件描述符转换成文件流
#include <process.h>   // 取得当前进程编号
#include <windows.h>   // 用校验通过的临时文件替换原模型文件
#else
#include <unistd.h>    // 取得进程编号并关闭文件描述符
#endif

/*——————————————模型参数检查——————————————*/
// 计算两层权重和两层偏置的总个数
static size_t parameter_count(int hidden)
{
    return (size_t)DATA_PIXELS * (size_t)hidden +
           (size_t)DATA_CLASSES * (size_t)hidden + (size_t)hidden + DATA_CLASSES;
}

// 检查模型是否为空，防止重复申请内存时丢失原来的地址
static int empty_model(const ModelSnapshot *model)
{
    return model != NULL && model->hidden == 0 && model->storage == NULL &&
           model->weight_in == NULL && model->weight_mid == NULL &&
           model->bias_hid == NULL && model->bias_out == NULL;
}

// 检查隐藏层大小以及四组参数在连续内存中的起始位置
static int valid_shape(const ModelSnapshot *model)
{
    return model != NULL && model->hidden > 0 && model->hidden <= MODEL_MAX_HIDDEN &&
           model->storage != NULL && model->weight_in == model->storage &&
           model->weight_mid == model->weight_in + (size_t)DATA_PIXELS * (size_t)model->hidden &&
           model->bias_hid == model->weight_mid + (size_t)DATA_CLASSES * (size_t)model->hidden &&
           model->bias_out == model->bias_hid + model->hidden;
}

// 逐个检查参数，遇到无穷大或非数值就返回失败
static int finite_values(const double *values, size_t count)
{
    if(values == NULL) return 0;
    for(size_t i = 0; i < count; i++)
        if(!isfinite(values[i])) return 0;
    return 1;
}

// 先检查各数组的位置，再检查整块内存里的参数值
static int valid_model(const ModelSnapshot *model)
{
    return valid_shape(model) && finite_values(model->storage, parameter_count(model->hidden));
}

// 检查训练配置、最佳轮次、样本数和验证损失是否在允许范围内
static int valid_metadata(const ModelMetadata *meta)
{
    return meta != NULL && meta->max_epochs > 0 && meta->max_epochs <= 10000 &&
           meta->best_epoch > 0 && meta->best_epoch <= meta->max_epochs &&
           meta->patience >= 0 && meta->patience <= 10000 && meta->seed == 42 &&
           meta->batch_size == 1 && meta->training_samples > 0 && meta->validation_samples > 0 &&
           isfinite(meta->momentum) && meta->momentum >= 0.0 && meta->momentum < 1.0 &&
           isfinite(meta->learning_rate) && meta->learning_rate > 0.0 &&
           isfinite(meta->min_delta) && meta->min_delta >= 0.0 &&
           isfinite(meta->validation_loss) && meta->validation_loss >= 0.0;
}

/*——————————————模型的备份和恢复——————————————*/
// 根据隐藏层大小为模型副本申请内存
int model_snapshot_create(ModelSnapshot *model, int hidden)
{
    if(!empty_model(model) || hidden <= 0 || hidden > MODEL_MAX_HIDDEN) return 0;
    // 先检查参数总数，防止换算成字节数时溢出
    size_t count = parameter_count(hidden);
    if(count > SIZE_MAX / sizeof(double)) return 0;
    ModelSnapshot result = {0};
    result.storage = calloc(count, sizeof(double));
    if(result.storage == NULL) return 0;
    result.hidden = hidden;
    // 依次存放输入层到隐藏层的权重、隐藏层到输出层的权重和两层偏置
    result.weight_in = result.storage;
    result.weight_mid = result.weight_in + (size_t)DATA_PIXELS * (size_t)hidden;
    result.bias_hid = result.weight_mid + (size_t)DATA_CLASSES * (size_t)hidden;
    result.bias_out = result.bias_hid + hidden;
    *model = result;
    return 1;
}

// 四组参数共用一块内存，释放后把各个指针和隐藏层大小清零
void model_snapshot_release(ModelSnapshot *model)
{
    if(model == NULL) return;
    free(model->storage);
    memset(model, 0, sizeof(*model));
}

// 把当前网络的权重和偏置备份到模型中
int model_snapshot_capture(ModelSnapshot *model,
    const double *weight_in, const double *weight_mid,
    const double *bias_hid, const double *bias_out)
{
    if(!valid_shape(model)) return 0;
    size_t in_count = (size_t)DATA_PIXELS * (size_t)model->hidden;
    size_t mid_count = (size_t)DATA_CLASSES * (size_t)model->hidden;
    // 先检查四组参数，避免复制到一半才发现错误，破坏原有备份
    if(!finite_values(weight_in, in_count) || !finite_values(weight_mid, mid_count) ||
       !finite_values(bias_hid, (size_t)model->hidden) || !finite_values(bias_out, DATA_CLASSES))
        return 0;
    // 复制数组中的数值，后续训练修改权重时就不会影响备份
    memcpy(model->weight_in, weight_in, in_count * sizeof(double));
    memcpy(model->weight_mid, weight_mid, mid_count * sizeof(double));
    memcpy(model->bias_hid, bias_hid, (size_t)model->hidden * sizeof(double));
    memcpy(model->bias_out, bias_out, DATA_CLASSES * sizeof(double));
    return 1;
}

// 用备份的权重和偏置恢复网络，供训练结束后测试
int model_snapshot_restore(const ModelSnapshot *model,
    double *weight_in, double *weight_mid, double *bias_hid, double *bias_out)
{
    // 先确认备份有效且四个输出指针都非空，接收数组的长度由调用者保证
    if(!valid_model(model) || weight_in == NULL || weight_mid == NULL ||
       bias_hid == NULL || bias_out == NULL) return 0;
    memcpy(weight_in, model->weight_in, (size_t)DATA_PIXELS * (size_t)model->hidden * sizeof(double));
    memcpy(weight_mid, model->weight_mid, (size_t)DATA_CLASSES * (size_t)model->hidden * sizeof(double));
    memcpy(bias_hid, model->bias_hid, (size_t)model->hidden * sizeof(double));
    memcpy(bias_out, model->bias_out, DATA_CLASSES * sizeof(double));
    return 1;
}

/*——————————————读取模型文件——————————————*/
// 每次读取一个字段，成功返回 1，读到文件末尾返回 0，出错返回 -1
static int token(FILE *fp, char text[128])
{
    int ch;
    // 跳过字段前的空格、制表符和换行符
    do { ch = fgetc(fp); } while(ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n');
    if(ch == EOF) return ferror(fp) ? -1 : 0;
    size_t length = 0;
    do
    {
        // 只接受可打印的非空白字符，数组末尾留一个位置存字符串结束符
        if(ch < 33 || ch > 126 || length == 127) return -1;
        text[length++] = (char)ch;
        ch = fgetc(fp);
    } while(ch != EOF && ch != ' ' && ch != '\t' && ch != '\r' && ch != '\n');
    if(ferror(fp)) return -1;
    text[length] = '\0';
    return 1;
}

// 核对下一个字段的内容，防止字段错位或缺失
static int expect(FILE *fp, const char *value)
{
    char text[128];
    return token(fp, text) == 1 && strcmp(text, value) == 0;
}

// 读取非负整数，用来表示层的大小、轮次和样本数等
static int read_integer(FILE *fp, int *value)
{
    char text[128];
    if(token(fp, text) != 1) return 0;
    // 只允许十进制数字，提前排除负号、小数点等字符
    for(size_t i = 0; text[i] != '\0'; i++)
        if(text[i] < '0' || text[i] > '9') return 0;
    // 转换前清除上一次的错误标志，转换后再检查是否超出整数范围
    errno = 0;
    char *end;
    unsigned long parsed = strtoul(text, &end, 10);
    if(errno == ERANGE || *end != '\0' || parsed > INT_MAX) return 0;
    *value = (int)parsed;
    return 1;
}

// 读取浮点数，整个字段都要能转换成有限数值
static int read_double(FILE *fp, double *value)
{
    char text[128], *end;
    if(token(fp, text) != 1) return 0;
    errno = 0;
    double parsed = strtod(text, &end);
    // 很小的非零数仍可保留，数值下溢成零时则判为读取失败
    if(end == text || *end != '\0' || !isfinite(parsed) ||
       (errno == ERANGE && parsed == 0.0)) return 0;
    *value = parsed;
    return 1;
}

// 先核对字段名，再读取对应的整数
static int integer_field(FILE *fp, const char *name, int *value)
{
    return expect(fp, name) && read_integer(fp, value);
}

// 先核对字段名，再读取对应的浮点数
static int double_field(FILE *fp, const char *name, double *value)
{
    return expect(fp, name) && read_double(fp, value);
}

// 从文件中读回模型参数和训练记录
int model_load(const char *path, ModelSnapshot *model, ModelMetadata *metadata)
{
    if(path == NULL || !empty_model(model) || metadata == NULL) return 0;
    FILE *fp = fopen(path, "rb");
    if(fp == NULL) return 0;
    // 先把读到的内容放在临时变量中，全部检查通过后再交给调用者
    ModelSnapshot result = {0};
    ModelMetadata meta = {0};
    int input = 0, hidden = 0, output = 0, count = 0;
    // 核对模型版本和网络结构，两种优化方法对应不同的文件版本
    int version = 0;
    int valid = expect(fp, "MLP_MODEL") && read_integer(fp, &version) &&
        (version == 1 || version == 2) &&
        expect(fp, "architecture") && read_integer(fp, &input) &&
        read_integer(fp, &hidden) && read_integer(fp, &output) &&
        input == DATA_PIXELS && output == DATA_CLASSES &&
        hidden > 0 && hidden <= MODEL_MAX_HIDDEN &&
        expect(fp, "activation") && expect(fp, "tanh") && expect(fp, "softmax") &&
        expect(fp, "preprocess") && expect(fp, "pixel_div_255") &&
        expect(fp, "loss") && expect(fp, "logits_lse_v1") &&
        // 第一版保存逐样本梯度下降模型，第二版还要读入动量系数
        expect(fp, "optimizer") &&
        ((version == 1 && expect(fp, "sgd")) ||
         (version == 2 && expect(fp, "momentum") &&
          double_field(fp, "momentum", &meta.momentum) && meta.momentum > 0.0)) &&
        // 按保存顺序读取训练配置、最佳轮次和验证结果
        integer_field(fp, "seed", &meta.seed) &&
        integer_field(fp, "batch_size", &meta.batch_size) &&
        integer_field(fp, "max_epochs", &meta.max_epochs) &&
        integer_field(fp, "patience", &meta.patience) &&
        double_field(fp, "learning_rate", &meta.learning_rate) &&
        double_field(fp, "min_delta", &meta.min_delta) &&
        integer_field(fp, "best_epoch", &meta.best_epoch) &&
        double_field(fp, "validation_loss", &meta.validation_loss) &&
        integer_field(fp, "training_samples", &meta.training_samples) &&
        integer_field(fp, "validation_samples", &meta.validation_samples) &&
        // 核对文件记录的参数个数与网络结构是否一致，再申请内存
        valid_metadata(&meta) && integer_field(fp, "parameters", &count) &&
        (size_t)count == parameter_count(hidden) && model_snapshot_create(&result, hidden);
    // 按照备份时的排列顺序，逐个读入两层的权重和偏置
    if(valid)
        for(size_t i = 0; i < parameter_count(hidden); i++)
            if(!read_double(fp, &result.storage[i])) { valid = 0; break; }
    // 读完参数后必须有结束标记，标记后只允许出现空白字符
    char extra[128];
    valid = valid && expect(fp, "end") && token(fp, extra) == 0;
    if(fclose(fp) != 0) valid = 0;
    // 文件不完整或内容有误时，释放本次读取申请的内存
    if(!valid)
    {
        model_snapshot_release(&result);
        errno = EINVAL;
        return 0;
    }
    // 读取成功，将整块参数内存和训练记录交给调用者
    *model = result;
    *metadata = meta;
    return 1;
}

/*——————————————保存模型文件——————————————*/
// 只新建临时文件，若同名文件已存在则退出，避免覆盖已有内容
static FILE *open_exclusive(const char *path)
{
// 创建文件后将文件描述符转成文件流，转换失败就关闭并删除刚建的文件
#ifdef _WIN32
    int fd = _open(path, _O_WRONLY | _O_CREAT | _O_EXCL | _O_BINARY, _S_IREAD | _S_IWRITE);
    if(fd < 0) return NULL;
    FILE *fp = _fdopen(fd, "wb");
    if(fp == NULL) { _close(fd); remove(path); }
#else
    int fd = open(path, O_WRONLY | O_CREAT | O_EXCL, 0600);
    if(fd < 0) return NULL;
    FILE *fp = fdopen(fd, "wb");
    if(fp == NULL) { close(fd); remove(path); }
#endif
    return fp;
}

// 逐项比较写入前和读回后的训练配置及验证结果
static int same_metadata(const ModelMetadata *a, const ModelMetadata *b)
{
    return a->best_epoch == b->best_epoch && a->max_epochs == b->max_epochs &&
        a->patience == b->patience && a->seed == b->seed && a->batch_size == b->batch_size &&
        a->training_samples == b->training_samples && a->validation_samples == b->validation_samples &&
        a->learning_rate == b->learning_rate && a->min_delta == b->min_delta &&
        a->validation_loss == b->validation_loss && a->momentum == b->momentum;
}

// 把模型写入临时文件，读回核对无误后再替换原模型
int model_save(const char *path, const ModelSnapshot *model, const ModelMetadata *meta)
{
    if(path == NULL || *path == '\0' || !valid_model(model) || !valid_metadata(meta)) return 0;
    // 在原文件名后加上临时后缀，检查路径是否被截断
    char temporary[MODEL_PATH_CAPACITY];
    int length = snprintf(temporary, sizeof(temporary), "%s.tmp", path);
    if(length < 0 || (size_t)length >= sizeof(temporary)) return 0;
    FILE *fp = open_exclusive(temporary);
    if(fp == NULL) return 0;
    // 使用动量法时写入第二版格式，逐样本梯度下降仍沿用第一版
    int uses_momentum = meta->momentum > 0.0;
    int valid = fprintf(fp,
        "MLP_MODEL %d\narchitecture %d %d %d\nactivation tanh softmax\n"
        "preprocess pixel_div_255\nloss logits_lse_v1\noptimizer %s\n",
        uses_momentum ? 2 : 1, DATA_PIXELS, model->hidden, DATA_CLASSES,
        uses_momentum ? "momentum" : "sgd") >= 0;
    // 动量系数单独写入，训练结束时的速度不参与模型预测
    if(valid && uses_momentum) valid = fprintf(fp, "momentum %a\n", meta->momentum) >= 0;
    // 写入训练配置和验证结果，浮点数用十六进制保存以便精确读回
    valid = valid && fprintf(fp,
        "seed %d\nbatch_size %d\nmax_epochs %d\npatience %d\n"
        "learning_rate %a\nmin_delta %a\nbest_epoch %d\nvalidation_loss %a\n"
        "training_samples %d\nvalidation_samples %d\nparameters %zu\n",
        meta->seed, meta->batch_size,
        meta->max_epochs, meta->patience, meta->learning_rate, meta->min_delta,
        meta->best_epoch, meta->validation_loss, meta->training_samples,
        meta->validation_samples, parameter_count(model->hidden)) >= 0;
    // 按两组权重、两组偏置的顺序逐个写入参数，最后写入结束标记
    for(size_t i = 0; valid && i < parameter_count(model->hidden); i++)
        valid = fprintf(fp, "%a\n", model->storage[i]) >= 0;
    if(valid) valid = fputs("end\n", fp) != EOF;
    // 有些写入错误要等到刷新缓冲区或关闭文件时才能发现
    if(fflush(fp) != 0) valid = 0;
    if(fclose(fp) != 0) valid = 0;

    // 重新打开临时文件，核对隐藏层大小、训练记录和每个参数的原始字节
    ModelSnapshot verified = {0};
    ModelMetadata verified_meta = {0};
    if(valid)
        valid = model_load(temporary, &verified, &verified_meta) &&
                verified.hidden == model->hidden && same_metadata(meta, &verified_meta) &&
                memcmp(model->storage, verified.storage,
                       parameter_count(model->hidden) * sizeof(double)) == 0;
    // 释放读回校验用的模型副本
    model_snapshot_release(&verified);
    // 只有写入和读回检查都成功，才用临时文件替换原模型
    if(valid)
    {
#ifdef _WIN32
        valid = MoveFileExA(temporary, path, MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH) != 0;
#else
        valid = rename(temporary, path) == 0;
#endif
    }
    // 保存失败时只清理本次创建的临时文件
    if(!valid) remove(temporary);
    return valid;
}

/*——————————————创建模型保存目录——————————————*/
// 根据操作系统调用相应的建目录函数
static int make_directory(const char *path)
{
#ifdef _WIN32
    return _mkdir(path);
#else
    return mkdir(path, 0700);
#endif
}

// 为本次训练单独创建目录，成功后将最佳模型的路径写入调用者提供的数组
int model_create_run(const char *parent, char *path, size_t capacity)
{
    // 预留子目录名和模型文件名所需的空间
    if(parent == NULL || *parent == '\0' || path == NULL ||
       strlen(parent) > MODEL_PATH_CAPACITY - 100) return 0;
    // 用当前时间和进程号区分同时启动的训练
    time_t now = time(NULL);
    if(now == (time_t)-1) return 0;
#ifdef _WIN32
    long process_id = (long)_getpid();
#else
    long process_id = (long)getpid();
#endif
    // 创建父目录失败时，只有同名路径已经存在且确实是目录才可继续
    if(make_directory(parent) != 0)
    {
        struct stat info;
        if(errno != EEXIST || stat(parent, &info) != 0 || !S_ISDIR(info.st_mode)) return 0;
    }
    // 同一秒内可能多次训练，目录重名时换一个序号再试
    for(int attempt = 0; attempt < 1000; attempt++)
    {
        char directory[MODEL_PATH_CAPACITY], candidate[MODEL_PATH_CAPACITY];
        int n = snprintf(directory, sizeof(directory), "%s/run-%" PRIdMAX "-%ld-%d",
                         parent, (intmax_t)now, process_id, attempt);
        if(n < 0 || (size_t)n >= sizeof(directory)) return 0;
        // 拼出最佳模型的路径，检查临时数组和接收路径的数组是否都放得下
        n = snprintf(candidate, sizeof(candidate), "%s/best.mlp", directory);
        if(n < 0 || (size_t)n >= sizeof(candidate) || (size_t)n >= capacity) return 0;
        // 创建目录成功后再写回路径，连同字符串结束符一起复制
        if(make_directory(directory) == 0)
        {
            memcpy(path, candidate, (size_t)n + 1);
            return 1;
        }
        // 只有同名路径已存在时才更换序号重试，其他错误直接返回失败
        if(errno != EEXIST) return 0;
    }
    return 0;
}
