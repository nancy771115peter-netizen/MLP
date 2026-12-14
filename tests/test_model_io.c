/*用人工构造的参数检查模型备份、恢复和文件读写，不需要训练网络。*/
#include "../model_io.h"
#include <assert.h>
#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#include <windows.h>
#endif

// 每个隐藏层神经元有 1024 个输入权重、40 个输出权重和一个偏置，另有 40 个输出层偏置
static size_t count(const ModelSnapshot *m)
{
    return (size_t)1065 * (size_t)m->hidden + 40;
}

// 逐字节比较模型参数，连正零和负零的区别也能检查出来
static void equal(const ModelSnapshot *a, const ModelSnapshot *b)
{
    assert(a->hidden == b->hidden);
    assert(memcmp(a->storage, b->storage, count(a) * sizeof(double)) == 0);
}

// 按原始字节读入整个文件，末尾另加字符串结束符，方便查找和替换字段
static char *read_all(const char *path, size_t *size)
{
    FILE *fp = fopen(path, "rb");
    assert(fp && fseek(fp, 0, SEEK_END) == 0);
    long n = ftell(fp);
    assert(n >= 0 && fseek(fp, 0, SEEK_SET) == 0);
    *size = (size_t)n;
    char *data = malloc(*size + 1);
    assert(data && fread(data, 1, *size, fp) == *size && fclose(fp) == 0);
    data[*size] = '\0';
    return data;
}

// 按指定字节数写入，保留测试数据中故意插入的空字符
static void write_all(const char *path, const void *data, size_t size)
{
    FILE *fp = fopen(path, "wb");
    assert(fp && fwrite(data, 1, size, fp) == size && fclose(fp) == 0);
}

// 读取损坏的文件应当失败，模型仍为空，训练记录也应保持原样
static void rejects(const char *path)
{
    ModelSnapshot out = {0};
    ModelMetadata meta = {.best_epoch = 999};
    unsigned char before[sizeof(meta)];
    memcpy(before, &meta, sizeof(meta));
    assert(!model_load(path, &out, &meta));
    assert(out.storage == NULL && out.hidden == 0 && out.bias_out == NULL);
    assert(memcmp(before, &meta, sizeof(meta)) == 0);
}

// 只替换原文件中首次匹配的字段，用生成的异常文件检查读取函数
static void variant(const char *bad, const char *original, const char *old, const char *replacement)
{
    const char *where = strstr(original, old);
    assert(where);
    size_t prefix = (size_t)(where - original), rest = strlen(where + strlen(old));
    size_t size = prefix + strlen(replacement) + rest;
    char *changed = malloc(size + 1);
    assert(changed);
    memcpy(changed, original, prefix);
    memcpy(changed + prefix, replacement, strlen(replacement));
    memcpy(changed + prefix + strlen(replacement), where + strlen(old), rest);
    changed[size] = '\0';
    write_all(bad, changed, size);
    free(changed);
    rejects(bad);
}

int main(void)
{
    ModelSnapshot source = {0}, backup = {0}, restored = {0}, loaded = {0};
    // 检查隐藏层大小的边界，并阻止对已有内存的模型重复申请空间
    assert(!model_snapshot_create(&source, 0));
    assert(!model_snapshot_create(&source, MODEL_MAX_HIDDEN + 1));
    assert(model_snapshot_create(&source, 2));
    assert(!model_snapshot_create(&source, 2));
    assert(model_snapshot_create(&backup, 2) && model_snapshot_create(&restored, 2));
    for(size_t i = 0; i < count(&source); i++) source.storage[i] = (double)i / 16.0 - 50.0;
    // 加入负零、极小非零数和最大有限值，检查保存和读取能否保留这些特殊值
    source.storage[0] = -0.0;
    source.storage[1] = DBL_TRUE_MIN;
    source.storage[2] = -DBL_TRUE_MIN;
    source.storage[3] = DBL_MIN;
    source.storage[4] = DBL_MAX;
    source.storage[5] = -DBL_MAX;
    assert(model_snapshot_capture(&backup, source.weight_in, source.weight_mid,
                                   source.bias_hid, source.bias_out));
    // 修改原数组后备份应保持不变，再用备份恢复到另一个模型中
    source.weight_in[6] = 123.0;
    assert(backup.weight_in[6] != source.weight_in[6]);
    assert(model_snapshot_restore(&backup, restored.weight_in, restored.weight_mid,
                                   restored.bias_hid, restored.bias_out));
    equal(&backup, &restored);
    // 故意破坏最后一个偏置，检查备份或恢复失败时是否改动了其他参数
    source.bias_out[39] = NAN;
    assert(!model_snapshot_capture(&backup, source.weight_in, source.weight_mid,
                                    source.bias_hid, source.bias_out));
    equal(&backup, &restored);
    assert(!model_snapshot_restore(&source, restored.weight_in, restored.weight_mid,
                                    restored.bias_hid, restored.bias_out));
    equal(&backup, &restored);
    source.bias_out[39] = 0.0;

    // 连续创建两个训练目录，检查路径是否不同，以及缓冲区太小时能否保留原内容
    char path[MODEL_PATH_CAPACITY], second[MODEL_PATH_CAPACITY];
    const char *parent = "build/training_control/test-models";
    assert(model_create_run(parent, path, sizeof(path)));
    assert(model_create_run(parent, second, sizeof(second)) && strcmp(path, second) != 0);
    char unchanged[8] = "keep";
    assert(!model_create_run(parent, unchanged, sizeof(unchanged)) && strcmp(unchanged, "keep") == 0);
    ModelMetadata meta = {.best_epoch=2, .max_epochs=10, .patience=5,
        .seed=42, .batch_size=1, .training_samples=80, .validation_samples=20,
        .learning_rate=0.01, .min_delta=0.0001, .validation_loss=0.875};
    // 写入后重新读取，比较全部参数并核对最佳轮次、验证损失和随机种子
    assert(model_save(path, &backup, &meta));
    assert(model_load(path, &loaded, &meta));
    equal(&backup, &loaded);
    assert(meta.best_epoch == 2 && meta.validation_loss == 0.875 && meta.seed == 42);
    assert(!model_load(path, &loaded, &meta));
    model_snapshot_release(&loaded);

    size_t original_size;
    char *original = read_all(path, &original_size);
    char bad[MODEL_PATH_CAPACITY], temporary[MODEL_PATH_CAPACITY];
    int n = snprintf(bad, sizeof(bad), "%s.bad", path);
    assert(n > 0 && (size_t)n < sizeof(bad));
    n = snprintf(temporary, sizeof(temporary), "%s.tmp", path);
    assert(n > 0 && (size_t)n < sizeof(temporary));
    // 依次改动版本、网络结构、训练设置和参数个数，检查不符合文件格式的情况
    variant(bad, original, "MLP_MODEL 1", "MLP_MODEL 2");
    variant(bad, original, "architecture 1024 2 40", "architecture 1025 2 40");
    variant(bad, original, "architecture 1024 2 40", "architecture 1024 999999999999999999999999 40");
    variant(bad, original, "architecture 1024 2 40", "architecture 1024 2 41");
    variant(bad, original, "activation tanh", "activation relu");
    variant(bad, original, "max_epochs 10", "max_epochs 0");
    variant(bad, original, "patience 5", "patience -1");
    variant(bad, original, "best_epoch 2", "best_epoch 11");
    variant(bad, original, "seed 42", "seed 42\nseed 42");
    variant(bad, original, "training_samples 80", "training_samples 0");
    variant(bad, original, "parameters 2170", "parameters 2169");
    variant(bad, original, "end\n", "end\nextra");
    char oversized[200];
    memset(oversized, 'A', sizeof(oversized) - 1);
    oversized[sizeof(oversized) - 1] = '\0';
    variant(bad, original, "MLP_MODEL", oversized);
    // 按换行符找到第一个参数的完整文本，避免依赖十六进制浮点数的具体写法
    const char *first = strstr(original, "parameters 2170\n");
    assert(first);
    first += strlen("parameters 2170\n");
    const char *end = strchr(first, '\n');
    assert(end && (size_t)(end - first) < 127);
    char first_token[128];
    memcpy(first_token, first, (size_t)(end - first));
    first_token[end - first] = '\0';
    // 检查非数值、无穷大、溢出和下溢为零的浮点数字段
    variant(bad, original, first_token, "nan");
    variant(bad, original, first_token, "inf");
    variant(bad, original, first_token, "1e9999");
    variant(bad, original, first_token, "1e-9999");
    // 分别截掉文件结尾和在文件头插入空字符，模拟两种文件损坏
    write_all(bad, original, original_size - 5);
    rejects(bad);
    original[3] = '\0';
    write_all(bad, original, original_size);
    rejects(bad);
    original[3] = '_';

    // 预先创建同名临时文件，保存失败后原模型和已有临时文件的内容都应保持不变
    write_all(temporary, "reserved", 8);
    assert(!model_save(path, &source, &meta));
    size_t after_size;
    char *after = read_all(path, &after_size);
    assert(after_size == original_size && memcmp(after, original, original_size) == 0);
    free(after);
    after = read_all(temporary, &after_size);
    assert(after_size == 8 && memcmp(after, "reserved", 8) == 0);
    free(after);
    assert(remove(temporary) == 0);

#ifdef _WIN32
    // 以只允许共享读取的方式打开原文件，使临时文件通过校验后仍无法替换原文件
    HANDLE lock = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING,
                              FILE_ATTRIBUTE_NORMAL, NULL);
    assert(lock != INVALID_HANDLE_VALUE);
    assert(!model_save(path, &source, &meta));
    assert(CloseHandle(lock));
    // 替换失败后原模型应当完整，本次创建的临时文件应已删除
    after = read_all(path, &after_size);
    assert(after_size == original_size && memcmp(after, original, original_size) == 0);
    free(after);
    FILE *check = fopen(temporary, "rb");
    assert(check == NULL);
#endif

    assert(!model_save("build/training_control/no-such-parent/model", &backup, &meta));
    assert(!model_create_run(path, second, sizeof(second))); // 父路径指向普通文件，不能在其中创建目录
    // 改用新的最佳轮次重新保存，读回的参数和最佳轮次应来自新模型
    meta.best_epoch = 3;
    assert(model_save(path, &source, &meta));
    assert(model_load(path, &loaded, &meta));
    equal(&source, &loaded);
    assert(meta.best_epoch == 3);
    model_snapshot_release(&loaded);
    assert(!model_load(NULL, &loaded, &meta));
    meta.validation_loss = NAN;
    assert(!model_save(path, &source, &meta));
    free(original);
    model_snapshot_release(&source);
    model_snapshot_release(&backup);
    model_snapshot_release(&restored);
    // 对已经释放的模型再次调用释放函数，检查是否会重复释放同一块内存
    model_snapshot_release(&restored);
    puts("model_io: deep copy, exact roundtrip, corruption and file-preservation checks passed (no training)");
    return 0;
}
