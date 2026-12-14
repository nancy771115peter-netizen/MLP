/*本文件用逐样本动量法训练单隐藏层网络，
根据每轮的验证损失选出最佳模型，再用独立测试集计算识别准确率。*/
#include "data.h"
#include "mlp.h"
#include "pixel.h"
#include "train.h"
#include "train_control.h"
#include "model_io.h"
#include <errno.h>
#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

// 默认路径相对于程序的运行目录，从项目根目录启动时可直接找到数据文件
#define DATA_DIRECTORY "dataset/"
#define MAX_HIDDEN MODEL_MAX_HIDDEN
#define MAX_EPOCHS 10000
/*——————————————训练参数设置——————————————*/
// 保存数据文件路径、网络大小和训练参数
typedef struct {
    const char *data_path;  // 原训练集的文件路径，验证样本也从中选取
    const char *test_path;  // 独立测试集的文件路径
    int hidden;             // 隐藏层神经元个数
    int epochs;             // 最多训练的轮数
    double learning_rate;   // 更新权重和偏置时使用的学习率
    int patience;           // 允许连续未达标的轮数，设为 0 时关闭提前停止
    double min_delta;       // 参考损失减去本轮损失大于此值时，等待计数清零
    const char *model_dir;  // 存放各次训练结果的父目录
    double momentum;        // 更新速度时保留上一次速度的比例
    int seed, shuffle, xavier, validation_only;
    double augmentation, final_ratio;
    const char *evaluate;
} Config;

// 显示各个命令行选项的用法和默认值
static void print_usage(const char *program)
{
    printf("Usage: %s [--tuned] [options]\n"
           "  --tuned               Use validation-selected settings (must be first).\n"
           "                        Later options override the preset. Defaults below are legacy.\n"
           "  --dataset PATH        Training CSV (default: dataset folder/train.csv)\n"
           "  --test-dataset PATH   Final test CSV (default: dataset folder/test.csv)\n"
           "  --hidden N            Hidden neurons, 1..%d (default: 32)\n"
           "  --epochs N            Maximum epochs, 1..%d (default: 10)\n"
           "  --learning-rate RATE  Finite positive rate (default: 0.01)\n"
           "  --patience N          No-progress epochs, 0..10000 (default: 5; 0=off)\n"
           "  --min-delta VALUE     Finite nonnegative improvement (default: 0.0001)\n"
           "  --model-dir PATH      Model output parent (default: models)\n"
           "  --momentum BETA       0 <= beta < 1 (default: 0.9; 0=SGD)\n"
           "  --help                Show this help without training\n"
           "  --train-seed N        Separate training RNG (0 keeps the original stream)\n"
           "  --shuffle 0|1         Shuffle training rows each epoch\n"
           "  --xavier 0|1          Scale uniform bounds by fan-in and fan-out\n"
           "  --augment A           Training-only affine strength, 0..2 (default 0)\n"
           "  --final-ratio R       Cosine decay from base rate to R times it (0<R<=1)\n"
           "  --validation-only 1   Exclude test data; write the best model once at exit\n"
           "  --evaluate MODEL      Only evaluate a saved model on --test-dataset\n"
           "Split seed 42, stratified 80/20. Default: file order and fixed rate.\n",
           program, MAX_HIDDEN, MAX_EPOCHS);
}

// 将表示非负整数的字符串转换成数值
static int parse_unsigned(const char *text, unsigned long limit,unsigned long *value)
{
    // 先排除空字符串，再逐个检查字符是否都是十进制数字
    if(*text == '\0')
        return 0;
    for(const char *p = text; *p != '\0'; p++)
        if(*p < '0' || *p > '9')
            return 0;
    // 清除上一次转换留下的错误标志，便于判断这次转换是否溢出
    errno = 0;
    char *end;
    unsigned long parsed = strtoul(text, &end, 10);
    // 检查整个字符串是否都已转换，并限制参数的最大值
    if(errno == ERANGE || *end != '\0' || parsed > limit)
        return 0;
    *value = parsed;
    return 1;
}

// 读取命令行中指定的参数，其余参数沿用默认值
static int parse_options(int argc, char **argv, Config *config)
{
    // 用选项在数组中的下标区分要设置的参数
    const char *names[] = {"--dataset", "--hidden", "--epochs",
                           "--learning-rate", "--test-dataset", "--patience",
                           "--min-delta", "--model-dir", "--momentum",
                           "--train-seed", "--shuffle", "--xavier", "--validation-only",
                           "--augment", "--final-ratio", "--evaluate"};
    // 用一个整数的不同位记录哪些选项已经出现过
    unsigned int seen = 0;
    // 跳过程序名，每次读取一个选项和它后面的值
    for(int i = 1; i < argc; i += 2)
    {
        int option = 0;
        while(option < (int)ARRAY_SIZE(names) && strcmp(argv[i], names[option]) != 0)
            option++;
        // 找不到选项名，或选项后面缺少参数值时，结束解析
        if(option == (int)ARRAY_SIZE(names) || i + 1 >= argc)
        {
            fprintf(stderr, "Unknown option or missing value: %s\n", argv[i]);
            return 0;
        }
        // 每个选项对应一个二进制位，若该位已经是 1，说明同一选项重复出现
        unsigned int flag = 1u << (unsigned int)option;
        if((seen & flag) != 0)
        {
            fprintf(stderr, "Duplicate option: %s\n", argv[i]);
            return 0;
        }
        // 记下本次选项，同时保留其他选项的标记
        seen |= flag;
        const char *value = argv[i + 1];
        unsigned long number = 0;
        int valid = 1;
        switch(option)
        {
        // 先检查训练文件的路径是否为空，稍后再打开文件检查数据
        case 0:
            valid = *value != '\0';
            config->data_path = value;
            break;
        // 隐藏层至少要有一个神经元
        case 1:
            valid = parse_unsigned(value, MAX_HIDDEN, &number) && number > 0;
            config->hidden = (int)number;
            break;
        // 训练轮数必须是规定范围内的正整数
        case 2:
            valid = parse_unsigned(value, MAX_EPOCHS, &number) && number > 0;
            config->epochs = (int)number;
            break;
        // 学习率允许用小数或科学计数法表示，转换后必须是有限正数
        case 3:
        {
            errno = 0;
            char *end;
            config->learning_rate = strtod(value, &end);
            valid = end != value && *end == '\0' && errno != ERANGE &&
                    isfinite(config->learning_rate) && config->learning_rate > 0.0;
            break;
        }
        // 单独保存测试集路径，训练和验证都从原训练集读取样本
        case 4:
            valid = *value != '\0';
            config->test_path = value;
            break;
        // 允许将等待轮数设为 0，此时训练到规定的最大轮数
        case 5:
            valid = parse_unsigned(value, MAX_EPOCHS, &number);
            config->patience = (int)number;
            break;
        // 最小改善量为 0 时，只要本轮损失低于参考损失就将等待计数清零
        case 6:
        {
            errno = 0;
            char *end;
            config->min_delta = strtod(value, &end);
            valid = end != value && *end == '\0' && errno != ERANGE &&
                    isfinite(config->min_delta) && config->min_delta >= 0.0;
            break;
        }
        // 各次训练的模型都保存在这个目录下的独立子目录中
        case 7:
            valid = *value != '\0';
            config->model_dir = value;
            break;
        // 动量系数取值大于等于 0 且小于 1，取 0 时使用逐样本随机梯度下降
        case 8:
        {
            errno = 0;
            char *end;
            config->momentum = strtod(value, &end);
            valid = end != value && *end == '\0' && errno != ERANGE &&
                    isfinite(config->momentum) && config->momentum >= 0.0 &&
                    config->momentum < 1.0;
            break;
        }
        case 9:
            valid = parse_unsigned(value, INT_MAX, &number);
            config->seed = (int)number;
            break;
        case 10:
        case 11:
        case 12:
            valid = parse_unsigned(value, 1, &number);
            if(option == 10) config->shuffle = (int)number;
            if(option == 11) config->xavier = (int)number;
            if(option == 12) config->validation_only = (int)number;
            break;
        case 13:
        case 14:
        {
            char *end;
            errno = 0;
            double parsed = strtod(value, &end);
            valid = errno != ERANGE && end != value && *end == '\0' && isfinite(parsed);
            if(option == 13) {
                valid = valid && parsed >= 0 && parsed <= 2;
                config->augmentation = parsed;
            } else {
                valid = valid && parsed > 0 && parsed <= 1;
                config->final_ratio = parsed;
            }
            break;
        }
        case 15:
            valid = *value != '\0';
            config->evaluate = value;
            break;
        }
        if(!valid)
        {
            fprintf(stderr, "Invalid value for %s: %s\n", argv[i], value);
            return 0;
        }
    }
    // 独立评测只接受模型文件和可选的测试集路径，避免误传训练选项。
    if(config->evaluate && (seen & ~((1u << 4) | (1u << 15)))) return 0;
    return 1;
}


/*——————————————检查数据和划分样本——————————————*/
// 逐条检查数据并统计样本总数，划分训练集时还要统计各类样本数
static int count_samples(const char *path, int *class_counts)
{
    FILE *fp = open_data(path);
    if(fp == NULL)
        return -1;
    double pixels[DATA_PIXELS];
    int label, count = 0, status;
    // 沿用训练时的读取方法，检查每条样本的类别和像素值
    while((status = read_sample(fp, &label, pixels)) == DATA_OK)
    {
        // 样本数加一前先检查是否会溢出
        if(count == INT_MAX)
        {
            fprintf(stderr, "Too many training samples.\n");
            close_data(fp);
            return -1;
        }
        count++;
        // 划分验证集要用到各类样本数，检查测试集时只需统计总数
        if(class_counts != NULL) class_counts[label]++;
    }
    close_data(fp);
    // 读到错误数据时，即使前面已有有效样本，也要报告读取失败
    if(status == DATA_ERR)
    {
        fprintf(stderr, "Invalid CSV or read error after %d valid samples.\n", count);
        return -1;
    }
    // 空文件无法用于训练或评估
    if(count == 0)
    {
        fprintf(stderr, "The dataset is empty: %s\n", path);
        return -1;
    }
    return count;
}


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
        } while(range < (uintmax_t)bound);
    // 只保留长度为给定上限整数倍的取值区间，使每个余数对应的取值个数相同
    } while(value >= range - range % (uintmax_t)bound);
    return (int)(value % (uintmax_t)bound);
}


// 按汉字类别分层抽取验证样本，其余样本用于训练
static int make_split(const char *path, int samples, const int *counts,
                      unsigned char *training, unsigned char *validation)
{
    // 记录每类分到的验证名额和除以 5 后的余数
    int quotas[DATA_CLASSES], remainders[DATA_CLASSES];
    // 各类样本编号分段存放，分别记录每段的起点和下一个写入位置
    int offsets[DATA_CLASSES + 1] = {0}, cursor[DATA_CLASSES];
    // 验证集总数取原训练集样本数的五分之一，舍去小数部分
    int wanted = samples / 5, allocated = 0;
    // 验证集至少要有一条样本，存放编号所需的字节数也不能溢出
    if(wanted == 0 || (size_t)samples > SIZE_MAX / sizeof(int)) return -1;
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
        if(best < 0) return -1;
        quotas[best]++;
        // 余数改为负数，避免同一类别重复获得额外名额
        remainders[best] = -1;
        allocated++;
    }
    // 只保存样本在原文件中的编号，省去复制整套图像所需的内存
    int *indices = malloc((size_t)samples * sizeof(int));
    if(indices == NULL) return -1;
    FILE *fp = open_data(path);
    if(fp == NULL) { free(indices); return -1; }
    int label, rows = 0, status;
    double pixels[DATA_PIXELS];
    // 重新读取原训练集，把每条样本的编号放入所属类别的区间
    while((status = read_sample(fp, &label, pixels)) == DATA_OK)
    {
        // 若文件中的样本总数或某类样本数比原来多，及时停下以免越界
        if(rows == samples || cursor[label] >= offsets[label + 1]) break;
        indices[cursor[label]++] = rows++;
    }
    close_data(fp);
    // 核对是否正常读完文件，以及样本总数是否与先前的统计一致
    if(status != DATA_EOF || rows != samples) { free(indices); return -1; }
    // 先把所有样本标为训练样本，抽中后再改为验证样本
    memset(training, 1, (size_t)samples);
    memset(validation, 0, (size_t)samples);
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
        // 按本类的验证名额从打乱后的编号中依次取样，训练时仍按原文件顺序读取
        for(int j = 0; j < quotas[c]; j++)
        {
            int row = indices[offsets[c] + j];
            // 同一条样本只能参与训练或验证中的一项
            training[row] = 0;
            validation[row] = 1;
        }
    }
    // 后续各轮只需查看两组标记，临时存放的样本编号可以释放
    free(indices);
    return wanted;
}

// 检查两组权重和两组偏置是否都是有限数
static int valid_network(const double *weight_in, const double *weight_mid,
                         const double *bias_hid, const double *bias_out, int hidden)
{
    return finite_array(weight_in, DATA_PIXELS * hidden) &&
           finite_array(weight_mid, DATA_CLASSES * hidden) &&
           finite_array(bias_hid, hidden) && finite_array(bias_out, DATA_CLASSES);
}

/*——————————————初始化网络和训练数据——————————————*/
// 根据训练参数建立网络，每轮验证后保留验证损失最低的模型
static int evaluate_file(const Config *config)
{
    ModelSnapshot model = {0};
    ModelMetadata metadata = {0};
    if(!model_load(config->evaluate, &model, &metadata)) {
        fprintf(stderr, "Invalid model: %s\n", config->evaluate);
        return 2;
    }
    double loss, accuracy;
    int count = count_samples(config->test_path, NULL);
    int evaluated = evaluate_dataset(config->test_path, model.weight_in, model.weight_mid,
                                     model.bias_hid, model.bias_out, DATA_PIXELS, model.hidden,
                                     DATA_CLASSES, NULL, count, &loss, &accuracy);
    model_snapshot_release(&model);
    if(count < 1 || evaluated != count) return 3;
    return printf("Final test | samples=%d | test_loss=%.*g | test_accuracy=%.12f%%\n",
                  evaluated, DBL_DECIMAL_DIG, loss, accuracy * 100.0) < 0 || fflush(stdout) ? 5 : 0;
}

static double rate_at(const Config *c, int epoch)
{
    if(c->epochs == 1 || c->final_ratio == 1.0) return c->learning_rate;
    double x = 3.141592653589793 * (epoch-1) / (c->epochs-1);
    return c->learning_rate * (c->final_ratio + (1-c->final_ratio)*(1+cos(x))/2);
}

int main(int argc, char **argv)
{
    // 默认隐藏层有 32 个神经元，最多训练 10 轮，学习率为 0.01
    Config config = {DATA_DIRECTORY "train.csv", DATA_DIRECTORY "test.csv",
                     32, 10, 0.01, 5, 0.0001, "models", 0.9, .final_ratio = 1.0};
    // 只查看帮助时，显示用法后直接退出
    if(argc == 2 && strcmp(argv[1], "--help") == 0)
    {
        print_usage(argv[0]);
        return fflush(stdout) == 0 && !ferror(stdout) ? 0 : 5;
    }
    // 可选的调优配置只取决于验证集。保留不带此开关时的历史默认值。
    int tuned = argc > 1 && strcmp(argv[1], "--tuned") == 0;
    if(tuned)
    {
        config.hidden = 256;
        config.epochs = 96;
        config.learning_rate = 0.002;
        config.patience = 0;
        config.min_delta = 0.0;
        config.seed = 43;
        config.shuffle = 1;
        config.xavier = 1;
        config.augmentation = 1.0;
        config.final_ratio = 0.05;
        config.momentum = 0.8;
        --argc;
        ++argv;
    }
    // 用命令行中指定的值替换相应的默认值
    if(!parse_options(argc, argv, &config) || (tuned && config.evaluate))
    {
        fprintf(stderr, "Use --help for the available options.\n");
        return 2;
    }
    if(config.evaluate) return evaluate_file(&config);
    // 统计原训练集各类别的样本数，供分层抽样使用
    int class_counts[DATA_CLASSES] = {0};
    int expected_samples = count_samples(config.data_path, class_counts);
    if(expected_samples < 0) return 2;
    // 先检查测试文件并记录样本数，训练结束后再计算测试结果
    int test_samples = config.validation_only ? 0 : count_samples(config.test_path, NULL);
    if(test_samples < 0) return 2;

    // 将指针置空，便于申请内存失败时统一释放
    double *weight_in = NULL, *weight_mid = NULL;
    double *bias_hid = NULL, *bias_out = NULL;
    // 单独备份最佳模型，避免后续更新覆盖这一轮的参数
    ModelSnapshot best_model = {0};
    TrainControl control = {0};
    PixelRun run = {0};
    ModelMetadata selected = {0};
    char model_path[MODEL_PATH_CAPACITY] = {0};
    // 每条原始样本各有一个训练标记和一个验证标记
    unsigned char *training = malloc((size_t)expected_samples);
    unsigned char *validation = malloc((size_t)expected_samples);
    int exit_code = 3;
    // 随机种子固定为 42，先划分样本再初始化权重，便于重复实验
    srand(42);
    if(training == NULL || validation == NULL)
    {
        fprintf(stderr, "Could not allocate split membership arrays.\n");
        goto cleanup;
    }
    // 训练前划分一次，保证各轮都用同一批验证样本
    int validation_samples = make_split(config.data_path, expected_samples,
                                        class_counts, training, validation);
    if(validation_samples <= 0)
    {
        fprintf(stderr, "Could not create the stratified validation split.\n");
        goto cleanup;
    }
    // 从原训练集总数中扣除验证样本数，得到每轮实际参与训练的样本数
    int training_samples = expected_samples - validation_samples;
    // 为两层权重和偏置分配内存，随机初始化权重并将偏置清零
    if(config.seed) srand((unsigned)config.seed);
    if(!init_network(&weight_in, &weight_mid, &bias_hid, &bias_out,
                     DATA_PIXELS, config.hidden, DATA_CLASSES))
    {
        fprintf(stderr, "Could not allocate the network.\n");
        goto cleanup;
    }
    // 检查初始参数，避免异常值传入前向传播
    if(config.xavier) {
        double a = sqrt(6.0 / (DATA_PIXELS + config.hidden)) / 0.1;
        double b = sqrt(6.0 / (DATA_CLASSES + config.hidden)) / 0.1;
        for(int i = 0; i < DATA_PIXELS * config.hidden; i++) weight_in[i] *= a;
        for(int i = 0; i < DATA_CLASSES * config.hidden; i++) weight_mid[i] *= b;
    }
    int seed = config.seed ? config.seed : 42;
    if(!pixel_open(&run, config.data_path, training, expected_samples, config.hidden,
                   1, config.momentum, seed, weight_in) ||
       run.n_train != training_samples || run.n_val != validation_samples) {
        fprintf(stderr, "Could not preload training / validation data.\n");
        goto cleanup;
    }
    if(!valid_network(weight_in, weight_mid, bias_hid, bias_out, config.hidden))
    {
        fprintf(stderr, "Non-finite initial model parameters.\n");
        goto cleanup;
    }
    // 初始化提前停止所需的计数，并为最佳模型申请备份空间
    if(!train_control_init(&control, config.epochs, config.patience, config.min_delta) ||
       !model_snapshot_create(&best_model, config.hidden))
    {
        fprintf(stderr, "Could not initialize training control or model backup.\n");
        goto cleanup;
    }
    // 为本次训练新建目录，避免覆盖以前保存的模型
    if(!model_create_run(config.model_dir, model_path, sizeof(model_path)))
    {
        fprintf(stderr, "Could not reserve a unique model output in: %s\n", config.model_dir);
        exit_code = 5;
        goto cleanup;
    }
    // 输出网络结构、各数据集的样本数和本次训练使用的参数
    if(printf("MLP %d -> %d -> %d | tanh / Softmax / cross entropy\n"
              "Dataset: %s\nTrain: %d | validation: %d | test: %d\n"
              "%s batch_size=1 | beta=%g\n"
              "Max epochs: %d | learning_rate=%.*g\n"
              "Patience: %d | min_delta=%.*g | model: %s\n",
              DATA_PIXELS, config.hidden, DATA_CLASSES, config.data_path,
              training_samples, validation_samples, test_samples,
              config.momentum > 0.0 ? "Momentum" : "SGD", config.momentum,
              config.epochs, DBL_DECIMAL_DIG, config.learning_rate,
              config.patience, DBL_DECIMAL_DIG, config.min_delta, model_path) < 0 || fflush(stdout) != 0)
        goto output_error;

    /*——————————————逐轮训练和验证——————————————*/
    if(printf("Split id=%016llx | train_seed=%d | shuffle=%d | xavier=%d | augment=%g | final_ratio=%g\n",
              (unsigned long long)run.split_id, config.seed, config.shuffle, config.xavier,
              config.augmentation, config.final_ratio) < 0) goto output_error;
    for(int epoch = 1; epoch <= config.epochs; epoch++)
    {
        // 先把本轮损失设为无效值，便于发现训练中途退出的情况
        double mean_loss = NAN;
        // 只统计本轮训练函数的耗时，包含从缓存取样、增强及更新参数，不含验证、保存模型和测试
        double rate = rate_at(&config, epoch);
        clock_t training_started = clock();
        int samples = pixel_epoch(&run, weight_in, weight_mid, bias_hid, bias_out,
                                  config.shuffle, config.augmentation, rate, &mean_loss);
        clock_t training_finished = clock();
        if(training_started == (clock_t)-1 || training_finished == (clock_t)-1 ||
           training_finished < training_started)
        {
            fprintf(stderr, "Training timer unavailable.\n");
            goto cleanup;
        }
        // 将计时器的差值换算成秒，先转成浮点数以保留小数部分
        double training_seconds = (double)(training_finished - training_started) / CLOCKS_PER_SEC;
        // 核对训练样本数、平均损失和更新后的参数，防止用未完成的模型做验证
        if(samples != training_samples || !isfinite(mean_loss) || mean_loss < 0.0 ||
           !valid_network(weight_in, weight_mid, bias_hid, bias_out, config.hidden))
        {
            fprintf(stderr, "Epoch %d failed (data, memory or numerical error). "
                            "Discarding the partially updated model.\n", epoch);
            goto cleanup;
        }
        // 固定本轮训练结束时的参数，只对验证样本做前向传播
        double validation_loss = NAN, validation_accuracy = NAN;
        int evaluated = pixel_validate(&run, weight_mid, bias_hid, bias_out,
                                      &validation_loss, &validation_accuracy);
        if(evaluated != validation_samples || !isfinite(validation_loss) ||
           validation_loss < 0.0 || !isfinite(validation_accuracy) ||
           validation_accuracy < 0.0 || validation_accuracy > 1.0)
        {
            fprintf(stderr, "Validation failed after epoch %d.\n", epoch);
            goto cleanup;
        }
        // 根据验证损失判断是否刷新最佳记录，以及是否需要提前停止
        TrainDecision decision = {0};
        if(!train_control_update(&control, epoch, validation_loss, &decision))
        {
            fprintf(stderr, "Invalid training-control state after epoch %d.\n", epoch);
            goto cleanup;
        }
        // 即使本轮触发提前停止，只要验证损失创下新低，仍要先保存本轮模型
        if(decision.new_best)
        {
            // 记录最佳轮次和对应的训练配置，方便读回模型时核对
            ModelMetadata metadata = {
                .best_epoch = control.best_epoch, .max_epochs = config.epochs,
                .patience = config.patience, .seed = seed, .batch_size = 1,
                .training_samples = training_samples, .validation_samples = validation_samples,
                .learning_rate = config.learning_rate, .min_delta = config.min_delta,
                .validation_loss = validation_loss, .momentum = config.momentum
            };
            // 先备份到内存。调参和调优模式只在结束时落盘，原模式每次改善都写盘
            if(!model_snapshot_capture(&best_model, weight_in, weight_mid, bias_hid, bias_out) ||
               (!config.validation_only && !tuned && !model_save(model_path, &best_model, &metadata)))
            {
                fprintf(stderr, "Could not save best model after epoch %d. Run failed; "
                                "any previous valid model file is retained.\n", epoch);
                exit_code = 5;
                goto cleanup;
            }
            selected = metadata;
        }
        // 训练损失取各样本更新参数前的损失均值，验证损失统一使用轮末参数计算
        if(printf("Epoch %d/%d | online_train_loss=%.*g | validation_loss=%.*g | "
                  "validation_accuracy=%.12f%% | best_epoch=%d | no_progress=%d | train_seconds=%.6f | rate=%.12g\n",
                  epoch, config.epochs,
                  DBL_DECIMAL_DIG, mean_loss, DBL_DECIMAL_DIG, validation_loss,
                  validation_accuracy * 100.0, control.best_epoch, control.bad_epochs, training_seconds, rate) < 0 ||
           fflush(stdout) != 0)
            goto output_error;
        // 达到最大轮数或满足提前停止条件时，结束训练
        if(decision.reason != TRAIN_CONTINUE) break;
    }
    /*——————————————测试最佳模型——————————————*/
    // 最后一轮的验证损失可能更高，测试前先恢复最佳轮次的权重和偏置
    if((config.validation_only || tuned) && !model_save(model_path, &best_model, &selected)) {
        fprintf(stderr, "Cannot save validation checkpoint.\n");
        exit_code = 5;
        goto cleanup;
    }
    if(control.best_epoch == 0 ||
       !model_snapshot_restore(&best_model, weight_in, weight_mid, bias_hid, bias_out))
    {
        fprintf(stderr, "Could not restore the best validated model.\n");
        goto cleanup;
    }
    // 输出停止原因、实际训练轮数及最佳模型的保存位置
    if(printf("Stopped: %s | epochs_completed=%d | best_epoch=%d | "
              "best_validation_loss=%.*g | model=%s\n",
              train_stop_reason_name(control.reason), control.epochs_completed,
              control.best_epoch, DBL_DECIMAL_DIG, control.best_loss, model_path) < 0 ||
       fflush(stdout) != 0)
        goto output_error;
    // 用恢复的模型在完整的独立测试集上评估一次
    if(config.validation_only) { exit_code = 0; goto cleanup; }
    double test_loss = NAN, test_accuracy = NAN;
    int evaluated = evaluate_dataset(config.test_path, weight_in, weight_mid,
                                      bias_hid, bias_out, DATA_PIXELS, config.hidden,
                                      DATA_CLASSES, NULL, test_samples,
                                      &test_loss, &test_accuracy);
    // 确认测试文件里的样本都已参与评估
    if(evaluated != test_samples)
    {
        fprintf(stderr, "Final test evaluation failed.\n");
        goto cleanup;
    }
    // 将正确识别的样本比例换算成百分数再输出
    if(printf("Final test | samples=%d | test_loss=%.*g | test_accuracy=%.12f%%\n"
              "Training and final test complete. Best model file is retained after exit.\n",
              evaluated, DBL_DECIMAL_DIG, test_loss, test_accuracy * 100.0) < 0 ||
       fflush(stdout) != 0)
        goto output_error;
    // 训练、验证、测试和结果输出都成功后，才将返回值置为 0
    exit_code = 0;
    goto cleanup;

// 输出失败时单独记录错误，再统一释放内存
output_error:
    fprintf(stderr, "Could not write console output.\n");
    exit_code = 5;
// 释放模型备份、网络参数和两组样本标记
cleanup:
    pixel_close(&run);
    model_snapshot_release(&best_model);
    free(weight_in);
    free(weight_mid);
    free(bias_hid);
    free(bias_out);
    free(training);
    free(validation);
    return exit_code;
}
