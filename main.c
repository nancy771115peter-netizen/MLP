/* 主程序（逐样本动量法）：参数解析 → 数据预检 → 分层划分 → 初始化 → 逐轮训练和验证 → 恢复并测试最佳模型。
 * 默认数据路径相对于项目根目录。用户也可指定训练集和测试集路径。
 * MAX_HIDDEN、MAX_EPOCHS 是命令行允许的资源上限，不是网络的数学限制。 */
#include "data.h"
#include "mlp.h"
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

#define DATA_DIRECTORY "dataset/"
#define MAX_HIDDEN MODEL_MAX_HIDDEN
#define MAX_EPOCHS 10000
// 固定种子和批量，便于与逐样本 SGD 比较。
typedef struct {
    const char *data_path;  // 原训练 CSV 的路径；程序还会从中划出验证成员
    const char *test_path;  // 独立测试 CSV 的路径，只在训练全部结束后评估模型
    int hidden; // 隐藏层神经元数量，即网络结构中的 H
    int epochs; // 训练轮数上限，可能因提前停止而少于此值
    double learning_rate; // 梯度下降学习率
    int patience;          // 0 disables early stopping
    double min_delta;      // absolute significant validation Loss improvement
    const char *model_dir; // parent for a unique per-run model directory
    double momentum; // 上一时刻速度的保留比例。
} Config;

/*
 * 输出命令行用法和默认值，不读取数据、不初始化或训练网络。
 * 参数 program 是 argv[0]，用于在提示中显示实际的程序名；无返回值。
 */
static void print_usage(const char *program)
{
    printf("Usage: %s [options]\n"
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
           "Seed is fixed at 42. Stratified split: 80%% train / 20%% validation.\n"
           "Momentum uses one sample per update and file order. Final test uses the best validation model.\n",
           program, MAX_HIDDEN, MAX_EPOCHS);
}

/*
 * 辅助解析命令行中的非负整数配置，例如隐藏层数量和训练轮数。
 * 要求 text 只包含十进制数字，转换结果不得超过 limit。
 * 成功返回 1 并写入 *value；失败返回 0，不修改 *value。
 */
static int parse_unsigned(const char *text, unsigned long limit,unsigned long *value)
{
    // 先拒绝空字符串，再逐字符检查；不接受负号、加号、小数或前后空白
    if(*text == '\0')
        return 0;
    for(const char *p = text; *p != '\0'; p++)
        if(*p < '0' || *p > '9')
            return 0;
    // 清除上次调用留下的错误码；end 接收转换停止的位置，ERANGE 表示数值超出类型范围
    errno = 0;
    char *end;
    unsigned long parsed = strtoul(text, &end, 10);
    if(errno == ERANGE || *end != '\0' || parsed > limit)
        return 0;
    // 所有检查通过后才提交结果，防止误用半成品
    *value = parsed;
    return 1;
}

/*
 * 把命令行中的“选项 值”写入已有默认值的 Config。
 * argc/argv 来自 main，config 是输入输出配置；未出现的选项保持默认值。
 * 返回 1 表示全部合法，返回 0 表示未知、重复、缺值或数值非法，并向标准错误输出原因。
 */
static int parse_options(int argc, char **argv, Config *config)
{
    // 选项数组的下标对应下面 switch 的分支编号。
    const char *names[] = {"--dataset", "--hidden", "--epochs",
                           "--learning-rate", "--test-dataset", "--patience",
                           "--min-delta", "--model-dir", "--momentum"};
    // 用位集合记录已经出现的选项：第 k 位为 1 表示第 k 个选项已经设置。
    unsigned int seen = 0;
    // 跳过程序名，从 argv[1] 开始，每次同时消费一个选项和紧随其后的值。
    for(int i = 1; i < argc; i += 2)
    {
        // 线性查找选项名；找不到时下标恰好等于数组长度。
        int option = 0;
        while(option < (int)ARRAY_SIZE(names) && strcmp(argv[i], names[option]) != 0)
            option++;
        if(option == (int)ARRAY_SIZE(names) || i + 1 >= argc)
        {
            fprintf(stderr, "Unknown option or missing value: %s\n", argv[i]);
            return 0;
        }
        // 为本选项生成单独的位掩码，拒绝同一个选项被重复设置。
        unsigned int flag = 1u << (unsigned int)option;
        if((seen & flag) != 0)
        {
            fprintf(stderr, "Duplicate option: %s\n", argv[i]);
            return 0;
        }
        seen |= flag;
        // 取出选项值；number 暂存整数，valid 统一记录各分支的检查结果。
        const char *value = argv[i + 1];
        unsigned long number = 0;
        int valid = 1;
        switch(option)
        {
        // 原训练文件路径只要求非空，文件是否存在及内容是否合法稍后统一预检。
        case 0:
            valid = *value != '\0';
            config->data_path = value;
            break;
        // 隐藏层宽度必须是上限以内的正整数；限制后转换成 int 是安全的。
        case 1:
            valid = parse_unsigned(value, MAX_HIDDEN, &number) && number > 0;
            config->hidden = (int)number;
            break;
        // 训练轮数同样要求为上限以内的正整数。
        case 2:
            valid = parse_unsigned(value, MAX_EPOCHS, &number) && number > 0;
            config->epochs = (int)number;
            break;
        // 学习率允许小数或科学计数法，但拒绝无穷、NaN、非正数和转换范围错误。
        case 3:
        {
            errno = 0;
            char *end;
            config->learning_rate = strtod(value, &end);
            valid = end != value && *end == '\0' && errno != ERANGE &&
                    isfinite(config->learning_rate) && config->learning_rate > 0.0;
            break;
        }
        // 测试文件路径独立保存，不能把测试数据追加到训练 CSV 中。
        case 4:
            valid = *value != '\0';
            config->test_path = value;
            break;
        case 5:
            valid = parse_unsigned(value, MAX_EPOCHS, &number);
            config->patience = (int)number;
            break;
        case 6:
        {
            errno = 0;
            char *end;
            config->min_delta = strtod(value, &end);
            valid = end != value && *end == '\0' && errno != ERANGE &&
                    isfinite(config->min_delta) && config->min_delta >= 0.0;
            break;
        }
        case 7:
            valid = *value != '\0';
            config->model_dir = value;
            break;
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
        }
        if(!valid)
        {
            fprintf(stderr, "Invalid value for %s: %s\n", argv[i], value);
            return 0;
        }
    }
    return 1;
}


/*
 * 使用正式 CSV 解析器完整预检数据，同时统计有效样本数。
 * path 为文件路径；class_counts 若非空，必须指向已清零的 40 个计数器，函数累加各类别数量。
 * 成功返回正样本数；打不开、坏行、空文件或样本数溢出时返回 -1。
 * 该函数只读取和校验数据，不调用前向、反向或任何参数更新。
 */
static int count_samples(const char *path, int *class_counts)
{
    // 以只读方式打开 CSV；打开失败立即返回，不进入后续读取循环。
    FILE *fp = open_data(path);
    if(fp == NULL)
        return -1;
    double pixels[DATA_PIXELS];
    int label, count = 0, status;
    // 每次读一条完整有效样本；read_sample 已检查标签、1024 个像素及归一化。
    while((status = read_sample(fp, &label, pixels)) == DATA_OK)
    {
        // 计数器使用 int，必须在加一前检查上限。
        if(count == INT_MAX)
        {
            fprintf(stderr, "Too many training samples.\n");
            close_data(fp);
            return -1;
        }
        count++;
        if(class_counts != NULL) class_counts[label]++;
    }
    close_data(fp);
    // 正常文件末尾与格式/读取失败要分别处理，不能把坏行当作提前读完。
    if(status == DATA_ERR)
    {
        fprintf(stderr, "Invalid CSV or read error after %d valid samples.\n", count);
        return -1;
    }
    if(count == 0)
    {
        fprintf(stderr, "The dataset is empty: %s\n", path);
        return -1;
    }
    return count;
}


/*
 * 在整数区间 [0, bound) 中生成等概率伪随机数，供类内洗牌使用。
 * 调用者保证 bound 为正数；不在这里重新设置种子，随机状态由 main 的 srand 控制。
 * 用多个 rand 结果扩展取值范围，再做拒绝采样，避免直接取模造成概率偏差。
 */
static int random_below(int bound)
{
    uintmax_t value, range;
    // 把每个 rand 结果看成 base 进制的一位；uintmax_t 用于容纳扩展后的整数。
    uintmax_t base = (uintmax_t)RAND_MAX + 1;
    do
    {
        // 每次尝试从零构造随机整数，并同步维护其可能取值总数 range。
        value = 0;
        range = 1;
        do
        {
            // 追加一个随机“数位”，直到可生成的范围至少覆盖 bound。
            value = value * base + (uintmax_t)rand();
            range *= base;
        } while(range < (uintmax_t)bound);
    // 丢弃末尾不足 bound 个数的一小段，使保留范围能被 bound 整除。
    } while(value >= range - range % (uintmax_t)bound);
    return (int)(value % (uintmax_t)bound);
}


/*
 * 从原训练 CSV 分层选出固定的验证成员，不改写或重新排列原文件。
 * path/samples/counts 分别来自预检的路径、总数、40 类样本数；两组输出数组长度都为 samples。
 * training[k]=1 表示第 k 条样本用于训练，validation[k]=1 表示用于验证，两者互补。
 * 成功返回验证样本总数 floor(samples/5)，内存/读取错误或无法满足划分约束时返回 -1。
 */
static int make_split(const char *path, int samples, const int *counts,
                      unsigned char *training, unsigned char *validation)
{
    // quotas 记录每类验证配额；remainders 记录除以 5 的余数，用来分配舍入产生的缺额。
    int quotas[DATA_CLASSES], remainders[DATA_CLASSES];
    // offsets 给出各类在索引数组中的半开区间，cursor 指向每类尚未填写的位置。
    int offsets[DATA_CLASSES + 1] = {0}, cursor[DATA_CLASSES];
    // 总验证数取总样本数的五分之一向下取整；先检查是否非空及索引数组字节数能否表示。
    int wanted = samples / 5, allocated = 0;
    if(wanted == 0 || (size_t)samples > SIZE_MAX / sizeof(int)) return -1;
    // 第一步：每类先分配 floor(类别样本数/5) 个验证名额，同时用前缀和建立类别区间。
    for(int c = 0; c < DATA_CLASSES; c++)
    {
        quotas[c] = counts[c] / 5;
        remainders[c] = counts[c] % 5;
        allocated += quotas[c];
        offsets[c + 1] = offsets[c] + counts[c];
        cursor[c] = offsets[c];
    }
    // 第二步：按照最大余数法补齐总名额；并列时优先类别编号较小者。
    while(allocated < wanted)
    {
        // 只允许给仍能保留至少一条训练样本的类别再分配一个验证名额。
        int best = -1;
        for(int c = 0; c < DATA_CLASSES; c++)
            if(remainders[c] >= 0 && quotas[c] + 1 < counts[c] &&
               (best < 0 || remainders[c] > remainders[best])) best = c;
        if(best < 0) return -1;
        quotas[best]++;
        // 本轮舍入最多给每类追加一个名额，设为 -1 后不再重复选择该类。
        remainders[best] = -1;
        allocated++;
    }
    // 第三步：索引数组只保存原文件中的样本编号，不存放整套像素，节省内存。
    int *indices = malloc((size_t)samples * sizeof(int));
    if(indices == NULL) return -1;
    FILE *fp = open_data(path);
    if(fp == NULL) { free(indices); return -1; }
    // 重新扫描文件，把每条样本的原始编号放入其类别区间。
    int label, rows = 0, status;
    double pixels[DATA_PIXELS];
    while((status = read_sample(fp, &label, pixels)) == DATA_OK)
    {
        // 防止预检后文件长度或类别数量改变，导致写出索引数组边界。
        if(rows == samples || cursor[label] >= offsets[label + 1]) break;
        indices[cursor[label]++] = rows++;
    }
    close_data(fp);
    if(status != DATA_EOF || rows != samples) { free(indices); return -1; }
    // 第四步：先把所有样本标为训练成员；抽中验证成员时再同时修改两个掩码。
    memset(training, 1, (size_t)samples);
    memset(validation, 0, (size_t)samples);
    for(int c = 0; c < DATA_CLASSES; c++)
    {
        // 第五步：对当前类别索引做 Fisher–Yates 洗牌，从末尾向前随机交换。
        for(int j = counts[c] - 1; j > 0; j--)
        {
            int a = offsets[c] + j;
            int b = offsets[c] + random_below(j + 1);
            int temporary = indices[a];
            indices[a] = indices[b];
            indices[b] = temporary;
        }
        // 取该类洗牌后的前 quotas[c] 个编号作为验证成员；训练遍历顺序仍是原文件顺序。
        for(int j = 0; j < quotas[c]; j++)
        {
            int row = indices[offsets[c] + j];
            training[row] = 0;
            validation[row] = 1;
        }
    }
    // 输出仅需保留两个成员掩码，临时索引用完立即释放。
    free(indices);
    return wanted;
}

/*
 * 检查模型的四组参数是否全部为有限数，不修改参数。
 * 权重数组形状分别为 [hidden,1024]、[40,hidden]，偏置长度为 hidden 和 40。
 * hidden 已通过配置校验；返回 1 表示全部有效，0 表示空指针或出现 NaN/无穷。
 */
static int valid_network(const double *weight_in, const double *weight_mid,
                         const double *bias_hid, const double *bias_out, int hidden)
{
    return finite_array(weight_in, DATA_PIXELS * hidden) &&
           finite_array(weight_mid, DATA_CLASSES * hidden) &&
           finite_array(bias_hid, hidden) && finite_array(bias_out, DATA_CLASSES);
}

/*
 * 程序入口，负责组织流程，网络计算委托给 mlp 和 train 模块。
 * 运行顺序：解析配置、预检两套 CSV、一次固定划分、初始化、逐轮训练与验证、最后测试一次。
 * 返回码：0 成功；2 参数/数据预检失败；3 分配、划分、训练或评估失败；5 输出或模型保存失败。
 * 所有已经申请的模型和掩码最终都进入 cleanup 释放；训练失败不尝试恢复部分更新模型。
 */
int main(int argc, char **argv)
{
    // 设置默认文件路径、隐藏层 32、训练 10 轮、学习率 0.01。
    Config config = {DATA_DIRECTORY "train.csv", DATA_DIRECTORY "test.csv",
                     32, 10, 0.01, 5, 0.0001, "models", 0.9};
    // 单独请求帮助时直接输出用法并退出，不打开数据文件，更不会开始训练。
    if(argc == 2 && strcmp(argv[1], "--help") == 0)
    {
        print_usage(argv[0]);
        return fflush(stdout) == 0 && !ferror(stdout) ? 0 : 5;
    }
    // 读取用户覆盖的配置；遇到非法选项或数值，返回参数错误。
    if(!parse_options(argc, argv, &config))
    {
        fprintf(stderr, "Use --help for the available options.\n");
        return 2;
    }
    // 完整检查原训练和测试文件；只统计数据，不计算测试指标。
    int class_counts[DATA_CLASSES] = {0};
    int expected_samples = count_samples(config.data_path, class_counts);
    if(expected_samples < 0) return 2;
    int test_samples = count_samples(config.test_path, NULL);
    if(test_samples < 0) return 2;

    // 模型指针先置空，使任何初始化失败路径都能安全调用 free。
    double *weight_in = NULL, *weight_mid = NULL;
    double *bias_hid = NULL, *bias_out = NULL;
    ModelSnapshot best_model = {0};
    TrainControl control = {0};
    MomentumState momentum = {0};
    char model_path[MODEL_PATH_CAPACITY] = {0};
    // 为每条原训练样本保存一个训练标志和一个验证标志，长度使用原文件总样本数。
    unsigned char *training = malloc((size_t)expected_samples);
    unsigned char *validation = malloc((size_t)expected_samples);
    int exit_code = 3;
    // 直接固定种子一次，先供分层抽样使用，再供权重初始化使用；轮次中不重新设种子。
    srand(42);
    if(training == NULL || validation == NULL)
    {
        fprintf(stderr, "Could not allocate split membership arrays.\n");
        goto cleanup;
    }
    // 只在进入训练循环前划分一次，后续各轮使用同一组训练/验证成员。
    int validation_samples = make_split(config.data_path, expected_samples,
                                        class_counts, training, validation);
    if(validation_samples <= 0)
    {
        fprintf(stderr, "Could not create the stratified validation split.\n");
        goto cleanup;
    }
    int training_samples = expected_samples - validation_samples;
    // 申请并初始化两组权重和两组偏置；维度固定为 1024 → hidden → 40。
    if(!init_network(&weight_in, &weight_mid, &bias_hid, &bias_out,
                     DATA_PIXELS, config.hidden, DATA_CLASSES))
    {
        fprintf(stderr, "Could not allocate the network.\n");
        goto cleanup;
    }
    // 初始化后立即检查参数，避免无效模型进入训练。
    if(!valid_network(weight_in, weight_mid, bias_hid, bias_out, config.hidden))
    {
        fprintf(stderr, "Non-finite initial model parameters.\n");
        goto cleanup;
    }
    // 速度只在开跑前清零，轮末验证不改变速度。beta=0 直接走普通 SGD 更新。
    if(config.momentum > 0.0 && !momentum_init(&momentum, config.hidden, config.momentum))
    {
        fprintf(stderr, "Could not allocate momentum velocity.\n");
        goto cleanup;
    }
    /* Allocate and reserve all bookkeeping before entering training. */
    if(!train_control_init(&control, config.epochs, config.patience, config.min_delta) ||
       !model_snapshot_create(&best_model, config.hidden))
    {
        fprintf(stderr, "Could not initialize training control or model backup.\n");
        goto cleanup;
    }
    if(!model_create_run(config.model_dir, model_path, sizeof(model_path)))
    {
        fprintf(stderr, "Could not reserve a unique model output in: %s\n", config.model_dir);
        exit_code = 5;
        goto cleanup;
    }
    // 输出实际配置与三部分样本数；刷新缓冲区后用户才能及时看到信息。
    if(printf("MLP %d -> %d -> %d | tanh / Softmax / cross entropy\n"
              "Dataset: %s\nTrain: %d | validation: %d | test: %d\n"
              "%s batch_size=1 | beta=%g | file order | seed=42\n"
              "Max epochs: %d | learning_rate=%.*g\n"
              "Patience: %d | min_delta=%.*g | model: %s\n",
              DATA_PIXELS, config.hidden, DATA_CLASSES, config.data_path,
              training_samples, validation_samples, test_samples,
              config.momentum > 0.0 ? "Momentum" : "SGD", config.momentum,
              config.epochs, DBL_DECIMAL_DIG, config.learning_rate,
              config.patience, DBL_DECIMAL_DIG, config.min_delta, model_path) < 0 || fflush(stdout) != 0)
        goto output_error;

    // 每轮只训练训练掩码选中的样本，随后使用该轮末的固定参数验证。
    for(int epoch = 1; epoch <= config.epochs; epoch++)
    {
        // 先用 NaN 标记尚未产生有效损失，失败时不会把旧值误当本轮结果。
        double mean_loss = NAN;
        // 每个训练样本计算一次梯度，并沿保留下来的速度更新参数。
        clock_t training_started = clock();
        int samples = train_epoch_with_momentum(config.data_path, weight_in, weight_mid,
                                           bias_hid, bias_out, DATA_PIXELS, config.hidden,
                                           DATA_CLASSES, config.learning_rate, &mean_loss,
                                           training, expected_samples,
                                           config.momentum > 0.0 ? &momentum : NULL);
        // 训练计时包含读训练数据和更新，截止到验证开始之前。
        clock_t training_finished = clock();
        if(training_started == (clock_t)-1 || training_finished == (clock_t)-1 ||
           training_finished < training_started)
        {
            fprintf(stderr, "Training timer unavailable.\n");
            goto cleanup;
        }
        double training_seconds = (double)(training_finished - training_started) / CLOCKS_PER_SEC;
        // 核对处理数、损失和轮末参数；中途出错时终止并弃用部分更新的模型。
        if(samples != training_samples || !isfinite(mean_loss) || mean_loss < 0.0 ||
           !valid_network(weight_in, weight_mid, bias_hid, bias_out, config.hidden))
        {
            fprintf(stderr, "Epoch %d failed (data, memory or numerical error). "
                            "Discarding the partially updated model.\n", epoch);
            goto cleanup;
        }
        // 验证掩码与训练掩码互补；验证函数只做前向，不计算梯度或更新参数。
        double validation_loss = NAN, validation_accuracy = NAN;
        int evaluated = evaluate_dataset(config.data_path, weight_in, weight_mid,
                                          bias_hid, bias_out, DATA_PIXELS, config.hidden,
                                          DATA_CLASSES, validation, expected_samples,
                                          &validation_loss, &validation_accuracy);
        if(evaluated != validation_samples || !isfinite(validation_loss) ||
           validation_loss < 0.0 || !isfinite(validation_accuracy) ||
           validation_accuracy < 0.0 || validation_accuracy > 1.0)
        {
            fprintf(stderr, "Validation failed after epoch %d.\n", epoch);
            goto cleanup;
        }
        TrainDecision decision = {0};
        if(!train_control_update(&control, epoch, validation_loss, &decision))
        {
            fprintf(stderr, "Invalid training-control state after epoch %d.\n", epoch);
            goto cleanup;
        }
        if(decision.new_best)
        {
            ModelMetadata metadata = {
                .best_epoch = control.best_epoch, .max_epochs = config.epochs,
                .patience = config.patience, .seed = 42, .batch_size = 1,
                .training_samples = training_samples, .validation_samples = validation_samples,
                .learning_rate = config.learning_rate, .min_delta = config.min_delta,
                .validation_loss = validation_loss, .momentum = config.momentum
            };
            if(!model_snapshot_capture(&best_model, weight_in, weight_mid, bias_hid, bias_out) ||
               !model_save(model_path, &best_model, &metadata))
            {
                fprintf(stderr, "Could not save best model after epoch %d. Run failed; "
                                "any previous valid model file is retained.\n", epoch);
                exit_code = 5;
                goto cleanup;
            }
        }
        // 训练损失是各样本更新前的在线均值；验证损失来自同一个轮末冻结模型，时点不同。
        if(printf("Epoch %d/%d | online_train_loss=%.*g | validation_loss=%.*g | "
                  "validation_accuracy=%.12f%% | best_epoch=%d | no_progress=%d | train_seconds=%.6f\n",
                  epoch, config.epochs,
                  DBL_DECIMAL_DIG, mean_loss, DBL_DECIMAL_DIG, validation_loss,
                  validation_accuracy * 100.0, control.best_epoch, control.bad_epochs, training_seconds) < 0 ||
           fflush(stdout) != 0)
            goto output_error;
        if(decision.reason != TRAIN_CONTINUE) break;
    }
    /* A successful normal stop always evaluates the best validated model. */
    if(control.best_epoch == 0 ||
       !model_snapshot_restore(&best_model, weight_in, weight_mid, bias_hid, bias_out))
    {
        fprintf(stderr, "Could not restore the best validated model.\n");
        goto cleanup;
    }
    if(printf("Stopped: %s | epochs_completed=%d | best_epoch=%d | "
              "best_validation_loss=%.*g | model=%s\n",
              train_stop_reason_name(control.reason), control.epochs_completed,
              control.best_epoch, DBL_DECIMAL_DIG, control.best_loss, model_path) < 0 ||
       fflush(stdout) != 0)
        goto output_error;
    // 最终测试只执行一次，使用已恢复的最佳轮次参数。
    double test_loss = NAN, test_accuracy = NAN;
    int evaluated = evaluate_dataset(config.test_path, weight_in, weight_mid,
                                      bias_hid, bias_out, DATA_PIXELS, config.hidden,
                                      DATA_CLASSES, NULL, test_samples,
                                      &test_loss, &test_accuracy);
    if(evaluated != test_samples)
    {
        fprintf(stderr, "Final test evaluation failed.\n");
        goto cleanup;
    }
    // 测试评估成功后输出最终 Loss/准确率；准确率内部为 0～1，这里乘 100 显示为百分比。
    if(printf("Final test | samples=%d | test_loss=%.*g | test_accuracy=%.12f%%\n"
              "Training and final test complete. Best model file is retained after exit.\n",
              evaluated, DBL_DECIMAL_DIG, test_loss, test_accuracy * 100.0) < 0 ||
       fflush(stdout) != 0)
        goto output_error;
    // 只有训练、验证、最终测试和输出都成功，才把退出码改成 0。
    exit_code = 0;
    goto cleanup;

// 标准输出失败采用独立退出码，随后与其他路径共用释放逻辑。
output_error:
    fprintf(stderr, "Could not write console output.\n");
    exit_code = 5;
// 集中释放所有堆内存；free(NULL) 合法，因此部分初始化失败也可安全到达这里。
cleanup:
    momentum_release(&momentum);
    model_snapshot_release(&best_model);
    free(weight_in);
    free(weight_mid);
    free(bias_hid);
    free(bias_out);
    free(training);
    free(validation);
    return exit_code;
}
