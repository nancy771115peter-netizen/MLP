/*本文件用带动量的逐样本随机梯度下降训练单隐藏层网络，
根据每轮的验证损失选出最佳模型，再用独立测试集计算识别准确率。*/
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
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define MAX_EPOCHS 10000
#define SPLIT_SEED 42

/*——————————————训练参数设置——————————————*/
typedef struct
{
    const char *data_path, *test_path;   // 原训练文件和独立测试文件
    const char *model_dir, *evaluate;    // 输出目录和单独评估时的模型路径
    int hidden, epochs;                  // 隐藏层宽度和最大轮数
    double learning_rate, final_ratio;   // 初始学习率和末轮比例
    int patience;                        // 连续未达标的轮数上限，零表示关闭早停
    double min_delta;                    // 重置等待计数所需的最小损失降幅
    int batch_size;                      // 每批样本数，1 表示逐样本更新
    double momentum;                     // 动量系数，为零时无历史速度
    int seed, shuffle, xavier;           // 训练种子、是否洗牌、是否按层宽初始化
    double augmentation;                 // 训练图像的变换幅度
    int validation_only;                 // 调参时跳过测试文件
} Config;

// 两组设置只改变参数，后续共用同一个训练入口。显式传入的选项优先
static Config defaults(int tuned)
{
    Config config = {
        .data_path = "dataset/train.csv", .test_path = "dataset/test.csv",
        .model_dir = "models", .hidden = 32, .epochs = 10, .learning_rate = 0.01,
        .patience = 5, .min_delta = 0.0001, .final_ratio = 1.0, .batch_size = 1, .momentum = 0.9
    };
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
    }
    return config;
}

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
           "  --validation-only 1   Skip the test file during tuning\n"
           "  --evaluate MODEL      Only evaluate a saved model on --test-dataset\n"
           "Split seed 42, stratified 80/20. Default: file order and fixed rate.\n",
           program, MODEL_MAX_HIDDEN, MAX_EPOCHS);
}

// 一个选项只填写一种目标地址，整数和实数的允许范围与选项名写在同一处
typedef struct
{
    const char *name;
    const char **path;
    int *integer;
    double *real;
    double minimum, maximum;
} Option;

static int set_option(const Option *option, const char *text)
{
    if(!*text) return 0;
    if(option->path)
    {
        *option->path = text;
        return 1;
    }
    errno = 0;
    char *end;
    if(option->integer)
    {
        // 样本数、轮数和随机种子只接受非负十进制整数
        for(const char *p = text; *p; p++)
            if(*p < '0' || *p > '9') return 0;
        unsigned long value = strtoul(text, &end, 10);
        if(errno == ERANGE || *end || value < option->minimum || value > option->maximum)
            return 0;
        *option->integer = (int)value;
        return 1;
    }
    double value = strtod(text, &end);
    if(errno == ERANGE || end == text || *end || !isfinite(value) ||
       value < option->minimum || value > option->maximum) return 0;
    *option->real = value;
    return 1;
}

static int parse_options(int argc, char **argv, Config *c)
{
    const Option options[] = {
        {"--dataset", .path = &c->data_path},
        {"--test-dataset", .path = &c->test_path},
        {"--model-dir", .path = &c->model_dir},
        {"--evaluate", .path = &c->evaluate},
        {"--hidden", .integer = &c->hidden, .minimum = 1, .maximum = MODEL_MAX_HIDDEN},
        {"--epochs", .integer = &c->epochs, .minimum = 1, .maximum = MAX_EPOCHS},
        {"--momentum", .real = &c->momentum, .maximum = nextafter(1.0, 0.0)},
        {"--patience", .integer = &c->patience, .maximum = MAX_EPOCHS},
        {"--train-seed", .integer = &c->seed, .maximum = INT_MAX},
        {"--shuffle", .integer = &c->shuffle, .maximum = 1},
        {"--xavier", .integer = &c->xavier, .maximum = 1},
        {"--validation-only", .integer = &c->validation_only, .maximum = 1},
        {"--learning-rate", .real = &c->learning_rate, .minimum = DBL_TRUE_MIN, .maximum = DBL_MAX},
        {"--min-delta", .real = &c->min_delta, .maximum = DBL_MAX},
        {"--augment", .real = &c->augmentation, .maximum = 2},
        {"--final-ratio", .real = &c->final_ratio, .minimum = DBL_TRUE_MIN, .maximum = 1}
    };
    int seen[ARRAY_SIZE(options)] = {0};
    int training_options = 0;
    for(int i = 1; i < argc; i += 2)
    {
        size_t j = 0;
        while(j < ARRAY_SIZE(options) && strcmp(argv[i], options[j].name) != 0) j++;
        if(j == ARRAY_SIZE(options) || i + 1 >= argc)
        {
            fprintf(stderr, "Unknown option or missing value: %s\n", argv[i]);
            return 0;
        }
        if(seen[j])
        {
            fprintf(stderr, "Duplicate option: %s\n", argv[i]);
            return 0;
        }
        seen[j] = 1;
        if(!set_option(&options[j], argv[i + 1]))
        {
            fprintf(stderr, "Invalid value for %s: %s\n", argv[i], argv[i+1]);
            return 0;
        }
        // 独立评测只接受模型路径和测试集路径，不依赖选项在表中的位置
        if(options[j].path != &c->evaluate && options[j].path != &c->test_path)
            training_options = 1;
    }
    return !c->evaluate || !training_options;
}

/*——————————————训练与验证——————————————*/
// 当前网络和最佳模型各有独立的参数空间。训练结束时直接使用最佳模型做测试
static int fit(const Config *c, int test_samples, Network *best)
{
    Dataset data = {0};
    DataSplit split = {0};
    Network net = {0};
    Trainer trainer = {0};
    TrainControl control = {0};
    char path[MODEL_PATH_CAPACITY];
    int status = 3;
    if(!load_dataset(c->data_path, &data)) return 2;

    // 固定分层划分。训练种子为 0 时延续抽样后的随机数序列，便于复现原实验
    srand(SPLIT_SEED);
    if(!split_dataset(&data, &split))
    {
        fprintf(stderr, "Could not create the stratified validation split.\n");
        goto cleanup;
    }
    if(c->seed) srand((unsigned)c->seed);
    int seed = c->seed ? c->seed : SPLIT_SEED;
    if(!network_create(&net, DATA_PIXELS, c->hidden, DATA_CLASSES) ||
       !network_create(best, DATA_PIXELS, c->hidden, DATA_CLASSES))
    {
        fprintf(stderr, "Could not allocate network parameters.\n");
        goto cleanup;
    }
    init_weights(&net, c->xavier);
    if(!trainer_init(&trainer, &net, c->batch_size, c->momentum, seed) ||
       !train_control_init(&control, c->epochs, c->patience, c->min_delta))
    {
        fprintf(stderr, "Could not initialize training.\n");
        goto cleanup;
    }
    if(!model_create_run(c->model_dir, path, sizeof(path)))
    {
        fprintf(stderr, "Cannot create model directory under: %s\n", c->model_dir);
        status = 5;
        goto cleanup;
    }
    if(printf("MLP %d -> %d -> %d | tanh / Softmax / cross entropy\n"
              "Dataset: %s\nTrain: %d | validation: %d | test: %d\n"
              "%s batch_size=%d | beta=%g\n"
              "Max epochs: %d | learning_rate=%.*g\n"
              "Patience: %d | min_delta=%.*g | model: %s\n"
              "Split id=%016llx | train_seed=%d | shuffle=%d | xavier=%d | augment=%g | final_ratio=%g\n",
              DATA_PIXELS, c->hidden, DATA_CLASSES, c->data_path,
              split.n_train, split.n_val, test_samples,
              c->momentum > 0 ? "Momentum" : "SGD", c->batch_size, c->momentum,
              c->epochs, DBL_DECIMAL_DIG, c->learning_rate,
              c->patience, DBL_DECIMAL_DIG, c->min_delta, path,
              (unsigned long long)split.split_id, c->seed, c->shuffle, c->xavier,
              c->augmentation, c->final_ratio) < 0 || fflush(stdout) != 0)
        goto output_error;

    for(int epoch = 1; epoch <= c->epochs; epoch++)
    {
        // 训练耗时包含取样、增强、传播和参数更新，验证和保存不计在内
        double rate = learning_rate_at(c->learning_rate, c->final_ratio, epoch, c->epochs);
        double loss, val_loss, accuracy;
        clock_t start = clock();
        int samples = train_epoch(&trainer, &data, &split, c->shuffle, c->augmentation, rate, &loss);
        clock_t end = clock();
        if(start == (clock_t) -1 || end == (clock_t) -1 || end < start)
        {
            fprintf(stderr, "Training timer unavailable.\n");
            goto cleanup;
        }
        double seconds = (double)(end - start) / CLOCKS_PER_SEC;
        if(samples != split.n_train)
        {
            fprintf(stderr, "Training failed at epoch %d. Discarding partial updates.\n", epoch);
            goto cleanup;
        }

        // 轮末冻结参数，按验证损失选择最佳模型。最小改善量只影响早停计数
        TrainDecision decision;
        if(evaluate_dataset(&net, &data, split.validation, split.n_val, &val_loss, &accuracy) != split.n_val ||
           !train_control_update(&control, epoch, val_loss, &decision) ||
           (decision.new_best && !network_copy(best, &net)))
        {
            fprintf(stderr, "Validation or checkpoint failed at epoch %d.\n", epoch);
            goto cleanup;
        }
        if(printf("Epoch %d/%d | online_train_loss=%.*g | validation_loss=%.*g | "
                  "validation_accuracy=%.12f%% | best_epoch=%d | no_progress=%d | train_seconds=%.6f | rate=%.12g\n",
                  epoch, c->epochs, DBL_DECIMAL_DIG, loss, DBL_DECIMAL_DIG, val_loss,
                  accuracy * 100.0, control.best_epoch, control.bad_epochs, seconds, rate) < 0 ||
                fflush(stdout) != 0)
            goto output_error;
        if(decision.reason != TRAIN_CONTINUE) break;
    }

    // 只在正常结束时写一次最佳模型。元数据和权重必须来自同一轮
    ModelMetadata metadata =
    {
        .best_epoch = control.best_epoch, .max_epochs = c->epochs,
        .patience = c->patience, .seed = seed, .batch_size = c->batch_size,
        .training_samples = split.n_train, .validation_samples = split.n_val,
        .learning_rate = c->learning_rate, .min_delta = c->min_delta,
        .validation_loss = control.best_loss, .momentum = c->momentum
    };
    if(!model_save(path, best, &metadata))
    {
        fprintf(stderr, "Cannot save validation checkpoint: %s\n", path);
        status = 5;
        goto cleanup;
    }
    if(printf("Stopped: %s | epochs_completed=%d | best_epoch=%d | "
              "best_validation_loss=%.*g | model=%s\n",
              train_stop_reason_name(control.reason), control.epochs_completed,
              control.best_epoch, DBL_DECIMAL_DIG, control.best_loss, path) < 0 ||
            fflush(stdout) != 0)
        goto output_error;
    status = 0;
    goto cleanup;

output_error:
    fprintf(stderr, "Could not write console output.\n");
    status = 5;
cleanup:
    trainer_release(&trainer);
    network_release(&net);
    release_split(&split);
    release_dataset(&data);
    return status;
}

/*——————————————程序入口和独立测试——————————————*/
// 新训练的最佳模型和从文件读回的模型共用这一条测试路径
static int test_model(const Network *model, const Dataset *test)
{
    double loss, accuracy;
    int count = evaluate_dataset(model, test, NULL, test->count, &loss, &accuracy);
    if(count != test->count)
    {
        fprintf(stderr, "Final test evaluation failed.\n");
        return 3;
    }
    if(printf("Final test | samples=%d | test_loss=%.*g | test_accuracy=%.12f%%\n",
              count, DBL_DECIMAL_DIG, loss, accuracy * 100.0) < 0 || fflush(stdout) != 0)
        return 5;
    return 0;
}

int main(int argc, char **argv)
{
    if(argc == 2 && strcmp(argv[1], "--help") == 0)
    {
        print_usage(argv[0]);
        return fflush(stdout) == 0 && !ferror(stdout) ? 0 : 5;
    }
    int tuned = argc > 1 && strcmp(argv[1], "--tuned") == 0;
    Config config = defaults(tuned);
    if(tuned)
    {
        // 跳过首个预设开关，后续参数仍按选项名、选项值成对解析
        --argc;
        ++argv;
    }
    if(!parse_options(argc, argv, &config) || (tuned && config.evaluate))
    {
        fprintf(stderr, "Use --help for the available options.\n");
        return 2;
    }
    Dataset test = {0};
    Network best = {0};
    int status = 0;
    // 调参时不打开测试文件。正常运行先确认测试文件可读，fit 只接收样本数
    if(!config.validation_only && !load_dataset(config.test_path, &test)) return 2;
    if(config.evaluate)
    {
        ModelMetadata metadata;
        if(!model_load(config.evaluate, &best, &metadata))
        {
            fprintf(stderr, "Invalid model: %s\n", config.evaluate);
            status = 2;
        }
    }
    else
        status = fit(&config, test.count, &best);

    if(status == 0 && !config.validation_only)
        status = test_model(&best, &test);
    network_release(&best);
    release_dataset(&test);
    return status;
}
