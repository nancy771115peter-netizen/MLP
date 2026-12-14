/*只测试命令行参数解析，临时改名后的主程序入口不会执行。*/
#define main course_application_entry_not_called
#include "../main.c"
#undef main
#include <assert.h>

// 为每项检查单独准备初始配置，避免前一次解析影响后一次
static Config defaults(void)
{
    Config config = {"unused-train", "unused-test", 32, 10, 0.01, 5, 0.0001, "models", .final_ratio = 1.0};
    return config;
}

// 构造只包含一个选项和一个参数值的命令行，确认解析函数拒绝它
static void reject(char *option, char *value)
{
    Config config = defaults();
    char *args[] = {"test", option, value};
    assert(!parse_options(3, args, &config));
}

int main(void)
{
    Config config = defaults();
    // 同时设置多个选项，检查等待轮数和最小改善量能否设为零
    char *args[] = {"test", "--epochs", "12", "--patience", "0", "--min-delta", "0",
                    "--model-dir", "custom-models"};
    assert(parse_options(9, args, &config));
    assert(config.epochs == 12 && config.patience == 0 && config.min_delta == 0.0);
    assert(strcmp(config.model_dir, "custom-models") == 0);
    // 等待轮数取允许的上限，最小改善量用科学计数法表示
    char *upper[] = {"test", "--patience", "10000", "--min-delta", "1e-4"};
    assert(parse_options(5, upper, &config));
    assert(config.patience == 10000 && config.min_delta == 0.0001);
    // 等待轮数必须是允许范围内的非负整数
    reject("--patience", "-1");
    reject("--patience", "1.5");
    reject("--patience", "10001");
    reject("--patience", "9999999999999999999999999999");
    reject("--patience", "");
    // 最小改善量必须是有限的非负数，不能溢出、下溢或带有多余字符
    reject("--min-delta", "-0.01");
    reject("--min-delta", "nan");
    reject("--min-delta", "inf");
    reject("--min-delta", "1e9999");
    reject("--min-delta", "1e-9999");
    reject("--min-delta", "0.001junk");
    reject("--min-delta", "");
    // 模型目录不能为空，同一选项不能重复，也不能省略选项后的值
    reject("--model-dir", "");
    char *duplicate[] = {"test", "--patience", "2", "--patience", "3"};
    assert(!parse_options(5, duplicate, &config));
    char *missing[] = {"test", "--model-dir"};
    assert(!parse_options(2, missing, &config));
    puts("training_options: parser boundaries passed (application entry never called)");
    return 0;
}
