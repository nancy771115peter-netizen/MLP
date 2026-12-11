/* Exercise only argument parsing. The renamed application entry is NOT run. */
#define main course_application_entry_not_called
#include "../main.c"
#undef main
#include <assert.h>

static Config defaults(void)
{
    Config config = {"unused-train", "unused-test", 32, 10, 0.01, 5, 0.0001, "models"};
    return config;
}

static void reject(char *option, char *value)
{
    Config config = defaults();
    char *args[] = {"test", option, value};
    assert(!parse_options(3, args, &config));
}

int main(void)
{
    Config config = defaults();
    char *args[] = {"test", "--epochs", "12", "--patience", "0", "--min-delta", "0",
                    "--model-dir", "custom-models"};
    assert(parse_options(9, args, &config));
    assert(config.epochs == 12 && config.patience == 0 && config.min_delta == 0.0);
    assert(strcmp(config.model_dir, "custom-models") == 0);
    char *upper[] = {"test", "--patience", "10000", "--min-delta", "1e-4"};
    assert(parse_options(5, upper, &config));
    assert(config.patience == 10000 && config.min_delta == 0.0001);
    reject("--patience", "-1");
    reject("--patience", "1.5");
    reject("--patience", "10001");
    reject("--patience", "9999999999999999999999999999");
    reject("--patience", "");
    reject("--min-delta", "-0.01");
    reject("--min-delta", "nan");
    reject("--min-delta", "inf");
    reject("--min-delta", "1e9999");
    reject("--min-delta", "1e-9999");
    reject("--min-delta", "0.001junk");
    reject("--min-delta", "");
    reject("--model-dir", "");
    char *duplicate[] = {"test", "--patience", "2", "--patience", "3"};
    assert(!parse_options(5, duplicate, &config));
    char *missing[] = {"test", "--model-dir"};
    assert(!parse_options(2, missing, &config));
    puts("training_options: parser boundaries passed (application entry never called)");
    return 0;
}
