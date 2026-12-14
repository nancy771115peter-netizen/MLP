/*用人工构造的样本检查分层划分和模型评估，整个测试不更新网络参数。*/
#include "../train.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <assert.h>

#define FIXTURE "build/course_sgd/evaluation_fixture.csv"

// 只改变类别编号，全部像素置零，使样本的内容不影响划分结果
static void write_row(FILE *fp, int label)
{
    assert(fprintf(fp, "%d", label) > 0);
    for(int i = 0; i < DATA_PIXELS; i++) assert(fputs(",0", fp) >= 0);
    assert(fputc('\n', fp) != EOF);
}

// 检查验证集总数、各类名额以及两组样本是否互不重叠
static void check_split(void)
{
    FILE *fp = fopen(FIXTURE, "wb");
    assert(fp != NULL);
    // 各类分别写入 10、11 或 12 条样本，检查各类名额取整后如何分配剩余名额
    for(int c = 0; c < DATA_CLASSES; c++)
        for(int j = 0; j < 10 + c % 3; j++) write_row(fp, c);
    assert(fclose(fp) == 0);
    Dataset data = {0};
    DataSplit split = {0}, again = {0};
    assert(load_dataset(FIXTURE, &data) && data.count < 500);
    srand(42);
    assert(split_dataset(&data, &split));
    srand(42);
    assert(split_dataset(&data, &again));
    assert(split.n_val == data.count / 5 && split.n_train + split.n_val == data.count);
    assert(split.split_id == again.split_id);
    assert(split.n_val == again.n_val && split.n_train == again.n_train);
    assert(!memcmp(split.training, again.training, split.n_train * sizeof(int)));
    assert(!memcmp(split.validation, again.validation, split.n_val * sizeof(int)));

    // 逐个编号核对样本覆盖情况，验证各类名额之和与取整规则
    int seen[500] = {0}, counts[DATA_CLASSES] = {0};
    for(int i = 0; i < split.n_train; i++)
    {
        int row = split.training[i];
        assert(row >= 0 && row < data.count);
        seen[row]++;
    }
    for(int i = 0; i < split.n_val; i++)
    {
        int row = split.validation[i];
        assert(row >= 0 && row < data.count);
        seen[row]++;
        counts[data.rows[row].label]++;
    }
    for(int i = 0; i < data.count; i++) assert(seen[i] == 1);
    for(int c = 0; c < DATA_CLASSES; c++)
    {
        int quota = (10 + c % 3) / 5;
        assert(counts[c] == quota || counts[c] == quota + 1);
    }
    release_split(&split);
    release_split(&again);
    release_dataset(&data);
}

// 全零模型的 40 类概率相等，程序应选编号最小的第 0 类
static void check_evaluation(void)
{
    FILE *fp = fopen(FIXTURE, "wb");
    assert(fp != NULL);
    write_row(fp, 0); write_row(fp, 1); write_row(fp, 0);
    assert(fclose(fp) == 0);
    Dataset data = {0};
    Network net = {0};
    assert(load_dataset(FIXTURE, &data) && data.count == 3);
    assert(network_create(&net, DATA_PIXELS, 1, DATA_CLASSES));
    int selected[] = {0, 2};
    double mean = -1.0, accuracy = -1.0;
    assert(evaluate_dataset(&net, &data, selected, 2, &mean, &accuracy) == 2);
    assert(fabs(mean - log(40.0)) < 1e-12 && accuracy == 1.0);
    assert(evaluate_dataset(&net, &data, NULL, 3, &mean, &accuracy) == 3);
    assert(fabs(mean - log(40.0)) < 1e-12 && fabs(accuracy - 2.0 / 3.0) < 1e-12);
    for(size_t i = 0; i < parameter_count(&net); i++) assert(net.storage[i] == 0.0);

    // 评估失败时保留调用者之前的结果
    mean = -7.0;
    accuracy = -9.0;
    assert(evaluate_dataset(&net, &data, NULL, 2, &mean, &accuracy) == -1);
    assert(evaluate_dataset(&net, &data, selected, 0, &mean, &accuracy) == -1);
    selected[1] = 3;
    assert(evaluate_dataset(&net, &data, selected, 2, &mean, &accuracy) == -1);
    net.bias_out[0] = NAN;
    assert(evaluate_dataset(&net, &data, NULL, 3, &mean, &accuracy) == -1);
    assert(mean == -7.0 && accuracy == -9.0);
    network_release(&net);
    release_dataset(&data);

    // 非法控制字符不能让读取过程提前结束，缓存也不应保留前面有效的行
    fp = fopen(FIXTURE, "wb");
    assert(fp);
    write_row(fp, 0);
    assert(fputc(0x1a, fp) != EOF);
    write_row(fp, 1);
    assert(fclose(fp) == 0);
    assert(!load_dataset(FIXTURE, &data) && !data.rows && data.count == 0);
}

int main(void)
{
    check_split();
    check_evaluation();
    puts("PASS: stratified split, deterministic membership, frozen-model evaluation, "
         "accuracy, invalid input and Ctrl+Z checks. No training executed.");
    return 0;
}
