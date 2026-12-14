/*用人工构造的样本检查分层划分和模型评估，整个测试不更新网络参数。*/
// 临时改名以便直接测试主程序中的内部函数，测试入口仍由本文件提供
#define main course_program_main
#include "../main.c"
#undef main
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
    int counts[DATA_CLASSES] = {0};
    int samples = count_samples(FIXTURE, counts);
    assert(samples > 0 && samples < 500);
    unsigned char training[500], validation[500], repeated[500], other[500];
    srand(42);
    int selected = make_split(FIXTURE, samples, counts, training, validation);
    assert(selected == samples / 5);
    // 重设同一个随机种子，逐项比较两次划分的结果
    srand(42);
    assert(make_split(FIXTURE, samples, counts, other, repeated) == selected);
    assert(memcmp(training, other, (size_t)samples) == 0);
    assert(memcmp(validation, repeated, (size_t)samples) == 0);
    int row = 0, total = 0;
    for(int c = 0; c < DATA_CLASSES; c++)
    {
        int in_class = 0;
        for(int j = 0; j < counts[c]; j++, row++)
        {
            // 同一条样本必须且只能属于训练集或验证集中的一组
            assert(training[row] <= 1 && validation[row] <= 1);
            assert(training[row] + validation[row] == 1);
            in_class += validation[row];
        }
        // 每一类至多多分一个验证名额，还要给训练集留出样本
        assert(in_class == counts[c] / 5 || in_class == counts[c] / 5 + 1);
        assert(in_class > 0 && in_class < counts[c]);
        total += in_class;
    }
    assert(row == samples && total == selected);
}

// 将权重和偏置全部置零，40 类概率相等，程序应选编号最小的第 0 类
static void check_evaluation(void)
{
    FILE *fp = fopen(FIXTURE, "wb");
    assert(fp != NULL);
    write_row(fp, 0); write_row(fp, 1); write_row(fp, 0);
    assert(fclose(fp) == 0);
    double wi[DATA_PIXELS] = {0}, wm[DATA_CLASSES] = {0};
    double bh[1] = {0}, bo[DATA_CLASSES] = {0};
    // 只选两条第 0 类的样本，预测应全部正确，每条损失等于 40 的自然对数
    unsigned char selected[3] = {1, 0, 1};
    double mean = -1.0, accuracy = -1.0;
    int count = evaluate_dataset(FIXTURE, wi, wm, bh, bo,
                                DATA_PIXELS, 1, DATA_CLASSES, selected, 3,
                                &mean, &accuracy);
    assert(count == 2 && fabs(mean - log(40.0)) < 1e-12 && accuracy == 1.0);
    // 去掉筛选标记后，三条样本中有两条属于第 0 类
    count = evaluate_dataset(FIXTURE, wi, wm, bh, bo,
                             DATA_PIXELS, 1, DATA_CLASSES, NULL, 3,
                             &mean, &accuracy);
    assert(count == 3 && fabs(mean - log(40.0)) < 1e-12);
    assert(fabs(accuracy - 2.0 / 3.0) < 1e-12);
    // 评估前后逐项核对权重和偏置，确保评估不会训练模型
    for(int i = 0; i < DATA_PIXELS; i++) assert(wi[i] == 0.0);
    for(int i = 0; i < DATA_CLASSES; i++) assert(wm[i] == 0.0 && bo[i] == 0.0);
    assert(bh[0] == 0.0);

    mean = -7.0; accuracy = -9.0;
    // 文件实际有三条样本，故意把总数写成两条，检查失败时原来的两个结果是否保留
    assert(evaluate_dataset(FIXTURE, wi, wm, bh, bo, DATA_PIXELS, 1,
                            DATA_CLASSES, NULL, 2, &mean, &accuracy) == -1);
    assert(mean == -7.0 && accuracy == -9.0);
    // 分别检查没有选中样本、标记超出范围和偏置无效的情况
    memset(selected, 0, sizeof(selected));
    assert(evaluate_dataset(FIXTURE, wi, wm, bh, bo, DATA_PIXELS, 1,
                            DATA_CLASSES, selected, 3, &mean, &accuracy) == -1);
    selected[0] = 2;
    assert(evaluate_dataset(FIXTURE, wi, wm, bh, bo, DATA_PIXELS, 1,
                            DATA_CLASSES, selected, 3, &mean, &accuracy) == -1);
    assert(mean == -7.0 && accuracy == -9.0);
    bo[0] = NAN;
    assert(evaluate_dataset(FIXTURE, wi, wm, bh, bo, DATA_PIXELS, 1,
                            DATA_CLASSES, NULL, 3, &mean, &accuracy) == -1);
    bo[0] = 0.0;

    fp = fopen(FIXTURE, "wb");
    assert(fp != NULL);
    write_row(fp, 0);
    assert(fputc(0x1a, fp) != EOF);
    write_row(fp, 1);
    assert(fclose(fp) == 0);
    // 插入的控制字符应被识别为非法数据，不能让程序提前结束读取并漏掉第二条样本
    assert(evaluate_dataset(FIXTURE, wi, wm, bh, bo, DATA_PIXELS, 1,
                            DATA_CLASSES, NULL, 1, &mean, &accuracy) == -1);
    assert(mean == -7.0 && accuracy == -9.0);
}

int main(void)
{
    check_split();
    check_evaluation();
    puts("PASS: stratified split, deterministic membership, frozen-model evaluation, "
         "accuracy, invalid input and Ctrl+Z checks. No training executed.");
    return 0;
}
