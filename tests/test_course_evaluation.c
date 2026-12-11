/* Synthetic-data checks only. Never calls training/backward/update functions. */
#define main course_program_main
#include "../main.c"
#undef main
#include <assert.h>

#define FIXTURE "build/course_sgd/evaluation_fixture.csv"

static void write_row(FILE *fp, int label)
{
    assert(fprintf(fp, "%d", label) > 0);
    for(int i = 0; i < DATA_PIXELS; i++) assert(fputs(",0", fp) >= 0);
    assert(fputc('\n', fp) != EOF);
}

static void check_split(void)
{
    FILE *fp = fopen(FIXTURE, "wb");
    assert(fp != NULL);
    /* Unequal class sizes exercise quota rounding as well as stratification. */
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
            assert(training[row] <= 1 && validation[row] <= 1);
            assert(training[row] + validation[row] == 1);
            in_class += validation[row];
        }
        assert(in_class == counts[c] / 5 || in_class == counts[c] / 5 + 1);
        assert(in_class > 0 && in_class < counts[c]);
        total += in_class;
    }
    assert(row == samples && total == selected);
}

static void check_evaluation(void)
{
    FILE *fp = fopen(FIXTURE, "wb");
    assert(fp != NULL);
    write_row(fp, 0); write_row(fp, 1); write_row(fp, 0);
    assert(fclose(fp) == 0);
    double wi[DATA_PIXELS] = {0}, wm[DATA_CLASSES] = {0};
    double bh[1] = {0}, bo[DATA_CLASSES] = {0};
    unsigned char selected[3] = {1, 0, 1};
    double mean = -1.0, accuracy = -1.0;
    int count = evaluate_dataset(FIXTURE, wi, wm, bh, bo,
                                DATA_PIXELS, 1, DATA_CLASSES, selected, 3,
                                &mean, &accuracy);
    assert(count == 2 && fabs(mean - log(40.0)) < 1e-12 && accuracy == 1.0);
    count = evaluate_dataset(FIXTURE, wi, wm, bh, bo,
                             DATA_PIXELS, 1, DATA_CLASSES, NULL, 3,
                             &mean, &accuracy);
    assert(count == 3 && fabs(mean - log(40.0)) < 1e-12);
    assert(fabs(accuracy - 2.0 / 3.0) < 1e-12);
    for(int i = 0; i < DATA_PIXELS; i++) assert(wi[i] == 0.0);
    for(int i = 0; i < DATA_CLASSES; i++) assert(wm[i] == 0.0 && bo[i] == 0.0);
    assert(bh[0] == 0.0);

    mean = -7.0; accuracy = -9.0;
    /* A changed file length must fail without publishing partial metrics. */
    assert(evaluate_dataset(FIXTURE, wi, wm, bh, bo, DATA_PIXELS, 1,
                            DATA_CLASSES, NULL, 2, &mean, &accuracy) == -1);
    assert(mean == -7.0 && accuracy == -9.0);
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
    /* In binary mode Ctrl+Z must be rejected, rather than hide the next row. */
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
