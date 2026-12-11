#ifndef TRAIN_H
#define TRAIN_H

// 训练一轮，每 batch_size 个样本按平均梯度更新一次参数。
// batch_size == 1 时为逐样本 SGD；返回样本数，失败返回 -1。
// 成功时 mean_loss 为各样本在所属批次更新前的交叉熵均值，不是轮末评估。
// 空文件返回 0 且 mean_loss=0；调用者必须拒绝将空数据当作成功训练。
// 失败返回 -1 时不写 mean_loss，调用者不得使用旧值或继续使用部分更新模型。
// 当前 CSV 格式要求 size_in == DATA_PIXELS，size_out == DATA_CLASSES。
// 失败前已经完成的批次更新不会撤销。
int train_epoch(
    const char *data_path,
    double *weight_in, double *weight_mid,
    double *bias_hid, double *bias_out,
    int size_in, int size_hid, int size_out,
    int batch_size, double learning_rate,
    double *mean_loss);

/* selected has row_count entries matching CSV sample order: 1=train, 0=skip.
 * The file must still contain exactly row_count valid samples.
 * Other success/failure rules are the same as train_epoch. */
int train_epoch_selected(
    const char *data_path,
    double *weight_in, double *weight_mid,
    double *bias_hid, double *bias_out,
    int size_in, int size_hid, int size_out,
    int batch_size, double learning_rate, double *mean_loss,
    const unsigned char *selected, int row_count);

/* 速度与四组参数一一对应；训练开始前清零，跨样本和轮次保留。
 * 调用者独占 storage，并在任何退出路径释放它。 */
typedef struct {
    double *storage;
    int hidden_size;
    double coefficient;
} MomentumState;

int momentum_init(MomentumState *state, int hidden_size, double coefficient);
void momentum_release(MomentumState *state);

int train_epoch_with_momentum(
    const char *data_path,
    double *weight_in, double *weight_mid, double *bias_hid, double *bias_out,
    int size_in, int size_hid, int size_out, double learning_rate, double *mean_loss,
    const unsigned char *selected, int row_count, MomentumState *momentum);

/* Forward-only evaluation with a frozen model. selected==NULL evaluates all
 * rows; otherwise 1=evaluate, 0=skip. Returns evaluated count, or -1 on error
 * (including an empty selection). Outputs are written only on success.
 * accuracy is the fraction correct in [0,1]. The model is never updated. */
int evaluate_dataset(
    const char *data_path,
    double *weight_in, double *weight_mid,
    double *bias_hid, double *bias_out,
    int size_in, int size_hid, int size_out,
    const unsigned char *selected, int row_count,
    double *mean_loss, double *accuracy);

#endif // TRAIN_H
