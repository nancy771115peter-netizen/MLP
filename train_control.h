/*本文件记录每轮验证后的训练状态，用来判断是否保存模型以及何时停止训练。*/
#ifndef TRAIN_CONTROL_H
#define TRAIN_CONTROL_H

// 每轮验证后记录是否继续训练，若两种停止条件同时满足，优先记录提前停止
typedef enum {
    TRAIN_CONTINUE = 0,       // 继续训练
    TRAIN_STOP_PATIENCE,      // 连续未达标的轮数已达到上限
    TRAIN_STOP_MAX_EPOCHS     // 已完成规定的最大训练轮数
} TrainStopReason;

// 从训练开始到结束，始终用同一个结构体记录各轮的验证情况
typedef struct {
    int max_epochs, patience;                         // 最大训练轮数和允许连续等待的轮数
    double min_delta;                                 // 最小改善量，用参考损失与本轮损失之差判断
    int epochs_completed, best_epoch, bad_epochs;     // 已完成轮数、最佳轮次和连续未达标轮数
    double best_loss, reference_loss;                 // 前者用于选出最佳模型，后者用于判断是否提前停止
    TrainStopReason reason;                           // 是否继续训练及停止原因
} TrainControl;

// 主程序根据本轮的判断结果决定是否备份模型、是否开始下一轮
typedef struct {
    int new_best;                                     // 首轮或验证损失严格低于原来的最低值时为 1
    TrainStopReason reason;                           // 是否继续训练及停止原因
} TrainDecision;

// epoch 从 1 开始，最后一轮学习率为初始值的 final_ratio 倍，比例为 1 时不衰减
double learning_rate_at(double initial, double final_ratio, int epoch, int epochs);

// 设置最大训练轮数、等待轮数和最小改善量，等待轮数为 0 时关闭提前停止
// 初始化和更新成功时返回 1，参数有误时返回 0，保留原来的状态和输出
int train_control_init(TrainControl *state, int max_epochs,
                       int patience, double min_delta);

// 从第 1 轮开始，按顺序传入每轮完整的验证结果，停止后不再接受更新
// 首轮作为比较基准，以后只要损失更低就记录为最佳，相等时保留较早的一轮
// 参考损失减去本轮损失大于最小改善量时才更新参考值并清零，恰好相等时等待计数仍加一
int train_control_update(TrainControl *state, int epoch,
                         double validation_loss, TrainDecision *decision);

// 将本轮的训练状态转换为日志中使用的字符串
const char *train_stop_reason_name(TrainStopReason reason);

#endif
