/*本文件计算每轮学习率，根据验证损失记录最佳轮次，并判断何时结束训练。*/
#include "train_control.h"
#include <math.h>
#include <stddef.h>

// 将 1 到 epochs 轮映射到 0 到圆周率。只训练一轮或关闭衰减时始终用初始学习率
double learning_rate_at(double initial, double final_ratio, int epoch, int epochs)
{
    if(epochs == 1 || final_ratio == 1.0) return initial;
    double angle = 3.141592653589793 * (epoch - 1) / (epochs - 1);
    return initial * (final_ratio + (1 - final_ratio) * (1 + cos(angle)) / 2);
}

// 初始化训练轮数上限、允许连续未达标的轮数和最小改善量
int train_control_init(TrainControl *state, int max_epochs,
                       int patience, double min_delta)
{
    // 训练轮数上限必须为正，等待轮数和最小改善量可以为零
    if(state == NULL || max_epochs <= 0 || patience < 0 ||
       !isfinite(min_delta) || min_delta < 0.0)
        return 0;
    // 已完成轮数、最佳轮次和连续未达标的轮数都从零开始
    TrainControl initial = {0};
    initial.max_epochs = max_epochs;
    initial.patience = patience;
    initial.min_delta = min_delta;
    *state = initial;
    return 1;
}

// 每轮验证结束后，判断是否保存当前模型以及是否继续训练
int train_control_update(TrainControl *state, int epoch,
                         double validation_loss, TrainDecision *decision)
{
    // 检查验证损失和训练状态，只接受紧接上一轮的结果，防止重复计数
    if(state == NULL || decision == NULL || !isfinite(validation_loss) ||
       validation_loss < 0.0 || state->max_epochs <= 0 ||
       state->patience < 0 || !isfinite(state->min_delta) ||
       state->min_delta < 0.0 || state->epochs_completed < 0 ||
       state->epochs_completed >= state->max_epochs ||
       state->reason != TRAIN_CONTINUE || epoch != state->epochs_completed + 1)
        return 0;

    // 先在副本上计算本轮结果，最后一起写回训练状态和判断结果
    TrainControl next = *state;
    TrainDecision result = {0, TRAIN_CONTINUE};
    // 首轮直接记为最佳，以后只要验证损失更小就标记为新的最佳轮次
    result.new_best = next.best_epoch == 0 || validation_loss < next.best_loss;
    // 首轮确立参考损失，以后只有参考损失减去本轮损失大于最小改善量时才清零
    if(next.best_epoch == 0 || next.reference_loss - validation_loss > next.min_delta)
    {
        // 更新参考损失，下一轮从这个值开始比较
        next.reference_loss = validation_loss;
        next.bad_epochs = 0;
    }
    else
        // 保持参考损失不变，让多轮的小幅下降可以累积，降幅恰好等于阈值也记为未达标
        next.bad_epochs++;
    // 即使降幅还不够重置计数，只要损失创下新低，也要记录这轮模型
    if(result.new_best)
    {
        next.best_epoch = epoch;
        next.best_loss = validation_loss;
    }
    // 记录本轮已经完成，下一次只接受下一轮的验证结果
    next.epochs_completed = epoch;
    // 等待轮数设为零时关闭提前停止，仍按最大轮数结束训练
    if(next.patience > 0 && next.bad_epochs >= next.patience)
        next.reason = TRAIN_STOP_PATIENCE;
    // 两种停止条件同时满足时，优先记录提前停止的原因
    else if(epoch == next.max_epochs)
        next.reason = TRAIN_STOP_MAX_EPOCHS;
    // 将新状态和本轮决定一起交给调用者，最后一轮也可能是最佳轮次
    result.reason = next.reason;
    *state = next;
    *decision = result;
    return 1;
}

// 把停止原因转换成训练日志使用的字符串
const char *train_stop_reason_name(TrainStopReason reason)
{
    switch(reason)
    {
    case TRAIN_CONTINUE: return "continue";
    case TRAIN_STOP_PATIENCE: return "patience";
    case TRAIN_STOP_MAX_EPOCHS: return "max_epochs";
    }
    return "invalid";
}
