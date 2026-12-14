/*用预设的验证损失序列检查最佳轮次的选择和提前停止条件。*/
#include "../train_control.h"
#include <assert.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

// 更新被拒绝时，训练状态和调用者原有的判断结果都应保持不变
static void rejected(TrainControl *s, int epoch, double loss)
{
    unsigned char before[sizeof(*s)];
    memcpy(before, s, sizeof(*s));
    TrainDecision d = {77, TRAIN_STOP_MAX_EPOCHS};
    assert(!train_control_update(s, epoch, loss, &d));
    assert(memcmp(before, s, sizeof(*s)) == 0);
    assert(d.new_best == 77 && d.reason == TRAIN_STOP_MAX_EPOCHS);
}

int main(void)
{
    // 固定学习率、仅训练一轮和余弦衰减的两个端点
    assert(learning_rate_at(0.1, 1.0, 3, 5) == 0.1);
    assert(learning_rate_at(0.1, 0.1, 1, 1) == 0.1);
    assert(learning_rate_at(0.1, 0.1, 1, 5) == 0.1);
    assert(fabs(learning_rate_at(0.1, 0.1, 3, 5) - 0.055) < 1e-12);
    assert(fabs(learning_rate_at(0.1, 0.1, 5, 5) - 0.01) < 1e-12);

    TrainControl s = {0};
    TrainDecision d = {0};
    assert(train_control_init(&s, 20, 3, 0.125));
    // 每轮损失只下降 0.0625，直到第四轮相对首轮的降幅超过 0.125 才将计数清零
    const double progress[] = {1.0, 0.9375, 0.875, 0.8125};
    for(int i = 0; i < 4; i++)
    {
        assert(train_control_update(&s, i + 1, progress[i], &d));
        assert(d.new_best && d.reason == TRAIN_CONTINUE);
    }
    assert(s.best_epoch == 4 && s.bad_epochs == 0 && s.reference_loss == 0.8125);
    // 损失持平或上升都不刷新最佳记录，连续三轮未达标后停止训练
    assert(train_control_update(&s, 5, 0.8125, &d) && !d.new_best);
    assert(train_control_update(&s, 6, 0.9, &d) && !d.new_best);
    assert(train_control_update(&s, 7, 0.85, &d) && !d.new_best);
    assert(d.reason == TRAIN_STOP_PATIENCE && s.best_epoch == 4 && s.bad_epochs == 3);
    // 已经决定停止后，下一轮即使损失更低也不能再更新状态
    rejected(&s, 8, 0.0);

    // 降幅恰好等于最小改善量时仍可刷新最佳记录，但等待计数不会清零
    assert(train_control_init(&s, 20, 3, 0.125));
    const double small[] = {1.0, 0.96875, 0.9375, 0.875};
    for(int i = 0; i < 4; i++) assert(train_control_update(&s, i + 1, small[i], &d));
    assert(d.reason == TRAIN_STOP_PATIENCE && d.new_best && s.best_epoch == 4);

    // 最小改善量为零时，损失持平仍不算改善，应保留较早的最佳轮次
    assert(train_control_init(&s, 10, 1, 0.0));
    assert(train_control_update(&s, 1, 0.5, &d) && s.bad_epochs == 0);
    assert(train_control_update(&s, 2, 0.5, &d) && !d.new_best);
    assert(d.reason == TRAIN_STOP_PATIENCE && s.best_epoch == 1);

    // 等待轮数为零时关闭提前停止，即使损失一直上升也要训练到轮数上限
    assert(train_control_init(&s, 3, 0, 1.0));
    assert(train_control_update(&s, 1, 1.0, &d));
    assert(train_control_update(&s, 2, 2.0, &d) && d.reason == TRAIN_CONTINUE);
    assert(train_control_update(&s, 3, 3.0, &d));
    assert(d.reason == TRAIN_STOP_MAX_EPOCHS && s.best_epoch == 1);
    assert(strcmp(train_stop_reason_name(d.reason), "max_epochs") == 0);

    // 只训练一轮时，首轮既是最佳轮次，也是最后一轮
    assert(train_control_init(&s, 1, 5, 0.0));
    assert(train_control_update(&s, 1, 0.0, &d) && d.new_best);
    assert(d.reason == TRAIN_STOP_MAX_EPOCHS && s.best_epoch == 1);

    // 检查轮次不连续、损失非法、输出地址为空和初始化参数越界等情况
    assert(train_control_init(&s, INT_MAX, 2, 0.0));
    rejected(&s, 0, 1.0);
    rejected(&s, 2, 1.0);
    rejected(&s, 1, NAN);
    rejected(&s, 1, INFINITY);
    rejected(&s, 1, -0.01);
    assert(!train_control_update(&s, 1, 1.0, NULL));
    assert(!train_control_update(NULL, 1, 1.0, &d));
    assert(!train_control_init(&s, 0, 1, 0.0));
    assert(!train_control_init(&s, 1, -1, 0.0));
    assert(!train_control_init(&s, 1, 1, NAN));
    assert(!train_control_init(&s, 1, 1, -0.1));
    assert(s.max_epochs == INT_MAX && s.epochs_completed == 0);
    puts("train_control: all synthetic sequence and boundary checks passed (no training)");
    return 0;
}
