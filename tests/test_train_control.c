/* Synthetic metric sequences only: no network, CSV, backward pass or update. */
#include "../train_control.h"
#include <assert.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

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
    TrainControl s = {0};
    TrainDecision d = {0};
    assert(train_control_init(&s, 20, 3, 0.125));
    /* Sub-threshold improvements accumulate against a fixed reference. */
    const double progress[] = {1.0, 0.9375, 0.875, 0.8125};
    for(int i = 0; i < 4; i++)
    {
        assert(train_control_update(&s, i + 1, progress[i], &d));
        assert(d.new_best && d.reason == TRAIN_CONTINUE);
    }
    assert(s.best_epoch == 4 && s.bad_epochs == 0 && s.reference_loss == 0.8125);
    assert(train_control_update(&s, 5, 0.8125, &d) && !d.new_best);
    assert(train_control_update(&s, 6, 0.9, &d) && !d.new_best);
    assert(train_control_update(&s, 7, 0.85, &d) && !d.new_best);
    assert(d.reason == TRAIN_STOP_PATIENCE && s.best_epoch == 4 && s.bad_epochs == 3);
    rejected(&s, 8, 0.0);

    /* Equality with min_delta does not reset patience, but can be a new best. */
    assert(train_control_init(&s, 20, 3, 0.125));
    const double small[] = {1.0, 0.96875, 0.9375, 0.875};
    for(int i = 0; i < 4; i++) assert(train_control_update(&s, i + 1, small[i], &d));
    assert(d.reason == TRAIN_STOP_PATIENCE && d.new_best && s.best_epoch == 4);

    assert(train_control_init(&s, 10, 1, 0.0));
    assert(train_control_update(&s, 1, 0.5, &d) && s.bad_epochs == 0);
    assert(train_control_update(&s, 2, 0.5, &d) && !d.new_best);
    assert(d.reason == TRAIN_STOP_PATIENCE && s.best_epoch == 1);

    assert(train_control_init(&s, 3, 0, 1.0));
    assert(train_control_update(&s, 1, 1.0, &d));
    assert(train_control_update(&s, 2, 2.0, &d) && d.reason == TRAIN_CONTINUE);
    assert(train_control_update(&s, 3, 3.0, &d));
    assert(d.reason == TRAIN_STOP_MAX_EPOCHS && s.best_epoch == 1);
    assert(strcmp(train_stop_reason_name(d.reason), "max_epochs") == 0);

    assert(train_control_init(&s, 1, 5, 0.0));
    assert(train_control_update(&s, 1, 0.0, &d) && d.new_best);
    assert(d.reason == TRAIN_STOP_MAX_EPOCHS && s.best_epoch == 1);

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
