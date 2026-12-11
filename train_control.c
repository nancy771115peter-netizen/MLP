#include "train_control.h"
#include <math.h>
#include <stddef.h>

int train_control_init(TrainControl *state, int max_epochs,
                       int patience, double min_delta)
{
    if(state == NULL || max_epochs <= 0 || patience < 0 ||
       !isfinite(min_delta) || min_delta < 0.0)
        return 0;
    TrainControl initial = {0};
    initial.max_epochs = max_epochs;
    initial.patience = patience;
    initial.min_delta = min_delta;
    *state = initial;
    return 1;
}

int train_control_update(TrainControl *state, int epoch,
                         double validation_loss, TrainDecision *decision)
{
    if(state == NULL || decision == NULL || !isfinite(validation_loss) ||
       validation_loss < 0.0 || state->max_epochs <= 0 ||
       state->patience < 0 || !isfinite(state->min_delta) ||
       state->min_delta < 0.0 || state->epochs_completed < 0 ||
       state->epochs_completed >= state->max_epochs ||
       state->reason != TRAIN_CONTINUE || epoch != state->epochs_completed + 1)
        return 0;

    TrainControl next = *state;
    TrainDecision result = {0, TRAIN_CONTINUE};
    result.new_best = next.best_epoch == 0 || validation_loss < next.best_loss;
    if(next.best_epoch == 0 || next.reference_loss - validation_loss > next.min_delta)
    {
        next.reference_loss = validation_loss;
        next.bad_epochs = 0;
    }
    else
        next.bad_epochs++;
    if(result.new_best)
    {
        next.best_epoch = epoch;
        next.best_loss = validation_loss;
    }
    next.epochs_completed = epoch;
    if(next.patience > 0 && next.bad_epochs >= next.patience)
        next.reason = TRAIN_STOP_PATIENCE;
    else if(epoch == next.max_epochs)
        next.reason = TRAIN_STOP_MAX_EPOCHS;
    result.reason = next.reason;
    *state = next;
    *decision = result;
    return 1;
}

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
