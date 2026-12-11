#ifndef TRAIN_CONTROL_H
#define TRAIN_CONTROL_H

typedef enum {
    TRAIN_CONTINUE = 0,
    TRAIN_STOP_PATIENCE,
    TRAIN_STOP_MAX_EPOCHS
} TrainStopReason;

typedef struct {
    int max_epochs, patience;
    double min_delta;
    int epochs_completed, best_epoch, bad_epochs;
    double best_loss, reference_loss;
    TrainStopReason reason;
} TrainControl;

typedef struct {
    int new_best;
    TrainStopReason reason;
} TrainDecision;

/* Return 1 on success, 0 on invalid input. Failed calls change no outputs.
 * patience=0 disables early stopping. min_delta is an absolute Loss change.
 * Feed only complete, validated epochs in consecutive order, starting at 1.
 * A strict new minimum updates best_epoch even without significant progress.
 * Significant progress is measured against the last significant reference.
 * Ties keep the earlier model. No updates are accepted after a stop decision. */
int train_control_init(TrainControl *state, int max_epochs,
                       int patience, double min_delta);
int train_control_update(TrainControl *state, int epoch,
                         double validation_loss, TrainDecision *decision);
const char *train_stop_reason_name(TrainStopReason reason);

#endif
