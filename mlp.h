#ifndef MLP_H
#define MLP_H
#define ARRAY_SIZE(a) (sizeof(a) / sizeof((a)[0]))

double loss(double *label, int size, double *predict);
double loss_from_logits(const double *logits, int size, int target);
int finite_array(const double *values, int size);
void init_weight(double *weight, int size);
void softmax(double *z, double *out, int size);
void apply_hidden_activation(double *z, double *a, int size);
/* Output pointer slots must be distinct and own no existing allocation.
 * Success transfers four allocations to the caller, who must free each one. */
int init_network(
    double **weight_in, double **weight_mid,
    double **bias_hid, double **bias_out,
    int size_in, int size_hid, int size_out);
void matrix_vector_multiply(
    double *A, int m, int n,
    double *x, double *y);
void forward_pass(
    double *in, int size_in,
    double *hid, double *hid_stim, int size_hid,
    double *out0, double *out, int size_out,
    double *weight_in, double *weight_mid,
    double *bias_hid, double *bias_out);
void calculate_hidden_delta(
    double *weight_next, double *delta_next,
    double *stim_curr, double *delta_curr,
    int size_curr, int size_next);
void backpropagate(
    double *label, double *out, double *in, double *hid_stim,
    double *weight_mid,
    double *delta_out, double *delta_hid,
    double *grad_mid, double *grad_in, double *grad_bias_hid, double *grad_bias_out,
    int size_out, int size_hid, int size_in);
void apply_gradient_update(
    double *weight, double *grad,
    int size, double learning_rate);

#endif // MLP_H
