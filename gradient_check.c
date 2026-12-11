/* Check the actual C backpropagation against centered finite differences. */
#include "mlp.h"
#include <math.h>
#include <stdio.h>

enum { INPUT_COUNT = 4, HIDDEN_COUNT = 3, CLASS_COUNT = 3 };

typedef struct {
    double weight_in[HIDDEN_COUNT * INPUT_COUNT];
    double weight_mid[CLASS_COUNT * HIDDEN_COUNT];
    double bias_hidden[HIDDEN_COUNT];
    double bias_out[CLASS_COUNT];
} Network;

static double evaluate_loss(Network *network, double *pixels, int target)
{
    double hidden[HIDDEN_COUNT], activation[HIDDEN_COUNT];
    double logits[CLASS_COUNT], probabilities[CLASS_COUNT];
    forward_pass(pixels, INPUT_COUNT, hidden, activation, HIDDEN_COUNT,
                 logits, probabilities, CLASS_COUNT, network->weight_in,
                 network->weight_mid, network->bias_hidden, network->bias_out);
    return loss_from_logits(logits, CLASS_COUNT, target);
}

int main(void)
{
    /* Fixed, nonzero weights and signed inputs exercise the chain rule at both layers. */
    Network network = {
        {0.13, -0.21, 0.08, 0.03, -0.14, 0.11, -0.17, 0.19, 0.07, -0.05, 0.22, -0.16},
        {0.20, -0.18, 0.16, -0.11, 0.28, -0.19, 0.03, 0.12, -0.07},
        {0.02, -0.03, 0.05}, {0.06, -0.02, 0.04}
    };
    double cases[CLASS_COUNT][INPUT_COUNT] = {
        {0.2, -0.5, 0.7, 0.9}, {-0.8, 0.3, 0.6, -0.1}, {0.4, 0.1, -0.3, -0.6}
    };
    double epsilon = 1e-5, absolute_tolerance = 1e-8, relative_tolerance = 1e-6;
    int checked = 0, failures = 0;
    puts("sample,target,group,index,epsilon,analytical,numerical,absolute_error,relative_error,passed");
    for(int target = 0; target < CLASS_COUNT; target++)
    {
        double *pixels = cases[target];
        double hidden[HIDDEN_COUNT], activation[HIDDEN_COUNT], delta_hidden[HIDDEN_COUNT];
        double logits[CLASS_COUNT], probabilities[CLASS_COUNT], delta_out[CLASS_COUNT];
        double labels[CLASS_COUNT] = {0};
        Network gradients;
        labels[target] = 1.0;

        /* Calculate all analytical gradients with the unperturbed network. */
        forward_pass(pixels, INPUT_COUNT, hidden, activation, HIDDEN_COUNT,
                     logits, probabilities, CLASS_COUNT, network.weight_in,
                     network.weight_mid, network.bias_hidden, network.bias_out);
        backpropagate(labels, probabilities, pixels, activation, network.weight_mid,
                      delta_out, delta_hidden, gradients.weight_mid, gradients.weight_in,
                      gradients.bias_hidden, gradients.bias_out, CLASS_COUNT,
                      HIDDEN_COUNT, INPUT_COUNT);
        double *parameters[] = {
            network.weight_in, network.weight_mid, network.bias_hidden, network.bias_out
        };
        double *analytical[] = {
            gradients.weight_in, gradients.weight_mid, gradients.bias_hidden, gradients.bias_out
        };
        const char *group_names[] = {"W1", "W2", "b1", "b2"};
        int lengths[] = {HIDDEN_COUNT * INPUT_COUNT, CLASS_COUNT * HIDDEN_COUNT,
                         HIDDEN_COUNT, CLASS_COUNT};
        for(size_t group = 0; group < ARRAY_SIZE(parameters); group++)
        {
            for(int index = 0; index < lengths[group]; index++)
            {
                /* Perturb one coordinate and restore it before testing another. */
                double *parameter = &parameters[group][index];
                double previous = *parameter;
                *parameter = previous + epsilon;
                double loss_plus = evaluate_loss(&network, pixels, target);
                *parameter = previous - epsilon;
                double loss_minus = evaluate_loss(&network, pixels, target);
                *parameter = previous;
                double numerical = (loss_plus - loss_minus) / (2.0 * epsilon);
                double exact = analytical[group][index];
                double difference = fabs(exact - numerical);
                double scale = fabs(exact) + fabs(numerical);
                double relative_error = difference / fmax(1e-12, scale);
                /* The absolute tolerance covers derivatives close to zero. */
                int passed = isfinite(exact) && isfinite(numerical) &&
                    difference <= absolute_tolerance + relative_tolerance * scale;
                printf("%d,%d,%s,%d,%.17g,%.17g,%.17g,%.17g,%.17g,%d\n",
                       target + 1, target, group_names[group], index, epsilon,
                       exact, numerical, difference, relative_error, passed);
                checked++;
                if(!passed) failures++;
            }
        }
    }
    fprintf(stderr, "%d gradients checked, %d failures.\n", checked, failures);
    return failures != 0 || fflush(stdout) != 0 || ferror(stdout);
}
