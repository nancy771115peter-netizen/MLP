/*本文件用中心差分逐项校验反向传播得到的权重梯度和偏置梯度。*/
#include "mlp.h"
#include <math.h>
#include <stdio.h>

// 用小网络遍历全部 27 个参数，三条样本共校验 81 次
enum { INPUT_COUNT = 4, HIDDEN_COUNT = 3, CLASS_COUNT = 3 };

typedef struct {
    double weight_in[HIDDEN_COUNT * INPUT_COUNT];
    double weight_mid[CLASS_COUNT * HIDDEN_COUNT];
    double bias_hidden[HIDDEN_COUNT];
    double bias_out[CLASS_COUNT];
} Network;

// 参数发生微小变化后重新做前向传播，只计算真实类别的交叉熵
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
    // 固定权重和偏置，输入同时取正值和负值，使每次校验都能重复
    Network network = {
        {0.13, -0.21, 0.08, 0.03, -0.14, 0.11, -0.17, 0.19, 0.07, -0.05, 0.22, -0.16},
        {0.20, -0.18, 0.16, -0.11, 0.28, -0.19, 0.03, 0.12, -0.07},
        {0.02, -0.03, 0.05}, {0.06, -0.02, 0.04}
    };
    // 每个类别各取一条样本，样本下标就是对应的真实类别编号
    double cases[CLASS_COUNT][INPUT_COUNT] = {
        {0.2, -0.5, 0.7, 0.9}, {-0.8, 0.3, 0.6, -0.1}, {0.4, 0.1, -0.3, -0.6}
    };
    double absolute_tolerance = 1e-8, relative_tolerance = 1e-6;
    int checked = 0, failures = 0;
    puts("sample,target,group,index,epsilon,analytical,numerical,absolute_error,relative_error,passed");
    // 保留原步长，另取两个相邻数量级，观察截断和舍入误差。
    const double steps[] = {1e-4, 1e-5, 1e-6};
    for(size_t e = 0; e < ARRAY_SIZE(steps); e++)
    {
        double epsilon = steps[e];
        for(int target = 0; target < CLASS_COUNT; target++)
        {
            double *pixels = cases[target];
            double hidden[HIDDEN_COUNT], activation[HIDDEN_COUNT], delta_hidden[HIDDEN_COUNT];
            double logits[CLASS_COUNT], probabilities[CLASS_COUNT], delta_out[CLASS_COUNT];
            double labels[CLASS_COUNT] = {0};
            Network gradients;
            labels[target] = 1.0;

            // 在原参数下做一次前向传播和反向传播，得到本条样本的全部解析梯度
            forward_pass(pixels, INPUT_COUNT, hidden, activation, HIDDEN_COUNT,
                         logits, probabilities, CLASS_COUNT, network.weight_in,
                         network.weight_mid, network.bias_hidden, network.bias_out);
            backpropagate(labels, probabilities, pixels, activation, network.weight_mid,
                          delta_out, delta_hidden, gradients.weight_mid, gradients.weight_in,
                          gradients.bias_hidden, gradients.bias_out, CLASS_COUNT,
                          HIDDEN_COUNT, INPUT_COUNT);
            // 参数和解析梯度按相同顺序排列，使同一组的相同下标对应同一个参数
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
                    // 每次只改一个参数，分别向正负两个方向移动相同的距离，算完立即恢复原值
                    double *parameter = &parameters[group][index];
                    double previous = *parameter;
                    *parameter = previous + epsilon;
                    double loss_plus = evaluate_loss(&network, pixels, target);
                    *parameter = previous - epsilon;
                    double loss_minus = evaluate_loss(&network, pixels, target);
                    *parameter = previous;
                    // 两次损失之差除以两次取值之间的距离，近似该参数的偏导数
                    double numerical = (loss_plus - loss_minus) / (2.0 * epsilon);
                    double exact = analytical[group][index];
                    double difference = fabs(exact - numerical);
                    double scale = fabs(exact) + fabs(numerical);
                    // 分母设一个很小的下限，避免两个梯度都为零时发生除零
                    double relative_error = difference / fmax(1e-12, scale);
                    // 梯度接近零时主要看绝对误差，梯度较大时按两者的绝对值之和放宽容差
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
        // 将统计结果单独写入标准错误流，方便把逐项数据直接保存为表格
    }
    fprintf(stderr, "%d gradients checked, %d failures.\n", checked, failures);
    return failures != 0 || fflush(stdout) != 0 || ferror(stdout);
}
