/*本文件用中心差分检查正式训练流程对两层权重和偏置算出的解析梯度。*/
#include "train.h"
#include <math.h>
#include <stdio.h>
#include <string.h>

// 每条样本检查 4*3 + 3*3 + 3 + 3 = 27 个参数，三个类别、三个步长共 243 项
enum { INPUT_COUNT = 4, HIDDEN_COUNT = 3, CLASS_COUNT = 3 };

// 数值梯度只用与训练、评估完全相同的前向传播，不调用参数更新
static double evaluate_loss(const Network *net, const double *pixels, int target)
{
    double a[HIDDEN_COUNT], out[CLASS_COUNT];
    return forward_pass(net, pixels, target, a, out);
}

int main(void)
{
    // 沿用原校验样本和连接权重。第一层在内存中按输入节点排列
    const double initial[] = {
        0.13, -0.14, 0.07, -0.21, 0.11, -0.05, 0.08, -0.17, 0.22, 0.03, 0.19, -0.16,
        0.20, -0.18, 0.16, -0.11, 0.28, -0.19, 0.03, 0.12, -0.07,
        0.02, -0.03, 0.05, 0.06, -0.02, 0.04
    };
    _Static_assert(ARRAY_SIZE(initial) == (INPUT_COUNT + CLASS_COUNT + 1) * HIDDEN_COUNT + CLASS_COUNT,
                   "one initial value per parameter");
    Network network = {0};
    if(!network_create(&network, INPUT_COUNT, HIDDEN_COUNT, CLASS_COUNT)) return 1;
    memcpy(network.storage, initial, sizeof(initial));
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
            // 批量设为 2，只送入一条样本。此时正式训练函数已累加完整梯度，还没有改动权重
            // 每条样本重新初始化状态，保证读到的是当前样本的梯度
            Trainer trainer = {0};
            if(!trainer_init(&trainer, &network, 2, 0.0, 42) ||
               !isfinite(train_step(&trainer, pixels, target, 1.0)) || trainer.pending != 1)
            {
                trainer_release(&trainer);
                network_release(&network);
                return 1;
            }
            const Network *gradients = &trainer.state;
            // 参数和解析梯度按相同顺序排列，使同一组的相同下标对应同一个参数
            double *parameters[] = {
                network.weight_in, network.weight_mid, network.bias_hid, network.bias_out
            };
            const double *analytical[] = {
                gradients->weight_in, gradients->weight_mid, gradients->bias_hid, gradients->bias_out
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
            trainer_release(&trainer);
        }
    }
    network_release(&network);
    // 统计写到标准错误流，标准输出可直接重定向为 CSV
    fprintf(stderr, "%d gradients checked, %d failures.\n", checked, failures);
    return failures != 0 || fflush(stdout) != 0 || ferror(stdout);
}
