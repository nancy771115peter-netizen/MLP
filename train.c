/*本文件按样本标记训练或评估网络。训练时更新权重和偏置，评估时保持参数不变。*/
#include "train.h"
#include "data.h"
#include "mlp.h"
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>

/*——————————————训练用的临时数组——————————————*/
// 本轮的临时数组共用一块内存，每条样本重复使用，轮末只需释放一次
typedef struct {
    double *storage;  // 整块内存的起始地址
    double *grad_in;  // 输入层到隐藏层的权重梯度
    double *batch_in;  // 输入层到隐藏层的累计权重梯度
    double *grad_mid;  // 隐藏层到输出层的权重梯度
    double *batch_mid;  // 隐藏层到输出层的累计权重梯度
    double *hid;  // 隐藏层激活前的值
    double *hid_stim;  // 隐藏层激活后的值
    double *delta_hid;  // 隐藏层误差信号
    double *grad_bias_hid;  // 隐藏层偏置梯度
    double *batch_bias_hid;  // 隐藏层累计偏置梯度
    double *out0;  // 输出层归一化前的值
    double *out;  // 各类别的预测概率
    double *delta_out;  // 输出层误差信号
    double *label_values;  // 当前样本的独热标签
    double *grad_bias_out;  // 输出层偏置梯度
    double *batch_bias_out;  // 输出层累计偏置梯度
} TrainBuffers;

// 计算临时数组一共需要多少个双精度数
static int add_workspace(size_t *total, size_t count, size_t copies)
{
    size_t max_count = SIZE_MAX / sizeof(double);
    // 先用剩余容量除以数组份数，避免直接相乘时溢出
    if(count > (max_count - *total) / copies)
        return 0;
    *total += count * copies;
    return 1;
}

// 申请训练用的内存，按各个数组的大小分配空间
static int init_train_buffers(
    TrainBuffers *buffers,
    size_t input_count, size_t output_count,
    int size_hid, int size_out)
{
    // 每组权重分别保存单个样本的梯度和批内累计梯度，另为隐藏层和输出层预留五个和六个数组
    size_t work_count = 0;
    if(!add_workspace(&work_count, input_count, 2) ||
       !add_workspace(&work_count, output_count, 2) ||
       !add_workspace(&work_count, (size_t)size_hid, 5) ||
       !add_workspace(&work_count, (size_t)size_out, 6))
        return 0;
    // 申请内存时全部清零，使第一批的梯度从零开始累加
    buffers->storage = calloc(work_count, sizeof(double));
    if(buffers->storage == NULL)
        return 0;

    // 每分出一个数组，就把指针移到下一段空闲内存的开头
    double *cursor = buffers->storage;

    // 输入层到隐藏层的权重梯度
    buffers->grad_in = cursor;
    cursor += input_count;
    buffers->batch_in = cursor;
    cursor += input_count;

    // 隐藏层到输出层的权重梯度
    buffers->grad_mid = cursor;
    cursor += output_count;
    buffers->batch_mid = cursor;
    cursor += output_count;

    // 隐藏层的输入、激活值、误差信号和两份偏置梯度
    buffers->hid = cursor;
    cursor += size_hid;
    buffers->hid_stim = cursor;
    cursor += size_hid;
    buffers->delta_hid = cursor;
    cursor += size_hid;
    buffers->grad_bias_hid = cursor;
    cursor += size_hid;
    buffers->batch_bias_hid = cursor;
    cursor += size_hid;

    // 输出层的输入、预测概率、误差信号、标签和两份偏置梯度
    buffers->out0 = cursor;
    cursor += size_out;
    buffers->out = cursor;
    cursor += size_out;
    buffers->delta_out = cursor;
    cursor += size_out;
    buffers->label_values = cursor;
    cursor += size_out;
    buffers->grad_bias_out = cursor;
    cursor += size_out;
    buffers->batch_bias_out = cursor;
    return 1;
}

/*——————————————梯度累加和参数更新——————————————*/
// 清空上一批的累计梯度
static void zero_gradients(double *grad, int size)
{
    for(int i = 0; i < size; i++)
        grad[i] = 0.0;
}

// 把当前样本的梯度逐项加到本批的累计梯度中
static int accumulate_gradients(double *batch_grad, double *grad, int size)
{
    if(!finite_array(grad, size) || !finite_array(batch_grad, size)) return 0;
    for(int i = 0; i < size; i++) {
        batch_grad[i] += grad[i];
        // 两个有限数相加也可能溢出
        if(!isfinite(batch_grad[i])) return 0;
    }
    return 1;
}

// 用本批的平均梯度更新一组权重或偏置
static void update_batch(
    double *weight, double *batch_grad,
    int size, int batch_count, double learning_rate)
{
    // 把学习率除以本批的实际样本数，等价于先求梯度平均值再乘学习率
    apply_gradient_update(weight, batch_grad, size, learning_rate / batch_count);
    zero_gradients(batch_grad, size);
}

/*——————————————动量法——————————————*/
// 给每个权重和偏置分配一个速度，训练开始时统一置零
int momentum_init(MomentumState *state, int hidden_size, double coefficient)
{
    if(state == NULL || state->storage != NULL || hidden_size <= 0 ||
       hidden_size > INT_MAX / DATA_PIXELS || !isfinite(coefficient) ||
       coefficient <= 0.0 || coefficient >= 1.0)
        return 0;
    // 先计算两组权重和隐藏层偏置的个数，再加上输出层偏置
    size_t weight_count = (size_t)hidden_size * (DATA_PIXELS + DATA_CLASSES + 1);
    size_t parameter_count = weight_count + DATA_CLASSES;
    if(parameter_count > SIZE_MAX / sizeof(double)) return 0;
    // 速度要跨轮保留，只在开始训练前申请一次内存
    double *velocity = calloc(parameter_count, sizeof(double));
    if(velocity == NULL) return 0;
    *state = (MomentumState){velocity, hidden_size, coefficient};
    return 1;
}

// 释放各参数对应的速度，并清空动量系数和隐藏层大小
void momentum_release(MomentumState *state)
{
    if(state == NULL) return;
    free(state->storage);
    *state = (MomentumState){0};
}

// 用前一次的速度和当前样本的梯度更新网络参数
static int apply_momentum_update(
    double *parameters[], double *gradients[], double *velocity[],
    const int lengths[], double coefficient, double learning_rate)
{
    // 先试算所有速度和参数，防止更新到一半才发现溢出
    for(int group = 0; group < 4; group++)
        for(int index = 0; index < lengths[group]; index++)
        {
            double next_velocity = coefficient * velocity[group][index] + gradients[group][index];
            double next_parameter = parameters[group][index] - learning_rate * next_velocity;
            if(!isfinite(next_velocity) || !isfinite(next_parameter))
                return 0;
        }

    // 检查通过后，按相同的顺序更新两组权重和两组偏置
    for(int group = 0; group < 4; group++)
    {
        for(int index = 0; index < lengths[group]; index++)
        {
            // 将上一次的速度乘以动量系数，再加上当前梯度
            velocity[group][index] = coefficient * velocity[group][index] + gradients[group][index];
            // 用学习率乘以新速度，得到本次要减去的调整量
            parameters[group][index] -= learning_rate * velocity[group][index];
        }
        // 当前样本的梯度用完就清零，速度留给下一个样本
        zero_gradients(gradients[group], lengths[group]);
    }
    return 1;
}

/*——————————————训练部分——————————————*/
// 按文件顺序训练一轮，动量法逐样本更新，速度在轮次之间保留
static int train_epoch_impl(
    const char *data_path,
    double *weight_in, double *weight_mid,
    double *bias_hid, double *bias_out,
    int size_in, int size_hid, int size_out,
    int batch_size, double learning_rate,
    double *mean_loss,
    const unsigned char *selected, int row_count, MomentumState *momentum)
{
    // 检查网络各层的大小、批量大小和学习率
    if(data_path == NULL || weight_in == NULL || weight_mid == NULL ||
            bias_hid == NULL || bias_out == NULL || mean_loss == NULL ||
            size_in != DATA_PIXELS || size_hid <= 0 || size_out != DATA_CLASSES ||
            batch_size <= 0 || !isfinite(learning_rate) || learning_rate <= 0.0)
        return -1;
    // 权重按一维下标访问，两层神经元个数相乘时不能超过整数上限
    if(size_in > INT_MAX / size_hid || size_out > INT_MAX / size_hid)
        return -1;
    // 每个样本对应一个标记，标记为 1 时参与训练，为 0 时跳过
    if(selected != NULL) {
        if(row_count <= 0) return -1;
        for(int i = 0; i < row_count; i++)
            if(selected[i] > 1) return -1;
    }
    // 分别计算输入层到隐藏层、隐藏层到输出层的权重个数
    size_t input_count = (size_t)size_in * (size_t)size_hid;
    size_t output_count = (size_t)size_hid * (size_t)size_out;
    double *velocity[4] = {0};
    if(momentum != NULL)
    {
        // 动量法每次只处理一个样本，速度数组的大小要和当前网络匹配
        if(batch_size != 1 || momentum->storage == NULL || momentum->hidden_size != size_hid ||
           !isfinite(momentum->coefficient) || momentum->coefficient <= 0.0 ||
           momentum->coefficient >= 1.0)
            return -1;
        // 按两组权重、两组偏置的顺序找到各自的速度数组
        velocity[0] = momentum->storage;
        velocity[1] = velocity[0] + input_count;
        velocity[2] = velocity[1] + output_count;
        velocity[3] = velocity[2] + size_hid;
    }
    // 开始训练前，检查两层权重和偏置是否都是有限数
    if(!finite_array(weight_in, (int)input_count) ||
       !finite_array(weight_mid, (int)output_count) ||
       !finite_array(bias_hid, size_hid) || !finite_array(bias_out, size_out)) return -1;
    // 一轮训练只申请一次临时数组，后面的样本重复使用
    TrainBuffers buffers = {0};
    if(!init_train_buffers(&buffers, input_count, output_count, size_hid, size_out))
        return -1;
    // 打开训练数据文件，打开失败时释放刚申请的内存
    FILE *fp = open_data(data_path);
    if(fp == NULL)
    {
        free(buffers.storage);
        return -1;
    }
    double pixels[DATA_PIXELS];
    double total_loss = 0.0;
    // 分别统计整轮和当前批次的训练样本数，查找标记时还要计入跳过的样本
    int samples = 0, batch_count = 0, result_count = -1, rows = 0;
    for(;;)
    {
        int label_index;
        // 读取一条样本的类别和归一化后的像素
        int read_result = read_sample(fp, &label_index, pixels);
        if(read_result == DATA_ERR)
            break;
        if(read_result == DATA_OK)
        {
            // 按原文件中的样本顺序查标记，跳过验证样本时也要移到下一个标记
            if(selected != NULL) {
                if(rows >= row_count) break;
                if(selected[rows++] == 0) continue;
            }
            if(samples == INT_MAX || label_index < 0 || label_index >= size_out)
                break;
            // 把类别编号转换成独热标签，正确类别置一，其余置零
            for(int i = 0; i < size_out; i++)
                buffers.label_values[i] = (i == label_index) ? 1.0 : 0.0;

            int valid_input = 1;
            // 归一化后的像素值应在零到一之间
            for(int i = 0; i < size_in; i++)
                if(!isfinite(pixels[i]) || pixels[i] < 0.0 || pixels[i] > 1.0)
                    valid_input = 0;
            if(!valid_input)
                break;
            // 前向传播，求隐藏层的激活值和各类别的预测概率
            forward_pass(pixels, size_in, buffers.hid, buffers.hid_stim, size_hid,buffers.out0, buffers.out, size_out,weight_in, weight_mid, bias_hid, bias_out);
            if(!finite_array(buffers.hid, size_hid) || !finite_array(buffers.hid_stim, size_hid) ||
               !finite_array(buffers.out0, size_out) || !finite_array(buffers.out, size_out))
               break;
            // 用归一化前的输出计算交叉熵，累加的是本批参数更新前的损失
            double sample_loss = loss_from_logits(buffers.out0, size_out, label_index);
            if(!isfinite(sample_loss) || !isfinite(total_loss + sample_loss))
                break;
            total_loss += sample_loss;
            // 反向传播，用同一组权重算出两层的权重梯度和偏置梯度
            backpropagate(buffers.label_values, buffers.out, pixels, buffers.hid_stim, weight_mid,
                      buffers.delta_out, buffers.delta_hid,
                      buffers.grad_mid, buffers.grad_in, buffers.grad_bias_hid, buffers.grad_bias_out,
                      size_out, size_hid, size_in);
            // 权重和偏置的梯度都必须是有限数，检查通过后才能累加
            if(!finite_array(buffers.grad_in, (int)input_count) ||
               !finite_array(buffers.grad_mid, (int)output_count) ||
               !finite_array(buffers.grad_bias_hid, size_hid) || !finite_array(buffers.grad_bias_out, size_out))
               break;
            // 分别累加两层的权重梯度和偏置梯度
            if(!accumulate_gradients(buffers.batch_in, buffers.grad_in, (int)input_count) ||
               !accumulate_gradients(buffers.batch_mid, buffers.grad_mid, (int)output_count) ||
               !accumulate_gradients(buffers.batch_bias_hid, buffers.grad_bias_hid, size_hid) ||
               !accumulate_gradients(buffers.batch_bias_out, buffers.grad_bias_out, size_out))
               break;
            // 梯度累加成功后，再把这个样本计入本轮和本批
            samples++;
            batch_count++;
        }

        // 凑满一批就更新参数，到文件末尾时也要处理剩下的样本
        if(batch_count == batch_size || (read_result == DATA_EOF && batch_count > 0))
        {
            // 按相同顺序存放参数、累计梯度和数组长度，便于逐组检查
            double *parameters[4] = {weight_in, weight_mid, bias_hid, bias_out};
            double *gradients[4] = {buffers.batch_in, buffers.batch_mid, buffers.batch_bias_hid, buffers.batch_bias_out};
            int lengths[4] = {(int)input_count, (int)output_count, size_hid, size_out};
            // 使用动量法时按速度更新，完成后直接读取下一个样本
            if(momentum != NULL)
            {
                if(!apply_momentum_update(parameters, gradients, velocity, lengths,
                                          momentum->coefficient, learning_rate))
                    break;
                batch_count = 0;
                continue;
            }
            int valid_batch = 1;
            // 先检查四组参数和梯度，全部通过后再更新
            for(int group = 0; group < 4; group++)
            {
                if(!finite_array(parameters[group], lengths[group]) ||!finite_array(gradients[group], lengths[group]))
                    valid_batch = 0;
                for(int j = 0; j < lengths[group]; j++)
                {
                    // 最后一批可能没有凑满，求平均时要除以实际样本数
                    double average = gradients[group][j] / batch_count;
                    // 按更新参数时的运算顺序检查调整量是否溢出
                    double step = (learning_rate / batch_count) * gradients[group][j];
                    if(!isfinite(average) || !isfinite(step))
                        valid_batch = 0;
                }
            }
            if(!valid_batch)
                break;
            // 更新两层权重和偏置，同时清空本批的累计梯度
            update_batch(weight_in, buffers.batch_in, (int)input_count, batch_count, learning_rate);
            update_batch(weight_mid, buffers.batch_mid, (int)output_count, batch_count, learning_rate);
            update_batch(bias_hid, buffers.batch_bias_hid, size_hid, batch_count, learning_rate);
            update_batch(bias_out, buffers.batch_bias_out, size_out, batch_count, learning_rate);
            // 即使调整量有限，相减的结果仍可能溢出，因此更新后还要检查参数
            for(int group = 0; group < 4; group++)
                if(!finite_array(parameters[group], lengths[group]))
                    valid_batch = 0;
            if(!valid_batch)
                break;
            // 下一批从零个样本开始计数
            batch_count = 0;
        }
        if(read_result == DATA_EOF)
        {
            // 选取部分样本训练时，检查文件中的样本总数和标记个数是否一致
            if(selected != NULL && rows != row_count) break;
            if(!finite_array(weight_in, (int)input_count) ||
               !finite_array(weight_mid, (int)output_count) ||
               !finite_array(bias_hid, size_hid) || !finite_array(bias_out, size_out))
               break;
            // 整轮训练完成，记录实际参与训练的样本数
            result_count = samples;
            break;
        }
    }
    close_data(fp);
    // 所有临时数组都在同一块内存中，只释放最初申请的整块内存
    free(buffers.storage);
    // 只在整轮成功时写入平均损失，空数据集单独处理以免除以零
    if(result_count >= 0)
        *mean_loss = samples == 0 ? 0.0 : total_loss / samples;
    return result_count;
}

// 用文件里的全部样本训练一轮
int train_epoch(
    const char *data_path,
    double *weight_in, double *weight_mid,
    double *bias_hid, double *bias_out,
    int size_in, int size_hid, int size_out,
    int batch_size, double learning_rate, double *mean_loss)
{
    return train_epoch_impl(data_path, weight_in, weight_mid, bias_hid, bias_out,
                            size_in, size_hid, size_out, batch_size, learning_rate,
                            mean_loss, NULL, 0, NULL);
}

// 只用标记为 1 的样本训练一轮
int train_epoch_selected(
    const char *data_path,
    double *weight_in, double *weight_mid,
    double *bias_hid, double *bias_out,
    int size_in, int size_hid, int size_out,
    int batch_size, double learning_rate, double *mean_loss,
    const unsigned char *selected, int row_count)
{
    if(selected == NULL || row_count <= 0) return -1;
    return train_epoch_impl(data_path, weight_in, weight_mid, bias_hid, bias_out,
                            size_in, size_hid, size_out, batch_size, learning_rate,
                            mean_loss, selected, row_count, NULL);
}

// 对选中的样本逐个更新参数，速度在相邻两轮之间保留
int train_epoch_with_momentum(
    const char *data_path,
    double *weight_in, double *weight_mid, double *bias_hid, double *bias_out,
    int size_in, int size_hid, int size_out, double learning_rate, double *mean_loss,
    const unsigned char *selected, int row_count, MomentumState *momentum)
{
    if(selected == NULL || row_count <= 0) return -1;
    return train_epoch_impl(data_path, weight_in, weight_mid, bias_hid, bias_out,
                            size_in, size_hid, size_out, 1, learning_rate, mean_loss,
                            selected, row_count, momentum);
}

/*——————————————模型评估部分——————————————*/
// 用固定的权重和偏置计算平均交叉熵和识别准确率
int evaluate_dataset(
    const char *data_path,
    double *weight_in, double *weight_mid,
    double *bias_hid, double *bias_out,
    int size_in, int size_hid, int size_out,
    const unsigned char *selected, int row_count,
    double *mean_loss, double *accuracy)
{
    // 平均损失和准确率要分别存放，防止两个结果互相覆盖
    if(data_path == NULL || weight_in == NULL || weight_mid == NULL ||
       bias_hid == NULL || bias_out == NULL || mean_loss == NULL ||
       accuracy == NULL || mean_loss == accuracy || row_count <= 0 ||
       size_in != DATA_PIXELS || size_out != DATA_CLASSES || size_hid <= 0 ||
       size_in > INT_MAX / size_hid || size_out > INT_MAX / size_hid)
        return -1;
    // 检查模型参数，避免用异常的权重或偏置计算预测结果
    if(!finite_array(weight_in, size_in * size_hid) ||
       !finite_array(weight_mid, size_out * size_hid) ||
       !finite_array(bias_hid, size_hid) || !finite_array(bias_out, size_out))
        return -1;
    // 指定评估范围时，逐个检查样本标记
    if(selected != NULL)
        for(int i = 0; i < row_count; i++)
            if(selected[i] > 1) return -1;
    // 评估只保留隐藏层激活前后的值、输出层得分和预测概率，无需为梯度分配空间
    size_t count = 0;
    if(!add_workspace(&count, (size_t)size_hid, 2) ||
       !add_workspace(&count, (size_t)size_out, 2)) return -1;
    double *storage = malloc(count * sizeof(double));
    if(storage == NULL) return -1;
    FILE *fp = open_data(data_path);
    if(fp == NULL) { free(storage); return -1; }
    // 依次分出隐藏层输入、隐藏层激活值、输出层输入和各类别概率
    double *hid = storage, *activated = hid + size_hid;
    double *logits = activated + size_hid, *probabilities = logits + size_out;
    double pixels[DATA_PIXELS], total_loss = 0.0;
    int rows = 0, samples = 0, correct = 0, result = -1;
    // 逐条读取样本，分别统计读入数、参与评估的样本数和识别正确数
    for(;;)
    {
        int label;
        int status = read_sample(fp, &label, pixels);
        if(status == DATA_ERR) break;
        if(status == DATA_EOF)
        {
            // 文件样本总数与预期一致且至少评估了一条样本时，才写入损失和准确率
            if(rows == row_count && samples > 0)
            {
                *mean_loss = total_loss / samples;
                // 先转成浮点数再相除，保留准确率的小数部分
                *accuracy = (double)correct / samples;
                result = samples;
            }
            break;
        }
        // 先核对样本下标，再读取对应的标记，避免越界
        if(rows >= row_count) break;
        // 验证时只选验证样本，测试时可省略标记，使用全部样本
        int use_sample = selected == NULL || selected[rows] != 0;
        rows++;
        if(!use_sample) continue;
        // 前向传播，计算当前样本属于各个类别的概率
        forward_pass(pixels, size_in, hid, activated, size_hid,
                 logits, probabilities, size_out,
                 weight_in, weight_mid, bias_hid, bias_out);
        if(!finite_array(hid, size_hid) || !finite_array(activated, size_hid) ||
           !finite_array(logits, size_out) || !finite_array(probabilities, size_out))
            break;
        // 按真实类别计算交叉熵，检查单个损失和累加结果
        double sample_loss = loss_from_logits(logits, size_out, label);
        if(!isfinite(sample_loss) || sample_loss < 0.0 ||
           !isfinite(total_loss + sample_loss)) break;
        total_loss += sample_loss;
        // 取概率最大的类别作为预测结果，概率相同时保留编号较小的类别
        int predicted = 0;
        for(int i = 1; i < size_out; i++)
            if(probabilities[i] > probabilities[predicted]) predicted = i;
        // 预测类别与真实类别相同，正确数加一
        correct += predicted == label;
        samples++;
    }
    // 正常读完或中途出错都要关闭文件并释放临时数组
    close_data(fp);
    free(storage);
    return result;
}
