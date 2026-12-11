/*本文件负责完成训练的内存分配函数并进行流程整合，实现train_epoch函数*/
#include "train.h"
#include "data.h"
#include "mlp.h"
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>

/* 将训练用的临时指针集中保存，字段名直接说明用途。
 * storage 是唯一申请的整块内存；其他指针只指向其中的不同区段，不能分别 free。
 * grad_* 保存当前样本的梯度，batch_* 保存一个批次累加的梯度。
 */
typedef struct {
    double *storage;
    double *grad_in; // 输入层到隐藏层权重的单样本梯度，长度为 input_count。
    double *batch_in; // 输入层到隐藏层权重的批累计梯度，长度为 input_count。
    double *grad_mid; // 隐藏层到输出层权重的单样本梯度，长度为 output_count。
    double *batch_mid; // 隐藏层到输出层权重的批累计梯度，长度为 output_count。
    double *hid; // 隐藏层激活前的值，长度为 size_hid。
    double *hid_stim; // 隐藏层激活后的值，长度为 size_hid。
    double *delta_hid; // 隐藏层反向传播的误差，长度为 size_hid。
    double *grad_bias_hid; // 隐藏层偏置的单样本梯度，长度为 size_hid。
    double *batch_bias_hid; // 隐藏层偏置的批累计梯度，长度为 size_hid。
    double *out0; // 输出层激活前的值，即 logits，长度为 size_out。
    double *out; // Softmax 输出的各类别概率，长度为 size_out。
    double *delta_out; // 输出层反向传播的误差，长度为 size_out。
    double *label_values; // 当前样本的 one-hot 标签，长度为 size_out。
    double *grad_bias_out; // 输出层偏置的单样本梯度，长度为 size_out。
    double *batch_bias_out; // 输出层偏置的批累计梯度，长度为 size_out。
} TrainBuffers;

// 计算临时数组长度，防止申请内存时发生整数溢出
static int add_workspace(size_t *total, size_t count, size_t copies)
{
    size_t max_count = SIZE_MAX / sizeof(double);
    if(count > (max_count - *total) / copies)
        return 0;
    *total += count * copies;
    return 1;
}

/* 申请并划分训练工作区，成功返回 1，容量溢出或申请失败返回 0。
调用前已检查网络维度有效，input_count 和 output_count 分别是两组权重的元素数。*/
static int init_train_buffers(
    TrainBuffers *buffers,
    size_t input_count, size_t output_count,
    int size_hid, int size_out)
{
    // 总容量：两组权重各需单样本梯度和批累计梯度，隐藏层需 5 块，输出层需 6 块。
    // add_workspace 累加的是 double 元素数，并检查转换为字节数后是否会溢出。
    size_t work_count = 0;
    if(!add_workspace(&work_count, input_count, 2) ||
       !add_workspace(&work_count, output_count, 2) ||
       !add_workspace(&work_count, (size_t)size_hid, 5) ||
       !add_workspace(&work_count, (size_t)size_out, 6))
        return 0;
    // 只申请一次；calloc 将整块内存清零，使批累计梯度从 0 开始。
    buffers->storage = calloc(work_count, sizeof(double));
    if(buffers->storage == NULL)
        return 0;

    //cursor 指向下一块空闲区段的起点。每次先让一个字段指向当前区段，再将 cursor 移过该区段。
    double *cursor = buffers->storage;

    // 输入层到隐藏层的权重梯度：两块，每块 input_count 个 double。
    buffers->grad_in = cursor;
    cursor += input_count;
    buffers->batch_in = cursor;
    cursor += input_count;

    // 隐藏层到输出层的权重梯度：两块，每块 output_count 个 double。
    buffers->grad_mid = cursor;
    cursor += output_count;
    buffers->batch_mid = cursor;
    cursor += output_count;

    // 隐藏层的临时数组：五块，每块 size_hid 个 double。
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

    // 输出层的临时数组：六块，每块 size_out 个 double。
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
    // batch_bias_out 是最后一块，后面无需再移动 cursor。
    return 1;
}

// 清零一组批次累计梯度
static void zero_gradients(double *grad, int size)
{
    for(int i = 0; i < size; i++)
        grad[i] = 0.0;
}

// 将单样本梯度加到批次累计梯度
static int accumulate_gradients(double *batch_grad, double *grad, int size)
{
    if(!finite_array(grad, size) || !finite_array(batch_grad, size)) return 0;
    for(int i = 0; i < size; i++) {
        batch_grad[i] += grad[i];
        if(!isfinite(batch_grad[i])) return 0;
    }
    return 1;
}

// 按实际样本数求平均梯度，更新后清空累计梯度
static void update_batch(
    double *weight, double *batch_grad,
    int size, int batch_count, double learning_rate)
{
    apply_gradient_update(weight, batch_grad, size, learning_rate / batch_count);
    zero_gradients(batch_grad, size);
}

// 按 W1、W2、b1、b2 的顺序为各参数分配速度，并在第一轮前统一清零。
int momentum_init(MomentumState *state, int hidden_size, double coefficient)
{
    if(state == NULL || state->storage != NULL || hidden_size <= 0 ||
       hidden_size > INT_MAX / DATA_PIXELS || !isfinite(coefficient) ||
       coefficient <= 0.0 || coefficient >= 1.0)
        return 0;
    size_t weight_count = (size_t)hidden_size * (DATA_PIXELS + DATA_CLASSES + 1);
    size_t parameter_count = weight_count + DATA_CLASSES;
    if(parameter_count > SIZE_MAX / sizeof(double)) return 0;
    double *velocity = calloc(parameter_count, sizeof(double));
    if(velocity == NULL) return 0;
    *state = (MomentumState){velocity, hidden_size, coefficient};
    return 1;
}

void momentum_release(MomentumState *state)
{
    if(state == NULL) return;
    free(state->storage);
    *state = (MomentumState){0};
}

// 先验证所有拟写入的速度和参数，再提交四组更新。
static int apply_momentum_update(
    double *parameters[], double *gradients[], double *velocity[],
    const int lengths[], double coefficient, double learning_rate)
{
    for(int group = 0; group < 4; group++)
        for(int index = 0; index < lengths[group]; index++)
        {
            double next_velocity = coefficient * velocity[group][index] + gradients[group][index];
            double next_parameter = parameters[group][index] - learning_rate * next_velocity;
            if(!isfinite(next_velocity) || !isfinite(next_parameter))
                return 0;
        }

    // v = beta * v + g；参数沿速度的反方向更新，随后清空当前样本的累计梯度。
    for(int group = 0; group < 4; group++)
    {
        for(int index = 0; index < lengths[group]; index++)
        {
            velocity[group][index] = coefficient * velocity[group][index] + gradients[group][index];
            parameters[group][index] -= learning_rate * velocity[group][index];
        }
        zero_gradients(gradients[group], lengths[group]);
    }
    return 1;
}

// 读取一遍 CSV，按 batch_size 个样本更新一次参数。
static int train_epoch_impl(
    const char *data_path,
    double *weight_in, double *weight_mid,
    double *bias_hid, double *bias_out,
    int size_in, int size_hid, int size_out,
    int batch_size, double learning_rate,
    double *mean_loss,
    const unsigned char *selected, int row_count, MomentumState *momentum)
{
    if(data_path == NULL || weight_in == NULL || weight_mid == NULL ||
            bias_hid == NULL || bias_out == NULL || mean_loss == NULL ||
            size_in != DATA_PIXELS || size_hid <= 0 || size_out != DATA_CLASSES ||
            batch_size <= 0 || !isfinite(learning_rate) || learning_rate <= 0.0)
        return -1;
    if(size_in > INT_MAX / size_hid || size_out > INT_MAX / size_hid)
        return -1;
    if(selected != NULL) {
        if(row_count <= 0) return -1;
        for(int i = 0; i < row_count; i++)
            if(selected[i] > 1) return -1;
    }
    size_t input_count = (size_t)size_in * (size_t)size_hid;
    size_t output_count = (size_t)size_hid * (size_t)size_out;
    double *velocity[4] = {0};
    if(momentum != NULL)
    {
        if(batch_size != 1 || momentum->storage == NULL || momentum->hidden_size != size_hid ||
           !isfinite(momentum->coefficient) || momentum->coefficient <= 0.0 ||
           momentum->coefficient >= 1.0)
            return -1;
        // 速度的四个视图共用调用者持有的内存，轮内只更新元素。
        velocity[0] = momentum->storage;
        velocity[1] = velocity[0] + input_count;
        velocity[2] = velocity[1] + output_count;
        velocity[3] = velocity[2] + size_hid;
    }
    if(!finite_array(weight_in, (int)input_count) ||
       !finite_array(weight_mid, (int)output_count) ||
       !finite_array(bias_hid, size_hid) || !finite_array(bias_out, size_out)) return -1;
    // 两组权重各需单样本梯度和批次累计梯度
    // 先将结构体中的指针初始化为空，再申请内存并填写各个具名指针。
    TrainBuffers buffers = {0};
    if(!init_train_buffers(&buffers, input_count, output_count, size_hid, size_out))
        return -1;
    FILE *fp = open_data(data_path);
    if(fp == NULL)
    {
        free(buffers.storage);
        return -1;
    }
    double pixels[DATA_PIXELS];
    double total_loss = 0.0;
    int samples = 0, batch_count = 0, result_count = -1, rows = 0;
    for(;;)
    {
        int label_index;
        int read_result = read_sample(fp, &label_index, pixels);
        if(read_result == DATA_ERR)
            break;
        if(read_result == DATA_OK)
        {
            if(selected != NULL) {
                if(rows >= row_count) break;
                if(selected[rows++] == 0) continue;
            }
            if(samples == INT_MAX || label_index < 0 || label_index >= size_out)
                break;
            // 构造 one-hot 标签：正确类别对应的值为 1，其余为 0。
            for(int i = 0; i < size_out; i++)
                buffers.label_values[i] = (i == label_index) ? 1.0 : 0.0;

            int valid_input = 1;
            //检查输入像素
            for(int i = 0; i < size_in; i++)
                if(!isfinite(pixels[i]) || pixels[i] < 0.0 || pixels[i] > 1.0)
                    valid_input = 0;
            if(!valid_input)
                break;
            //前向传播
            forward_pass(pixels, size_in, buffers.hid, buffers.hid_stim, size_hid,buffers.out0, buffers.out, size_out,weight_in, weight_mid, bias_hid, bias_out);
            if(!finite_array(buffers.hid, size_hid) || !finite_array(buffers.hid_stim, size_hid) ||
               !finite_array(buffers.out0, size_out) || !finite_array(buffers.out, size_out))
               break;
            //计算当前样本的损失，并累加
            double sample_loss = loss_from_logits(buffers.out0, size_out, label_index);
            if(!isfinite(sample_loss) || !isfinite(total_loss + sample_loss))
                break;
            total_loss += sample_loss;
            //反向传播
            backpropagate(buffers.label_values, buffers.out, pixels, buffers.hid_stim, weight_mid,
                      buffers.delta_out, buffers.delta_hid,
                      buffers.grad_mid, buffers.grad_in, buffers.grad_bias_hid, buffers.grad_bias_out,
                      size_out, size_hid, size_in);
            if(!finite_array(buffers.grad_in, (int)input_count) ||
               !finite_array(buffers.grad_mid, (int)output_count) ||
               !finite_array(buffers.grad_bias_hid, size_hid) || !finite_array(buffers.grad_bias_out, size_out))
               break;
            //将当前样本的梯度加进批累计梯度
            if(!accumulate_gradients(buffers.batch_in, buffers.grad_in, (int)input_count) ||
               !accumulate_gradients(buffers.batch_mid, buffers.grad_mid, (int)output_count) ||
               !accumulate_gradients(buffers.batch_bias_hid, buffers.grad_bias_hid, size_hid) ||
               !accumulate_gradients(buffers.batch_bias_out, buffers.grad_bias_out, size_out))
               break;
            //记录成功处理的样本数量
            samples++;
            batch_count++;
        }

        if(batch_count == batch_size || (read_result == DATA_EOF && batch_count > 0))
        {
            // 最后一批不足 batch_size 时，使用实际样本数求平均梯度
            double *parameters[4] = {weight_in, weight_mid, bias_hid, bias_out};
            double *gradients[4] = {buffers.batch_in, buffers.batch_mid, buffers.batch_bias_hid, buffers.batch_bias_out};
            int lengths[4] = {(int)input_count, (int)output_count, size_hid, size_out};
            if(momentum != NULL)
            {
                if(!apply_momentum_update(parameters, gradients, velocity, lengths,
                                          momentum->coefficient, learning_rate))
                    break;
                batch_count = 0;
                continue;
            }
            int valid_batch = 1;
            //参数更改之前，检查四个组
            for(int group = 0; group < 4; group++)
            {
                //看看参数和累计梯度有没有异常值
                if(!finite_array(parameters[group], lengths[group]) ||!finite_array(gradients[group], lengths[group]))
                    valid_batch = 0;
                for(int j = 0; j < lengths[group]; j++)
                {
                    //看看除以实际批次样本数后，平均梯度是否有限
                    double average = gradients[group][j] / batch_count;
                    //看看乘上学习率后，参数调整量是否有限
                    double step = (learning_rate / batch_count) * gradients[group][j];
                    if(!isfinite(average) || !isfinite(step))
                        valid_batch = 0;
                }
            }
            if(!valid_batch)
                break;
            //更新偏置
            update_batch(weight_in, buffers.batch_in, (int)input_count, batch_count, learning_rate);
            update_batch(weight_mid, buffers.batch_mid, (int)output_count, batch_count, learning_rate);
            update_batch(bias_hid, buffers.batch_bias_hid, size_hid, batch_count, learning_rate);
            update_batch(bias_out, buffers.batch_bias_out, size_out, batch_count, learning_rate);
            for(int group = 0; group < 4; group++)
                if(!finite_array(parameters[group], lengths[group]))
                    valid_batch = 0;
            if(!valid_batch)
                break;
            batch_count = 0;
        }
        if(read_result == DATA_EOF)
        {
            if(selected != NULL && rows != row_count) break;
            if(!finite_array(weight_in, (int)input_count) ||
               !finite_array(weight_mid, (int)output_count) ||
               !finite_array(bias_hid, size_hid) || !finite_array(bias_out, size_out))
               break;
            result_count = samples;
            break;
        }
    }
    close_data(fp);
    // 只释放整块 storage；hid、grad_in 等指针指向其内部，不能分别 free。
    free(buffers.storage);
    if(result_count >= 0)
        *mean_loss = samples == 0 ? 0.0 : total_loss / samples;
    return result_count;
}

/* Keep the original full-file training API available. */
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

// 保留逐样本这一条件，使与基线的主要改动只有速度项。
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

/* Read-only evaluation: no backward pass, gradients or parameter updates. */
int evaluate_dataset(
    const char *data_path,
    double *weight_in, double *weight_mid,
    double *bias_hid, double *bias_out,
    int size_in, int size_hid, int size_out,
    const unsigned char *selected, int row_count,
    double *mean_loss, double *accuracy)
{
    if(data_path == NULL || weight_in == NULL || weight_mid == NULL ||
       bias_hid == NULL || bias_out == NULL || mean_loss == NULL ||
       accuracy == NULL || mean_loss == accuracy || row_count <= 0 ||
       size_in != DATA_PIXELS || size_out != DATA_CLASSES || size_hid <= 0 ||
       size_in > INT_MAX / size_hid || size_out > INT_MAX / size_hid)
        return -1;
    if(!finite_array(weight_in, size_in * size_hid) ||
       !finite_array(weight_mid, size_out * size_hid) ||
       !finite_array(bias_hid, size_hid) || !finite_array(bias_out, size_out))
        return -1;
    if(selected != NULL)
        for(int i = 0; i < row_count; i++)
            if(selected[i] > 1) return -1;
    size_t count = 0;
    if(!add_workspace(&count, (size_t)size_hid, 2) ||
       !add_workspace(&count, (size_t)size_out, 2)) return -1;
    double *storage = malloc(count * sizeof(double));
    if(storage == NULL) return -1;
    FILE *fp = open_data(data_path);
    if(fp == NULL) { free(storage); return -1; }
    double *hid = storage, *activated = hid + size_hid;
    double *logits = activated + size_hid, *probabilities = logits + size_out;
    double pixels[DATA_PIXELS], total_loss = 0.0;
    int rows = 0, samples = 0, correct = 0, result = -1;
    for(;;)
    {
        int label;
        int status = read_sample(fp, &label, pixels);
        if(status == DATA_ERR) break;
        if(status == DATA_EOF)
        {
            if(rows == row_count && samples > 0)
            {
                *mean_loss = total_loss / samples;
                *accuracy = (double)correct / samples;
                result = samples;
            }
            break;
        }
        if(rows >= row_count) break;
        int use_sample = selected == NULL || selected[rows] != 0;
        rows++;
        if(!use_sample) continue;
        forward_pass(pixels, size_in, hid, activated, size_hid,
                 logits, probabilities, size_out,
                 weight_in, weight_mid, bias_hid, bias_out);
        if(!finite_array(hid, size_hid) || !finite_array(activated, size_hid) ||
           !finite_array(logits, size_out) || !finite_array(probabilities, size_out))
            break;
        double sample_loss = loss_from_logits(logits, size_out, label);
        if(!isfinite(sample_loss) || sample_loss < 0.0 ||
           !isfinite(total_loss + sample_loss)) break;
        total_loss += sample_loss;
        int predicted = 0;
        for(int i = 1; i < size_out; i++)
            if(probabilities[i] > probabilities[predicted]) predicted = i;
        correct += predicted == label;
        samples++;
    }
    close_data(fp);
    free(storage);
    return result;
}
