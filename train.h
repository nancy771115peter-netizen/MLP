/*本文件声明单轮训练和模型评估函数，每条样本输入 1024 个像素值，输出层对应 40 类汉字。*/
#ifndef TRAIN_H
#define TRAIN_H

/*——————————————模型训练——————————————*/
// 按文件顺序训练一轮，批量大小为 1 时每读入一个样本就更新一次参数
// 每批的梯度之和除以实际参与训练的样本数，最后一批未满时也要更新参数
// 返回实际训练的样本数，平均损失按样本计算，每个样本使用本批更新前的参数
// 没有样本时返回 0，平均损失置零，调用者应停止训练
// 出错时返回 -1，不写入平均损失，已经更新的参数不会恢复，不能继续使用该模型
int train_epoch(
    const char *data_path,
    double *weight_in, double *weight_mid,
    double *bias_hid, double *bias_out,
    int size_in, int size_hid, int size_out,
    int batch_size, double learning_rate,
    double *mean_loss);

// 只用选中的样本训练一轮，必须按文件中的样本顺序提供标记，1 表示训练，0 表示跳过
// 标记数必须与文件中的样本总数相同，包括跳过的样本，成功时只返回参与训练的样本数，失败返回 -1
int train_epoch_selected(
    const char *data_path,
    double *weight_in, double *weight_mid,
    double *bias_hid, double *bias_out,
    int size_in, int size_hid, int size_out,
    int batch_size, double learning_rate, double *mean_loss,
    const unsigned char *selected, int row_count);

/*——————————————动量法训练——————————————*/
// 每个权重和偏置各有一个对应的速度，换样本或开始下一轮时都要保留
typedef struct {
    double *storage;        // 四组速度共用的内存起始地址
    int hidden_size;        // 隐藏层神经元个数，用来核对速度数组的大小
    double coefficient;     // 保留上一次速度的比例，大于 0 且小于 1
} MomentumState;

// 训练前将结构体置零，再申请内存并将各参数的初始速度设为零，成功返回 1，失败返回 0
int momentum_init(MomentumState *state, int hidden_size, double coefficient);

// 由调用者在训练结束或中途出错时释放速度数组，并清空动量状态
void momentum_release(MomentumState *state);

// 按标记逐个选取训练样本，用上一次的速度和当前梯度算出新速度，再更新参数
// 样本标记、返回值和平均损失的含义与按标记训练一轮时相同
int train_epoch_with_momentum(
    const char *data_path,
    double *weight_in, double *weight_mid, double *bias_hid, double *bias_out,
    int size_in, int size_hid, int size_out, double learning_rate, double *mean_loss,
    const unsigned char *selected, int row_count, MomentumState *momentum);

/*——————————————模型评估——————————————*/
// 评估时只做前向传播，保持权重和偏置不变，传入的样本总数应与文件一致
// 样本标记为空指针时评估全部样本，否则按顺序读取标记，1 表示评估，0 表示跳过
// 成功时返回实际评估的样本数，平均交叉熵和准确率须分别存放，准确率用 0 到 1 之间的比例表示
// 没有选中样本或评估出错时返回 -1，两个结果都不写入
int evaluate_dataset(
    const char *data_path,
    double *weight_in, double *weight_mid,
    double *bias_hid, double *bias_out,
    int size_in, int size_hid, int size_out,
    const unsigned char *selected, int row_count,
    double *mean_loss, double *accuracy);

#endif
