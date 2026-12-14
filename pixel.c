/*本文件实现样本缓存、图像变换、前向传播和参数更新，供原始像素 MLP 训练与验证使用。*/
#include "pixel.h"
#include "mlp.h"
#include "model_io.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

// P 是每幅图的像素总数，K 是输出类别数，SIDE 是图像的边长
enum { P = DATA_PIXELS, K = DATA_CLASSES, SIDE = 32 };
_Static_assert(P == SIDE * SIDE, "expected 32 x 32 grayscale images");

/*——————————————随机数与样本顺序——————————————*/
// 用异或和移位产生下一个随机数，并把新状态存回调用者指定的位置
// 洗牌和图像变换各用一个状态。固定训练种子后，开关图像增强不会改变洗牌顺序
static uint32_t draw(uint32_t *state)
{
    uint32_t x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    return *state = x;
}

// Fisher-Yates 洗牌。每次从尚未排定的前 i 个下标中随机选一个，放到第 i 个位置
static void shuffle_order(PixelRun *r)
{
    for(int i = r->n_train; i > 1; --i) {
        // 非零状态下 draw 的结果为 1 到 UINT32_MAX。只接受前 limit 个数，
        // 使可选数的总量恰好是 i 的整数倍，取余后每个下标被选中的机会相同
        uint32_t n = (uint32_t)i, limit = UINT32_MAX - UINT32_MAX % n;
        uint32_t x;
        do { x = draw(&r->order_rng); } while(x > limit);
        int j = (int)(x % n);
        int tmp = r->order[i-1];
        r->order[i-1] = r->order[j];
        r->order[j] = tmp;
    }
}

// 将随机数缩放到以 0 为中心、最大偏移量为 radius 的范围内
static double symmetric(uint32_t *state, double radius)
{
    return radius * (2.0 * draw(state) / UINT32_MAX - 1.0);
}

/*——————————————训练图像的随机变换——————————————*/
// 对目标图 dst 的每个像素 (x, y)，反推它在原图 src 中的采样位置 (u, v)
// 这样每个目标像素都有确定的取值，缩放或倾斜后不会因正向映射而留下空洞
static void transform(const double *src, double *dst, double strength, uint32_t *rng)
{
    // 每幅图只抽取一组参数。dx、dy 按像素计，sx、sy 控制两个方向的采样间距
    // tilt 使两个方向产生相反的偏移，shear 使横向偏移随所在行改变
    double dx = symmetric(rng, 1.7 * strength);
    double dy = symmetric(rng, 1.7 * strength);
    double sx = 1.0 + symmetric(rng, 0.14 * strength);
    double sy = 1.0 + symmetric(rng, 0.14 * strength);
    double tilt = symmetric(rng, 0.14 * strength);
    double shear = symmetric(rng, 0.13 * strength);
    for(int y = 0; y < SIDE; y++) {
        // 32 列的下标为 0 到 31，故中心在 (15.5, 15.5)。先求本行 x 为 0 时的采样点
        // 向右移动一列只需给 u 加上 sx、给 v 减去 tilt，无需重新计算整个变换
        double u = 15.5 + dx - 15.5 * sx + (tilt + shear) * (y - 15.5);
        double v = 15.5 + dy + 15.5 * tilt + sy * (y - 15.5);
        for(int x = 0; x < SIDE; x++, u += sx, v -= tilt) {
            // 左上角取向下取整的坐标，负坐标也适用。a、b 是向右、向下的小数偏移
            int i = (int)floor(u), j = (int)floor(v);
            double a = u - i, b = v - j;
            double value = 0;
            if((unsigned)i < SIDE-1 && (unsigned)j < SIDE-1) {
                // 四个邻点都在图内。先对上下两行分别做水平插值，再沿竖直方向插值
                const double *p = src + j*SIDE + i;
                value = (1-b)*((1-a)*p[0] + a*p[1])
                        + b*((1-a)*p[SIDE] + a*p[SIDE+1]);
            } else if(i >= -1 && i < SIDE && j >= -1 && j < SIDE) {
                // 采样点靠近边界时，只累加图内邻点。图外按零计算，保留原插值权重
                for(int t = 0; t < 2; t++)
                    for(int s = 0; s < 2; s++)
                        if((unsigned)(j+t) < SIDE && (unsigned)(i+s) < SIDE)
                            value += src[(j+t)*SIDE+i+s] * (s ? a : 1-a) * (t ? b : 1-b);
            }
            dst[y*SIDE + x] = value;
        }
    }
}

/*——————————————样本缓存和训练状态——————————————*/
// 申请到一半失败时也走这里。尚未申请的指针为 NULL，可以直接交给 free
void pixel_close(PixelRun *r)
{
    free(r->images);
    free(r->transposed);
    free(r->scratch);
    free(r->state);
    free(r->labels);
    free(r->order);
    free(r->held_out);
    *r = (PixelRun){0};
}

// 用调用者给出的划分标记建立两张下标表，后续各轮都通过下标访问同一份原图
int pixel_open(PixelRun *r, const char *path, const unsigned char *training,
               int count, int h, int batch, double momentum, int seed, const double *w1)
{
    // 小批量和动量共用一块状态数组，两种模式互斥。分配图像缓存前先排除大小溢出
    if(!r || !training || !w1 || count < 2 || h < 1 || h > MODEL_MAX_HIDDEN ||
       batch < 1 || !isfinite(momentum) || momentum < 0 || momentum >= 1 ||
       (batch != 1 && momentum != 0) || (size_t)count > SIZE_MAX / P / sizeof(double))
        return 0;
    FILE *fp = open_data(path);
    if(!fp) return 0;
    // 同一个训练种子配上不同常量，分别初始化洗牌和图像变换的随机序列
    *r = (PixelRun){.hidden=h, .batch=batch, .momentum=momentum,
                    .order_rng=(uint32_t)seed ^ 0x9e3779b9u,
                    .image_rng=(uint32_t)seed ^ 0x85ebca6bu,
                    .split_id=UINT64_C(14695981039346656037)};
    r->images = malloc((size_t)count * P * sizeof(double));
    r->labels = malloc((size_t)count * sizeof(int));
    r->order = malloc((size_t)count * sizeof(int));
    r->held_out = malloc((size_t)count * sizeof(int));
    r->transposed = malloc(P * h * sizeof(double));
    r->scratch = malloc(2 * h * sizeof(double));
    // 按 W1 转置、W2、b1、b2 的次序分配状态，各段长度为 P*h、K*h、h、K
    // 梯度和或速度的初值均为零。普通逐样本 SGD 直接改权重，无须额外分配
    if(batch > 1 || momentum > 0)
        r->state = calloc((P + K + 1)*h + K, sizeof(double));
    if(!r->images || !r->labels || !r->order || !r->held_out || !r->transposed ||
       !r->scratch || ((batch > 1 || momentum > 0) && !r->state)) goto bad;
    for(int i = 0; i < count; i++) {
        if(training[i] > 1 ||
           read_sample(fp, r->labels+i, r->images+(size_t)i*P) != DATA_OK) goto bad;
        if(training[i]) r->order[r->n_train++] = i;
        else r->held_out[r->n_val++] = i;
        // 用 FNV-1a 逐个合并划分标记。摘要只反映分组顺序，不包含图像内容
        r->split_id = (r->split_id ^ training[i]) * UINT64_C(1099511628211);
    }
    // 再尝试读一条，确认文件恰好有 count 条样本，防止末尾的样本被静默忽略
    double last[P];
    int label;
    if(!r->n_train || !r->n_val || read_sample(fp, &label, last) != DATA_EOF) goto bad;
    // 模型按隐藏节点存权重。转置后，同一像素到所有隐藏节点的权重在内存中相邻
    for(int p = 0; p < P; p++)
        for(int j = 0; j < h; j++) r->transposed[p*h+j] = w1[j*P+p];
    close_data(fp);
    return 1;
bad:
    close_data(fp);
    pixel_close(r);
    return 0;
}

/*——————————————前向传播和验证——————————————*/
// 返回真实类别 target 的交叉熵，将各类别的概率写入 out
// 隐藏层激活值留在 scratch 的前半段，训练时紧接着用它计算梯度
static double predict(PixelRun *r, int target, const double *x,
                      const double *w2, const double *b1, const double *b2, double *out)
{
    int h = r->hidden;
    double *restrict a = r->scratch;
    memset(a, 0, h * sizeof(double));
    // 每次用一个非零像素更新所有隐藏节点的加权和。每个节点仍按原像素顺序累加
    for(int i = 0; i < P; i++) {
        if(x[i] == 0) continue;
        const double *row = r->transposed + i*h;
        for(int j = 0; j < h; j++) a[j] += x[i] * row[j];
    }
    for(int j = 0; j < h; j++) a[j] += b1[j];
    if(!finite_array(a, h)) return NAN;
    // 加权和已经用完，直接用 tanh 的结果覆盖它，节省一段临时空间
    apply_hidden_activation(a, a, h);
    double z[K];
    for(int k = 0; k < K; k++) {
        double sum = 0;
        for(int j = 0; j < h; j++) sum += w2[k*h+j] * a[j];
        z[k] = sum + b2[k];
    }
    // 概率供分类和反向传播使用。交叉熵直接由得分 z 计算，避免对舍入为零的概率取对数
    softmax(z, out, K);
    return loss_from_logits(z, K, target);
}

// 验证只遍历 held_out，使用未变换的原图，不消耗训练用的随机数
int pixel_validate(PixelRun *r, double *w2, double *b1, double *b2,
                   double *loss, double *accuracy)
{
    int correct = 0;
    double total = 0;
    for(int i = 0; i < r->n_val; i++) {
        int n = r->held_out[i], y = r->labels[n], pred = 0;
        double out[K];
        total += predict(r, y, r->images + (size_t)n*P, w2, b1, b2, out);
        if(!isfinite(total)) return -1;
        // 取概率最大的类别。若多个类别并列，保留编号最小的一个
        for(int k = 1; k < K; k++) if(out[k] > out[pred]) pred = k;
        correct += pred == y;
    }
    *loss = total / r->n_val;
    *accuracy = (double)correct / r->n_val;
    return r->n_val;
}

/*——————————————三种参数更新方式——————————————*/
// 处理一行 n 个参数，第 j 个参数的梯度为 scale * delta[j]，无需先生成完整梯度矩阵
// state 为空时直接更新，有状态时由 beta 区分批内累加和动量更新
// 循环内用 bad 记录是否出现过无穷大或非数值，整行均为有限值时返回 1
static inline int update_row(double *restrict weights, double *restrict state,
                             const double *restrict delta, int n, double scale,
                             double rate, double beta)
{
    int bad = 0;
    // 逐样本 SGD 每读完一条样本，就沿负梯度方向走一步
    if(!state) {
        for(int j = 0; j < n; j++) {
            weights[j] -= rate * (scale * delta[j]);
            bad |= !isfinite(weights[j]);
        }
    } else if(beta == 0) {
        for(int j = 0; j < n; j++) {
            // 小批量法先累加各样本的梯度，整批样本共用同一组权重
            state[j] += scale * delta[j];
            bad |= !isfinite(state[j]);
        }
    } else {
        for(int j = 0; j < n; j++) {
            // 动量法保留上次速度的 beta 倍，再加本次梯度。学习率只乘在更新量上
            state[j] = beta * state[j] + scale * delta[j];
            weights[j] -= rate * state[j];
            bad |= !isfinite(weights[j]) | !isfinite(state[j]);
        }
    }
    return !bad;
}

// step 已等于学习率除以本批样本数，乘以梯度和就得到按平均梯度计算的更新量
// 每个参数更新后立即清空对应的累加值，下一批从零开始
static int flush_batch(double *restrict weights, double *restrict sum, int n, double step)
{
    int bad = 0;
    for(int i = 0; i < n; i++) {
        weights[i] -= step * sum[i];
        sum[i] = 0;
        bad |= !isfinite(weights[i]);
    }
    return !bad;
}

/*——————————————遍历训练集一轮——————————————*/
// 按 order 取样，依次完成图像变换、前向传播、反向传播和参数更新
int pixel_epoch(PixelRun *r, double *w1, double *w2, double *b1, double *b2,
                int shuffle, double augmentation, double rate, double *loss)
{
    int h = r->hidden, pending = 0;
    double total = 0, beta = r->momentum;
    // a 和 dh 分别指向隐藏层激活值和误差。state 的起点对应转置后的第一层权重
    double *a = r->scratch, *dh = a+h, *state = r->state;
    // 按 pixel_open 中的分配顺序找到其余三段，普通 SGD 的各段指针均为空
    double *sw2 = state ? state + P*h : NULL;
    double *sb1 = state ? sw2 + K*h : NULL;
    double *sb2 = state ? sb1 + h : NULL;
    if(!isfinite(rate) || rate <= 0 || !isfinite(augmentation) ||
       augmentation < 0 || augmentation > 2) return -1;
    if(shuffle) shuffle_order(r);
    for(int t = 0; t < r->n_train; t++) {
        int n = r->order[t], y = r->labels[n];
        double image[P], delta[K];
        const double *x = r->images + (size_t)n * P;
        // 开启增强时仍保留约五分之一的原图。变换结果只放在当前样本的临时数组 image 中
        if(augmentation > 0 && draw(&r->image_rng) % 5 != 0) {
            transform(x, image, augmentation, &r->image_rng);
            x = image;
        }
        // 累加参数更新前的交叉熵。此时 delta 中存放的是各类别的预测概率
        total += predict(r, y, x, w2, b1, b2, delta);
        if(!isfinite(total)) return -1;
        // Softmax 配合交叉熵时，输出层误差等于预测概率减去独热标签，只需在真实类别处减 1
        delta[y] -= 1;
        // 隐藏层误差为 (W2 的转置乘以输出层误差) 逐项乘以 (1 - a 的平方)
        // 必须在修改 W2 之前计算，保证前向传播和反向传播使用同一组权重
        calculate_hidden_delta(w2, delta, a, dh, h, K);
        if(!finite_array(dh, h) || !finite_array(delta, K)) return -1;
        // 第一层转置后的第 p 行梯度为 x[p] * dh。像素为零时，本次梯度也为零
        // 动量法仍要衰减原有速度并用它更新权重，因此只有 beta 为零时才能跳过整行
        for(int p = 0; p < P; p++) {
            if(x[p] == 0 && beta == 0) continue;
            if(!update_row(r->transposed+p*h, state ? state+p*h : NULL,
                           dh, h, x[p], rate, beta)) return -1;
        }
        // 第二层第 k 行梯度为 delta[k] * a，表示各隐藏节点到类别 k 的连接权重梯度
        for(int k = 0; k < K; k++)
            if(!update_row(w2+k*h, sw2 ? sw2+k*h : NULL, a, h, delta[k], rate, beta))
                return -1;
        // 偏置相当于输入恒为 1 的连接，直接使用对应层的误差作为梯度
        if(!update_row(b1, sb1, dh, h, 1, rate, beta) ||
           !update_row(b2, sb2, delta, K, 1, rate, beta)) return -1;
        // pending 记录本批已累加的样本数。最后一批即使未满也必须更新，并按实际数量求平均
        if(r->batch > 1 && (++pending == r->batch || t+1 == r->n_train)) {
            double step = rate / pending;
            if(!flush_batch(r->transposed, state, P*h, step) ||
               !flush_batch(w2, sw2, K*h, step) || !flush_batch(b1, sb1, h, step) ||
               !flush_batch(b2, sb2, K, step)) return -1;
            pending = 0;
        }
    }
    // 一轮结束后将第一层权重写回模型原有的 [隐藏节点][像素] 布局，便于保存模型
    // 缓存中的转置副本继续用于验证和下一轮训练，动量法的速度也跨轮保留
    for(int j = 0; j < h; j++)
        for(int i = 0; i < P; i++) w1[j*P+i] = r->transposed[i*h+j];
    *loss = total / r->n_train;
    return r->n_train;
}
