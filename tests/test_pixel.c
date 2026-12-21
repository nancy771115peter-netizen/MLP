/*用可手算的样本检查图像变换、尾批和动量，不再复制一份训练算法。*/
#include "../pixel.h"
#include "../train.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

// 恒等变换应完整保留四条边。向右下方采样半个像素时，四个邻点权重各为 1/4
static void check_transform(void)
{
    double src[DATA_PIXELS], dst[DATA_PIXELS];
    for(int p = 0; p < DATA_PIXELS; p++) src[p] = (p % 256) / 255.0;
    ImageTransform map = {.sx = 1.0, .sy = 1.0};
    transform_image(src, dst, map);
    assert(!memcmp(src, dst, sizeof(src)));

    map.dx = map.dy = 0.5;
    transform_image(src, dst, map);
    double expected = (src[0] + src[1] + src[32] + src[33]) / 4.0;
    assert(fabs(dst[0] - expected) < 1e-12);
    assert(dst[DATA_PIXELS-1] == 0.25 * src[DATA_PIXELS-1]);
    for(int p = 0; p < DATA_PIXELS; p++) assert(dst[p] >= 0 && dst[p] <= 1.0);
}

static void check_batch(void)
{
    Network net = {0};
    Trainer t = {0};
    Sample rows[3] = {{.label = 0}, {.label = 1}, {.label = 0}};
    Dataset data = {rows, 3};
    int order[] = {0, 2};
    DataSplit split = {.training = order, .n_train = 2};
    assert(network_create(&net, DATA_PIXELS, 1, DATA_CLASSES));
    assert(!trainer_init(&t, &net, 4, 0.8, 42));
    assert(trainer_init(&t, &net, 4, 0.0, 42));

    // 两个训练样本都为第 0 类。初始预测为均匀分布，未满的批次应除以 2
    uint32_t image_rng = t.image_rng;
    double loss = -1.0;
    assert(train_epoch(&t, &data, &split, 0, 0, NAN, &loss) == -1 && loss == -1.0);
    assert(train_epoch(&t, &data, &split, 0, 0, 0.1, &loss) == 2);
    assert(t.image_rng == image_rng);
    assert(fabs(loss - log(DATA_CLASSES)) < 1e-12);
    assert(fabs(net.bias_out[0] - 0.1 * (1.0 - 1.0 / DATA_CLASSES)) < 1e-12);
    assert(fabs(net.bias_out[1] + 0.1 / DATA_CLASSES) < 1e-12);
    assert(t.pending == 0);
    for(size_t i = 0; i < parameter_count(&t.state); i++) assert(t.state.storage[i] == 0.0);

    // 开启增强和洗牌后，验证样本以及缓存的全部原图仍应保持不变
    rows[0].pixels[502] = 1.0;
    Sample copy[3];
    memcpy(copy, rows, sizeof(rows));
    assert(train_epoch(&t, &data, &split, 1, 1, 0.01, &loss) == 2);
    assert(t.image_rng != image_rng);
    assert(!memcmp(copy, rows, sizeof(rows)));
    trainer_release(&t);
    network_release(&net);
}

// 第一轮留下的速度，在下一轮遇到零像素时仍应衰减并参与更新
static void check_momentum(void)
{
    Network net = {0};
    Trainer t = {0};
    assert(network_create(&net, DATA_PIXELS, 1, DATA_CLASSES));
    assert(trainer_init(&t, &net, 1, 0.8, 42));
    Sample row = {.label = 0};
    Dataset data = {&row, 1};
    int index = 0;
    DataSplit split = {.training = &index, .n_train = 1};
    net.weight_mid[0] = 1.0;
    row.pixels[7] = 1.0;
    double loss;
    assert(train_epoch(&t, &data, &split, 0, 0, 0.1, &loss) == 1);
    double previous = net.weight_in[7];
    assert(previous > 0.0);
    row.pixels[7] = 0.0;
    assert(train_epoch(&t, &data, &split, 0, 0, 0.1, &loss) == 1);
    assert(fabs(net.weight_in[7] - 1.8 * previous) < 1e-12);
    trainer_release(&t);
    network_release(&net);
}

int main(void)
{
    check_transform();
    check_batch();
    check_momentum();
    puts("PASS: image transforms, training isolation, partial batch and momentum");
    return 0;
}
