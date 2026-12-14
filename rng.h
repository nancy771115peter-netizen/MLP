/*洗牌和图像增强各自保存随机数状态，开关增强不会改变同一轮的样本顺序。*/
#ifndef RNG_H
#define RNG_H

#include <stdint.h>

// xorshift32 的起始状态必须非零，每次调用后将新状态写回原位置
static inline uint32_t next_random(uint32_t *state)
{
    uint32_t x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    return *state = x;
}

#endif
