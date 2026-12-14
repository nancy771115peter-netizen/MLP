/*本文件声明训练时使用的灰度图像变换函数。*/
#ifndef PIXEL_H
#define PIXEL_H

#include "data.h"
#include <stdint.h>

// 以图像中心为原点随机平移、缩放和倾斜。采用双线性插值，图像外的灰度按零计算
// 原图 src 和结果 dst 各有 DATA_PIXELS 个元素，不能重叠。变换不修改原图
// strength 取 0 到 2，越大时允许的变形越大。rng 指向当前训练专用的非零随机数状态
void transform_image(const double *src, double *dst, double strength, uint32_t *rng);

#endif
