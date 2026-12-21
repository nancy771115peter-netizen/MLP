/*本文件声明训练时使用的灰度图像变换函数。*/
#ifndef PIXEL_H
#define PIXEL_H

#include "data.h"

// 从目标图反推原图采样位置，两个坐标系均以图像中心为原点
typedef struct
{
    double dx, dy;       // 横向、纵向偏移量，单位为像素
    double sx, sy;       // 两个方向的采样间距，均为 1 时不缩放
    double tilt, shear;  // tilt 使两个方向反向偏移，shear 额外改变横向偏移
} ImageTransform;

// 原图 src 和结果 dst 各有 DATA_PIXELS 个元素，不能重叠。变换不修改原图
// 按给定参数做双线性插值，图像外的灰度按零计算
void transform_image(const double *src, double *dst, ImageTransform map);

#endif
