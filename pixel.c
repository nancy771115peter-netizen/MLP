/*本文件对训练图像做随机仿射变换，用双线性插值生成一幅新图。*/
#include "pixel.h"
#include "rng.h"
#include <math.h>

enum { SIDE = 32 };
_Static_assert(DATA_PIXELS == SIDE * SIDE, "expected 32 x 32 grayscale images");

// 将随机数缩放到以 0 为中心、最大偏移量为 radius 的范围内
static double symmetric(uint32_t *state, double radius)
{
    return radius * (2.0 * next_random(state) / UINT32_MAX - 1.0);
}

/*——————————————训练图像的随机变换——————————————*/
// 对目标图 dst 的每个像素 (x, y)，反推它在原图 src 中的采样位置 (u, v)
// 这样每个目标像素都有确定的取值，缩放或倾斜后不会因正向映射而留下空洞
void transform_image(const double *src, double *dst, double strength, uint32_t *rng)
{
    // 每幅图只抽取一组参数。dx、dy 按像素计，sx、sy 控制两个方向的采样间距
    // tilt 使两个方向产生相反的偏移，shear 使横向偏移随所在行改变
    const double center = (SIDE - 1) / 2.0;
    double dx = symmetric(rng, 1.7 * strength);
    double dy = symmetric(rng, 1.7 * strength);
    double sx = 1.0 + symmetric(rng, 0.14 * strength);
    double sy = 1.0 + symmetric(rng, 0.14 * strength);
    double tilt = symmetric(rng, 0.14 * strength);
    double shear = symmetric(rng, 0.13 * strength);
    for(int y = 0; y < SIDE; y++)
    {
        // 32 列的下标为 0 到 31，故中心在 (15.5, 15.5)。先求本行 x 为 0 时的采样点
        // 向右移动一列只需给 u 加上 sx、给 v 减去 tilt，无需重新计算整个变换
        double u = center + dx - center * sx + (tilt + shear) * (y - center);
        double v = center + dy + center * tilt + sy * (y - center);
        for(int x = 0; x < SIDE; x++, u += sx, v -= tilt)
        {
            // 左上角取向下取整的坐标，负坐标也适用。a、b 是向右、向下的小数偏移
            int i = (int)floor(u), j = (int)floor(v);
            double a = u - i, b = v - j;
            double value = 0;
            if((unsigned)i < SIDE-1 && (unsigned)j < SIDE-1)
            {
                // 四个邻点都在图内。先对上下两行分别做水平插值，再沿竖直方向插值
                const double *p = src + j*SIDE + i;
                value = (1-b)*((1-a)*p[0] + a*p[1])
                        + b*((1-a)*p[SIDE] + a*p[SIDE+1]);
            }
            else if(i >= -1 && i < SIDE && j >= -1 && j < SIDE)
            {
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
