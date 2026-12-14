/* 将缓存版与直接反向传播的结果逐项比较。夹具包含零像素、隔开的验证行和不满末批。 */
#include "../pixel.h"
#include "../mlp.h"
#include "../train.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define FIXTURE "build/course_sgd/pixels.csv"
enum { H = 7, P = DATA_PIXELS, K = DATA_CLASSES, N = 8 };
typedef struct {
    double w1[P*H], w2[H*K], b1[H], b2[K];
} Params;

static void near(const double *a, const double *b, int n)
{
    for(int j = 0; j < n; j++) assert(fabs(a[j]-b[j]) < 1.e-12);
}

/* 直接按 g = dL/dW、v = beta*v + g、W -= rate*v 计算参考值。 */
static void reference(Params *m, Params *v, double beta, int batch,
                      unsigned char *selected, double rate, double *loss)
{
    Params sum = {0}, g;
    double *p[] = {m->w1, m->w2, m->b1, m->b2};
    double *vel[] = {v->w1, v->w2, v->b1, v->b2};
    double *grad[] = {g.w1, g.w2, g.b1, g.b2};
    double *acc[] = {sum.w1, sum.w2, sum.b1, sum.b2};
    int sizes[] = {P*H, H*K, H, K};
    double x[P], z[H], a[H], logits[K], out[K], d[K], dh[H];
    FILE *fp = open_data(FIXTURE);
    assert(fp);
    int used = 0, count = 0;
    *loss = 0;
    for(int i = 0; i < N; i++) {
        int target;
        assert(read_sample(fp, &target, x) == DATA_OK);
        if(!selected[i]) continue;
        forward_pass(x,P,z,a,H,logits,out,K,m->w1,m->w2,m->b1,m->b2);
        *loss += loss_from_logits(logits,K,target);
        double labels[K] = {0};
        labels[target] = 1;
        backpropagate(labels,out,x,a,m->w2,d,dh,g.w2,g.w1,g.b1,g.b2,K,H,P);
        used++;
        count++;
        for(int t = 0; t < 4; t++)
            for(int j = 0; j < sizes[t]; j++) acc[t][j] += grad[t][j];
        if(used == batch || count == 5) {
            for(int t = 0; t < 4; t++)
                for(int j = 0; j < sizes[t]; j++) {
                    vel[t][j] = beta * vel[t][j] + acc[t][j] / used;
                    p[t][j] -= rate * vel[t][j];
                    acc[t][j] = 0;
                }
            used = 0;
        }
    }
    close_data(fp);
    *loss /= count;
}

static void compare(int batch, double beta)
{
    unsigned char tr[N] = {1,0,1,1,0,1,1,0}, va[N] = {0,1,0,0,1,0,0,1};
    Params m = {0}, ref, v = {0};
    srand(111);
    init_weight(m.w1,P*H);
    init_weight(m.w2,H*K);
    ref = m;
    PixelRun r = {0};
    assert(pixel_open(&r,FIXTURE,tr,N,H,batch,beta,101,m.w1));
    for(int epoch = 0; epoch < 3; epoch++) {
        double rate = 0.01/(epoch+1), l, ref_l, acc, ref_a;
        reference(&ref,&v,beta,batch,tr,rate,&ref_l);
        assert(pixel_epoch(&r,m.w1,m.w2,m.b1,m.b2,0,0,rate,&l) == 5);
        near(&ref_l,&l,1);
        near(ref.w1,m.w1,P*H);
        near(ref.w2,m.w2,H*K);
        near(ref.b1,m.b1,H);
        near(ref.b2,m.b2,K);
        assert(evaluate_dataset(FIXTURE,m.w1,m.w2,m.b1,m.b2,P,H,K,va,N,&ref_l,&ref_a)==3);
        assert(pixel_validate(&r,m.w2,m.b1,m.b2,&l,&acc)==3);
        near(&ref_l,&l,1);
        assert(acc == ref_a);
    }
    assert(pixel_epoch(&r,m.w1,m.w2,m.b1,m.b2,0,0,NAN,&(double){0}) < 0);
    /* 变换不得污染任何一张缓存图像。 */
    double copy[N*P];
    memcpy(copy,r.images,sizeof(copy));
    assert(pixel_epoch(&r,m.w1,m.w2,m.b1,m.b2,1,1,0.01,&(double){0})==5);
    assert(memcmp(copy,r.images,sizeof(copy)) == 0);
    pixel_close(&r);
}

int main(void)
{
    FILE *fp = fopen(FIXTURE,"wb");
    assert(fp);
    for(int i = 0; i < N; i++) {
        assert(fprintf(fp,"%d",i) > 0);
        for(int j = 0; j < P; j++) assert(fprintf(fp,",%d", (j+i)%3 ? 0 : (i+j)%256)>0);
        assert(fputc('\n',fp)!=EOF);
    }
    assert(fclose(fp)==0);
    compare(1,0); compare(3,0); compare(8,0); compare(1,0.7);
    puts("pixel: matched dense reference over 3 epochs, including tails, velocity and validation");
    return 0;
}
