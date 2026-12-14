# 手写汉字识别 MLP

C11 实现 1024 → H → 40 的全连接网络。32 × 32 灰度图逐像素除以 255，隐藏层用 tanh，输出层用 Softmax，损失由 logits 的稳定交叉熵计算。所有前向、反向、更新、分层划分、图片变换和评测均在 C 中完成。Python 只用于构建、运行、核对数据和制图。

| 分支 | 作业内容 |
| --- | --- |
| main | 每个样本更新一次参数的 SGD |
| mini-batch | 用 --batch-size 指定每批样本数，默认 32，末批除以实际数量 |
| momentum | 逐样本动量法，--momentum 默认 0.9，设为 0 即逐样本 SGD |
| gradient-check | 独立中心差分程序 gradient_check.c，逐项验证两层权重和偏置 |

## 构建与测试

在仓库根目录使用 GCC 与 Python 3.12 或更新版本。数据放在 dataset 下，保留原始 train.csv、test.csv、label_map.csv，不要加入 Git。C 文件沿用 GBK，Python 和说明文件使用 UTF-8。

    py -3.13 tests/verify.py
    py -3.13 experiment.py build
    .\build\mlp.exe --help
    .\build\mlp.exe --hidden 32 --learning-rate 0.01 --epochs 20 --patience 0 --min-delta 0

构建脚本对本机 CPU 开启优化并禁止浮点乘加收缩。要在另一台机器运行，请重新构建。直接编译可用下列命令。

    gcc -std=c11 -O3 -ffp-contract=off main.c mlp.c train.c data.c model_io.c train_control.c pixel.c -lm -o mlp.exe

在 gradient-check 分支另行执行下列命令。程序输出 CSV，失败时返回非零值。三个差分步长各检查 81 项。

    gcc -std=c11 -O3 -ffp-contract=off gradient_check.c mlp.c -lm -o check.exe
    .\check.exe

## 训练与评测

默认保留原实验的划分、初始化、文件顺序和学习率。划分种子固定为 42。--train-seed 0 保留旧版划分后连续初始化的随机数序列，指定正整数时只重置训练随机数。划分标识是按原行顺序计算的训练标记 FNV-1a 64 位值。另存数据文件的 SHA-256 才能核对数据内容。

    .\build\mlp.exe --hidden 192 --epochs 48 --learning-rate 0.012 --patience 0 --min-delta 0 --train-seed 43 --shuffle 1 --xavier 1 --augment 1 --final-ratio 0.06 --validation-only 1

- --shuffle 1 每轮打乱训练行。--xavier 1 将均匀初始化范围调为 ±sqrt(6/(输入数+输出数))。--final-ratio 指定余弦退火末轮学习率与首轮的比值。
- --augment 只调整训练图像。强度 1 时以约 80% 的概率做中心仿射变换，平移不超过 1.7 像素，两个轴的缩放系数在 0.86 至 1.14 之间，倾斜与剪切系数的绝对值上限为 0.14 和 0.13。采用双线性插值与零填充。强度 0 表示关闭。
- --validation-only 1 跳过测试文件，只在内存中保留验证损失最低的模型，正常结束时写出并校验。默认模式在每次取得更低的验证损失时写盘，结束后执行测试。调参时使用前一种方式。
- 选定配置后执行 .\build\mlp.exe --evaluate 模型路径 --test-dataset dataset/test.csv 载入已保存的最佳模型，仅进行测试。文件沿用旧版格式，具体调参选项和实际种子另见各次实验的 run.json。

## 复测旧配置

    py -3.13 experiment.py run --output results/pixel-v2/control

从各分支的提交提取源码构建，保持当前分支不变。也可使用 run baseline width16 width64 等子集。指定全新输出目录，避免混入旧记录。每组保留控制台日志、逐轮 CSV、运行参数、数据哈希和最佳模型。

训练损失是每个样本所在批次更新前的平均交叉熵。验证使用轮末冻结参数。准确率单位为 %。train_seconds 统计每轮从内存取样、增强、前向、反向及更新的用时。run_seconds 包括数据预检、缓存、验证、写盘及相应的测试步骤。与旧版比较速度时以同一运行方式的完整耗时为准。

原实现的稠密反向传播保留为数值参照。pixel.c 按像素连续存放第一层权重，跳过零项，并在写出前转回原布局。动量分支在输入为零时仍更新历史速度。测试夹具比较了 3 轮完整参数、最后不满一批的处理、冻结评估和增强前后的原图。
