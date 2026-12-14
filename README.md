# 手写汉字识别 MLP

C11 实现 1024 → H → 40 的全连接网络。32 × 32 灰度图逐像素除以 255，隐藏层用 tanh，输出层用 Softmax，损失由 logits 的稳定交叉熵计算。所有前向、反向、更新、分层划分、图片变换和评测均在 C 中完成。Python 只用于构建、运行、核对数据和制图。

| 分支 | 作业内容 |
| --- | --- |
| main | 每个样本更新一次参数的 SGD |
| mini-batch | 用 --batch-size 指定每批样本数，默认 32，末批除以实际数量 |
| momentum | 逐样本动量法，--momentum 默认 0.9，设为 0 即逐样本 SGD |
| gradient-check | 独立中心差分程序 gradient_check.c，逐项验证两层权重和偏置 |

## 程序结构

所有训练方式共用一条计算路径。可以按下表从入口跟到一次完整更新。

| 模块 | 负责的工作 |
| --- | --- |
| main.c | 解析参数，调用 fit 组织训练与验证，用 test_model 测试选出的模型 |
| data.c | load_dataset 读取并归一化 CSV，split_dataset 分层抽样，只保存两组下标 |
| pixel.c | transform_image 进行仿射变换和双线性插值，只写单张临时图像 |
| mlp.c | 创建和初始化网络，forward_pass 计算概率与损失，backpropagate 计算两层误差 |
| train.c | train_epoch 洗牌并取样，train_step 调用传播函数和 update_row，evaluate_dataset 统一评估 |
| train_control.c | 计算每轮学习率，记录最低验证损失，判断早停 |
| model_io.c | 在内存布局与文件布局之间转换，读写和检查模型文件 |
| gradient_check.c | 在 gradient-check 分支用中心差分检查 train_step 累计的梯度 |

第一层权重在内存中按 [像素][隐藏节点] 连续排列。初始值直接写到对应位置，训练、验证、测试均使用这个布局。只有读写文件时才映射到原有的 [隐藏节点][像素] 顺序。四个分支均可评估既有的 SGD、小批量和动量模型。

## 复现优化配置

在任意一个训练分支的仓库根目录执行下列命令。第一条编译当前分支，第二条直接训练该分支的入选配置并评估最佳模型。

    py -3.13 experiment.py build
    .\build\mlp.exe --tuned

--tuned 必须放在首位，可在后面追加选项，例如 --tuned --train-seed 73 --validation-only 1。不加该开关时沿用原实验默认参数，执行的训练代码完全相同。各模式都在内存中保留验证损失最低的模型，正常结束后写盘一次。训练时使用 256 个隐藏节点、96 轮、Xavier 初始化、打乱样本和余弦衰减，末轮学习率为初值的 5%。

| 分支 | 初始学习率 | 增强强度 | 训练种子 | 额外设置 |
| --- | ---: | ---: | ---: | --- |
| main | 0.012 | 1.3 | 103 | 逐样本更新 |
| mini-batch | 0.18 | 1.0 | 43 | 每批 16 张 |
| momentum | 0.002 | 1.0 | 43 | 动量系数 0.8 |

入选配置按验证集决定，预设种子取该组验证准确率最高者，并列时使用预先指定顺序的首个种子。报告给出全部三个种子的测试结果。gradient-check 的训练入口与 main 相同，梯度检查另行编译。审查记录见 REVIEW.md。

## 构建与测试

在仓库根目录使用 GCC 与 Python 3.12 或更新版本。数据放在 dataset 下，保留原始 train.csv、test.csv、label_map.csv，不要加入 Git。C 文件沿用 GBK，Python 和说明文件使用 UTF-8。

    py -3.13 tests/verify.py
    py -3.13 experiment.py build
    .\build\mlp.exe --help
    .\build\mlp.exe --hidden 32 --learning-rate 0.01 --epochs 20 --patience 0 --min-delta 0

构建脚本对本机 CPU 开启优化并禁止浮点乘加收缩。要在另一台机器运行，请重新构建。直接编译可用下列命令。

    gcc -std=c11 -O3 -ffp-contract=off main.c mlp.c train.c data.c model_io.c train_control.c pixel.c -lm -o mlp.exe

在 gradient-check 分支另行执行下列命令。程序输出 CSV，失败时返回非零值。三个差分步长各检查 81 项。

    gcc -std=c11 -O3 -ffp-contract=off gradient_check.c mlp.c train.c pixel.c -lm -o check.exe
    .\check.exe

## 训练与评测

默认保留原实验的划分、初始化、文件顺序和学习率。划分种子固定为 42。--train-seed 0 保留旧版划分后连续初始化的随机数序列，指定正整数时只重置训练随机数。划分标识是按原行顺序计算的训练标记 FNV-1a 64 位值。另存数据文件的 SHA-256 才能核对数据内容。

    .\build\mlp.exe --hidden 192 --epochs 48 --learning-rate 0.012 --patience 0 --min-delta 0 --train-seed 43 --shuffle 1 --xavier 1 --augment 1 --final-ratio 0.06 --validation-only 1

- --shuffle 1 每轮打乱训练行。--xavier 1 将均匀初始化范围调为 ±sqrt(6/(输入数+输出数))。--final-ratio 指定余弦退火末轮学习率与首轮的比值。
- --augment 只调整训练图像。强度 1 时以约 80% 的概率做中心仿射变换，平移不超过 1.7 像素，两个轴的缩放系数在 0.86 至 1.14 之间，倾斜与剪切系数的绝对值上限为 0.14 和 0.13。采用双线性插值与零填充。强度 0 表示关闭。
- --validation-only 1 跳过测试文件，只在内存中保留验证损失最低的模型，正常结束时写出并校验。省略该选项时，程序还会在训练结束后用最佳模型评估测试集。
- 选定配置后执行 .\build\mlp.exe --evaluate 模型路径 --test-dataset dataset/test.csv 载入已保存的最佳模型，仅进行测试。文件沿用旧版格式，具体调参选项和实际种子另见各次实验的 run.json。

## 复测旧配置

    py -3.13 experiment.py run --output results/unified/control

从各分支的提交提取源码构建，保持当前分支不变。也可使用 run baseline width16 width64 等子集。指定全新输出目录，避免混入旧记录。每组保留控制台日志、逐轮 CSV、运行参数、数据哈希和最佳模型。

训练损失是每个样本所在批次更新前的平均交叉熵。验证使用轮末冻结参数。准确率单位为 %。train_seconds 统计每轮从内存取样、增强、前向、反向及更新的用时。run_seconds 包括数据预检、缓存、验证、写盘及相应的测试步骤。与旧版比较速度时以同一运行方式的完整耗时为准。

普通 SGD 和小批量法可跳过输入为零的权重行。动量法在输入为零时仍需衰减历史速度。单元测试使用可手算的样本检查尾批、速度、冻结评估和原图保护，跨分支测试检查批量为 1 或动量为 0 时能否复现逐样本 SGD。

## 第二轮训练和报告数据

下列命令以仓库根目录为起点。新实验使用 results/unified，原实验的 results/pixel-v2 和其中固定的源码版本保持不变。复测时给各次 runs.py 命令传入相同的新目录，例如 --output results/repeat-v2，第一轮输出到该目录下的 control。不要覆盖 results 中的原始作业记录。

    py -3.13 tests/branches.py
    py -3.13 runs.py check
    py -3.13 runs.py audit
    py -3.13 runs.py screen --workers 3
    py -3.13 runs.py repeat --workers 3
    py -3.13 runs.py refine --workers 3
    py -3.13 runs.py select
    py -3.13 runs.py test
    py -3.13 plot_results.py --results results/unified --output report/figures/unified

- check 运行数值校验。audit 核对原实验与 control 的输入哈希、配置及逐轮结果，需要保留原 results/summary.csv 和相应子目录。
- screen 包含 13 次 H = 128、36 轮的单种子实验和三组 H = 256、96 轮的训练。repeat 对后三组各补两个随机种子。refine 分别对逐样本 SGD 的增强强度和小批量 SGD 的学习率再作三个种子的对照。workers 仅影响并发数量与耗时。各阶段之间依次运行即可。
- select 校验 28 次训练记录并写出选择清单。对每次训练按最低验证交叉熵选轮次，对同一分支的入围配置按三个种子的平均验证准确率排序。并列时比较标准差和平均验证损失。除独立复测原配置之外，只有 test 会读取测试集。测试时不重新训练，记录已选的 9 个模型在完整测试集上的准确率，按分支报告均值和样本标准差。
- source.json 固定编译器版本记录、训练文件摘要和分支提交。需要中断后继续时，在原目录重跑相应阶段，已完成且配置、版本、模型哈希一致的实验会复用。更换数据、编译器、代码或实验设计时请另用新目录。
- plot_results.py 由实验 CSV 绘制报告增补图表，需要 Matplotlib 和 Microsoft YaHei。另选数据时传入 --results results/repeat-v2 和新的 --output 目录。

控制实验保留文件原序和种子 42。第二轮改变初始化、增强及学习率，实际参数见 validation.csv，每轮指标及每个模型的完整调用参数见各子目录 epochs.csv、run.json。目录中保存的模型是推理快照，不含训练过程的动量状态。
