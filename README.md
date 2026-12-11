# 手写汉字识别 MLP

C 语言程序读取课程 CSV，训练包含一个 tanh 隐藏层的 MLP，并对验证损失最低的模型进行独立测试。基础源码来自原 MLP 项目提交 b459eef。本仓库用于课程作业。

| 分支 | 运行方式 |
| --- | --- |
| main | 逐样本 SGD，每个训练样本更新一次参数 |
| mini-batch | 小批量 SGD，使用 --batch-size 指定批量大小，默认 32 |
| gradient-check | 中心差分校验，运行独立 C 程序 |
| momentum | 逐样本动量法，使用 --momentum 指定动量系数，默认 0.9 |

在 Windows PowerShell 中，进入仓库根目录。需要 GCC 和 Python 3.11 或更新版本。课程数据文件位于 dataset 目录。换机器时，请把原始 train.csv、test.csv 和 label_map.csv 复制到该目录。

    py -3.13 .\experiment.py build
    .\build\mlp.exe --help
    .\build\mlp.exe --hidden 32 --learning-rate 0.01 --epochs 20 --patience 0 --min-delta 0

正式实验从各分支的 Git 提交编译，当前检出的分支保持不变。

    py -3.13 .\experiment.py run

也可以指定实验名，例如 run baseline width16 width64，或用 --output results-repeat 改用新的结果目录。完整结果保存在 results 中。每组包含原始控制台日志、逐轮 CSV、运行参数与数据哈希，以及验证损失最低的一份模型。分层比例为 80/20，随机种子为 42，训练按原始文件顺序遍历入选样本。

训练损失使用每个样本在所在批次更新前的预测。验证用该轮结束后的冻结参数。CSV 中的准确率用百分数，train_seconds 对训练轮内的数据读入、前向、反向和参数更新计时。run_seconds 另外包含预检、验证、保存与最终测试。

C 源代码保留原项目的 GBK/CP936 注释编码。README 和 Python 脚本采用 UTF-8。
