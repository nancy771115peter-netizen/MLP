"""Generate the revision figures from the recorded CSV data (Python & Matplotlib)."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

ROOT = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--results", type=Path, default=Path("results/pixel-v2"))
parser.add_argument("--output", type=Path, default=Path("report/figures/pixel-v2"))
args = parser.parse_args()
source, out = ROOT/args.results, ROOT/args.output
out.mkdir(exist_ok=True, parents=True)
font_manager.findfont("Microsoft YaHei", fallback_to_default=False)
plt.rcParams.update({
    "font.family":"Microsoft YaHei", "font.size":11, "axes.unicode_minus":False,
    "axes.spines.top":False, "axes.spines.right":False, "axes.labelcolor":"#26332b",
    "text.color":"#26332b", "xtick.color":"#26332b", "ytick.color":"#26332b",
    "axes.edgecolor":"#aab8ae", "axes.axisbelow":True, "grid.color":"#dce5df",
    "grid.linewidth":0.75, "lines.linewidth":2.0, "legend.frameon":False})
palette=("#16653b","#316ca5","#a64a1d")
styles=("-","--","-.")
names=("逐样本 SGD","小批量 SGD","动量法")

def load(file):
    with file.open(encoding="utf-8",newline="") as f:
        return list(csv.DictReader(f))

def curve(ax, items, metric, label, x="epoch"):
    for (case, name),color,style in zip(items,palette,styles):
        data=load(source/case/"epochs.csv")
        ax.plot([float(r[x]) for r in data], [float(r[metric]) for r in data],
                color=color, linestyle=style, label=name)
    if x=="epoch":
        ax.set_xticks([1,6,12,18,24,30,36])
        ax.set_xlabel("训练轮次")
    else:
        ax.set_xlabel("累计训练耗时（秒）")
        ax.xaxis.set_major_locator(MaxNLocator(5))
    ax.set_ylabel(label)
    ax.grid(axis="y")
    ax.legend(loc="best",fontsize=9.5)

def save(fig,name):
    fig.savefig(out/name,dpi=260,facecolor="white")
    plt.close(fig)

fig,axes=plt.subplots(1,2,figsize=(8.9,3.15),layout="constrained")
pair=[("sgd_base","开启增强"),("sgd_noaug","关闭增强")]
curve(axes[0],pair,"validation_accuracy_pct","验证准确率（%）")
curve(axes[1],pair,"validation_loss","平均验证交叉熵")
save(fig,"augmentation.png")

fig,axes=plt.subplots(1,2,figsize=(8.9,3.25),layout="constrained")
opts=list(zip(("sgd_base","mb_base","mom_base"),names))
curve(axes[0],opts,"validation_accuracy_pct","验证准确率（%）")
curve(axes[1],opts,"validation_accuracy_pct","验证准确率（%）","cumulative_train_seconds")
for axis in axes:
    axis.set_ylim(35,91)
    axis.set_yticks([40,50,60,70,80,90])
save(fig,"convergence.png")

if (source/"summary.csv").is_file():
    old={r["case"]:float(r["accuracy_pct"]) for r in load(source/"replay.csv")}
    new={r["branch"]:r for r in load(source/"summary.csv")}
    fig,ax=plt.subplots(figsize=(8.9,3.5),layout="constrained")
    b=[old[k] for k in ("baseline","batch32","momentum09")]
    s=[new[k] for k in ("main","mini-batch","momentum")]
    a=[float(r["mean_pct"]) for r in s]
    err=[float(r["sd_pct"]) for r in s]
    bar1=ax.bar([i-0.18 for i in range(3)],b,0.34,color="#96b4cc",label="原配置（H = 32，单次）")
    bar2=ax.bar([i+0.18 for i in range(3)],a,0.34,yerr=err,
                error_kw={"ecolor":"#233e33","capsize":4,"elinewidth":1.3},
                color=palette[0],label="优化配置（H = 256，3 次均值 ± 标准差）")
    ax.bar_label(bar1,fmt="%.2f",padding=3,fontsize=10.5)
    ax.bar_label(bar2,fmt="%.2f",padding=4,fontsize=10.5)
    ax.set_xticks(range(3),names)
    ax.set_ylim(0,104)
    ax.set_ylabel("测试准确率（%）")
    ax.grid(axis="y")
    ax.legend(loc="lower center",bbox_to_anchor=(0.5,1),ncol=2,fontsize=10)
    save(fig,"test.png")
