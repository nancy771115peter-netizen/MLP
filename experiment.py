"""Build the checked-in C program and collect reproducible course experiments."""
import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import re
import subprocess
import tarfile
from time import perf_counter

ROOT = Path(__file__).resolve().parent
SOURCES = ("main.c", "mlp.c", "data.c", "train.c", "train_control.c", "model_io.c", "pixel.c")
GRADIENT_SOURCES = ("gradient_check.c", "mlp.c", "train.c", "pixel.c", "data.c")
CFLAGS = ("-std=c11", "-O3", "-march=native", "-ffp-contract=off", "-fno-math-errno",
          "-Wall", "-Wextra", "-Wpedantic")
EPOCH_COUNT = 20
SEED = 42
# 隐藏层规模和学习率两组实验共用同一组基准结果，隐藏层有 32 个神经元，学习率为 0.01
# 各项依次为代码分支、隐藏层大小、学习率、批量大小和动量系数
CASES = {
    "width16": ("main", 16, 0.01, 1, 0.0),
    "baseline": ("main", 32, 0.01, 1, 0.0),
    "width64": ("main", 64, 0.01, 1, 0.0),
    "rate003": ("main", 32, 0.003, 1, 0.0),
    "rate030": ("main", 32, 0.03, 1, 0.0),
    "batch32": ("mini-batch", 32, 0.01, 32, 0.0),
    "momentum09": ("momentum", 32, 0.01, 1, 0.9),
}
# 按训练程序的输出格式提取样本数、逐轮指标、停止原因和最终测试结果
NUMBER = r"([-+0-9.eE]+)"
SPLIT = re.compile(r"Train: (\d+) \| validation: (\d+) \| test: (\d+)")
EPOCH = re.compile(
    rf"Epoch (\d+)/(\d+) \| online_train_loss={NUMBER} \| validation_loss={NUMBER}"
    rf" \| validation_accuracy={NUMBER}% \| best_epoch=(\d+) \| no_progress=(\d+)"
    rf" \| train_seconds={NUMBER}"
)
STOP = re.compile(
    rf"Stopped: (\S+) \| epochs_completed=(\d+) \| best_epoch=(\d+)"
    rf" \| best_validation_loss={NUMBER} \| model=(.+)"
)
TEST = re.compile(rf"Final test \| samples=(\d+) \| test_loss={NUMBER} \| test_accuracy={NUMBER}%")


# 在项目根目录执行命令，去掉输出两端的空白，便于记录版本信息
def capture(command):
    return subprocess.check_output(command, cwd=ROOT, text=True, encoding="utf-8").strip()


# 将指定目录下的源文件编译成独立的可执行程序
def compile_program(source_dir, executable, sources=SOURCES):
    executable.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["gcc", *CFLAGS, *sources, "-lm", "-o", str(executable)],
        cwd=source_dir, check=True,
    )


# 按指定提交编译，控制实验、调优和跨分支测试使用同一个源码提取入口
def committed_binary(branch, revision=None):
    if revision is None:
        revision = capture(["git", "rev-parse", f"refs/heads/{branch}"])
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("Expected a full Git commit hash")
    source_dir = ROOT / "build" / revision
    if not source_dir.is_dir():
        source_dir.mkdir(parents=True)
        archive = subprocess.check_output(["git", "archive", revision], cwd=ROOT)
        with tarfile.open(fileobj=io.BytesIO(archive)) as saved:
            saved.extractall(source_dir, filter="data")
    check = branch == "gradient-check"
    executable = source_dir / ("check.exe" if check else "mlp.exe")
    if not executable.is_file():
        compile_program(source_dir, executable, GRADIENT_SOURCES if check else SOURCES)
    return executable, revision


# 以第一条记录的字段名作为表头，每条记录写入一行
def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


# 两轮实验都按同一规则检查训练预算、逐轮顺序、最佳检查点和实际更新次数
def read_history(stdout, training_count, batch_size, epochs):
    stops = list(STOP.finditer(stdout))
    if len(stops) != 1:
        raise ValueError("Expected exactly one normal stop record")
    reason, completed, best_epoch, best_loss, model_path = stops[0].groups()
    if int(completed) != epochs or reason != "max_epochs":
        raise ValueError("Unexpected epoch budget or stop reason")
    # 最后一批即使没有凑满也会更新一次，所以更新次数要向上取整
    updates_per_epoch = math.ceil(training_count / batch_size)
    rates = re.findall(r" \| rate=" + NUMBER, stdout)
    if len(rates) != epochs:
        raise ValueError("Unexpected learning-rate count")
    history = []
    accumulated_seconds = 0.0
    # 按轮次检查记录是否连续，累计训练耗时只计算各轮训练部分
    for match in EPOCH.finditer(stdout):
        epoch, max_epochs, train_loss, val_loss, val_accuracy, best, _, seconds = match.groups()
        if int(epoch) != len(history) + 1 or int(max_epochs) != epochs:
            raise ValueError("Unexpected epoch order reported by trainer")
        train_seconds = float(seconds)
        accumulated_seconds += train_seconds
        history.append({
            "epoch": int(epoch), "rate": float(rates[len(history)]), "online_train_loss": float(train_loss),
            "validation_loss": float(val_loss), "validation_accuracy_pct": float(val_accuracy),
            "best_epoch_so_far": int(best), "train_seconds": train_seconds,
            "cumulative_train_seconds": round(accumulated_seconds, 6),
            "cumulative_updates": int(epoch) * updates_per_epoch,
        })
    if len(history) != epochs or not 1 <= int(best_epoch) <= len(history):
        raise ValueError("Missing epochs or invalid best-model selection")
    # 用逐轮记录核对最佳轮次，损失相同时取最早出现的一轮
    best = history[int(best_epoch) - 1]
    if best["validation_loss"] != float(best_loss) or best != min(history, key=lambda row: row["validation_loss"]):
        raise ValueError("Saved model is not the minimum validation-loss checkpoint")
    return history, best, model_path.replace("\\", "/")


def read_metrics(stdout, settings):
    split = SPLIT.search(stdout)
    tests = list(TEST.finditer(stdout))
    if split is None or len(tests) != 1:
        raise ValueError("Expected dataset counts and exactly one test result")
    training_count, validation_count, expected_test = map(int, split.groups())
    test_count, test_loss, test_accuracy = tests[0].groups()
    if int(test_count) != expected_test:
        raise ValueError("Unexpected test count")
    history, best, model_path = read_history(
        stdout, training_count, settings["batch_size"], settings["epochs"])
    return history, {
        "training_samples": training_count, "validation_samples": validation_count,
        "test_samples": expected_test, "updates_per_epoch": history[0]["cumulative_updates"],
        "best_epoch": best["epoch"], "best_validation_loss": best["validation_loss"],
        "best_validation_accuracy_pct": best["validation_accuracy_pct"],
        "test_loss": float(test_loss), "test_accuracy_pct": float(test_accuracy),
        "total_train_seconds": history[-1]["cumulative_train_seconds"],
        "model_file": model_path,
    }


# 运行一组实验，将使用的参数、日志、最佳模型和逐轮数据放在同一目录下
def run_case(case, output_root, data_files, compiler):
    branch, hidden, rate, batch_size, momentum = CASES[case]
    executable, revision = committed_binary(branch)
    case_dir = output_root / case
    metadata = case_dir / "run.json"
    settings = {
        "case": case, "branch": branch, "commit": revision,
        "hidden": hidden, "learning_rate": rate, "batch_size": batch_size,
        "momentum": momentum, "epochs": EPOCH_COUNT, "seed": SEED, "patience": 0,
        "min_delta": 0, "compiler": compiler, "dataset_sha256": data_files,
    }
    # 只有配置相同且逐轮结果文件仍在时才跳过已完成的实验
    if metadata.exists():
        recorded = json.loads(metadata.read_text(encoding="utf-8"))
        if recorded["settings"] != settings or not (case_dir / "epochs.csv").is_file():
            raise ValueError(f"{case_dir} contains a different experiment. Select another --output.")
        print(f"{case}: already complete", flush=True)
        return
    case_dir.mkdir(parents=True, exist_ok=False)
    # 统一训练轮数并关闭提前停止，便于在相同轮次比较各组结果
    arguments = [
        "--dataset", "dataset/train.csv", "--test-dataset", "dataset/test.csv",
        "--hidden", str(hidden), "--learning-rate", str(rate), "--epochs", str(EPOCH_COUNT),
        "--patience", "0", "--min-delta", "0", "--model-dir", str(case_dir / "models"),
    ]
    # 只向实现对应算法的分支传入批量大小或动量系数
    if branch == "mini-batch":
        arguments += ["--batch-size", str(batch_size)]
    if branch == "momentum":
        arguments += ["--momentum", str(momentum)]
    print(f"{case}: training {EPOCH_COUNT} epochs", flush=True)
    # 单独记录整个训练程序的运行时间，其中还包括验证、模型保存和测试
    started = perf_counter()
    with (case_dir / "console.txt").open("wb") as log:
        subprocess.run([str(executable), *arguments], cwd=ROOT,
                       stdout=log, stderr=subprocess.STDOUT, check=True)
    elapsed = perf_counter() - started
    stdout = (case_dir / "console.txt").read_text(encoding="ascii")
    history, summary = read_metrics(stdout, settings)
    summary["run_seconds"] = round(elapsed, 3)
    model_path = ROOT / summary["model_file"]
    if not model_path.is_file():
        raise ValueError("Expected best-model file was not written by the trainer")
    # 确认最佳模型文件存在后，再保存逐轮指标和本次实验的完整记录
    write_csv(case_dir / "epochs.csv", history)
    metadata.write_text(json.dumps(
        {"settings": settings, "arguments": arguments, "summary": summary}, indent=2
    ) + "\n", encoding="utf-8")
    print(f"{case}: test accuracy {summary['test_accuracy_pct']:.3f}%", flush=True)


# 记录数据文件的校验值和编译器版本，便于核对各组实验使用的环境
def run_experiments(cases, output_root):
    data_files = {}
    for name in ("train.csv", "test.csv", "label_map.csv"):
        with (ROOT / "dataset" / name).open("rb") as data:
            data_files[name] = hashlib.file_digest(data, "sha256").hexdigest()
    compiler = capture(["gcc", "-dumpfullversion"])
    for case in cases:
        run_case(case, output_root, data_files, compiler)
    # 汇总输出目录中所有已完成的实验，保留以前单独运行的组别
    summaries = []
    for case in CASES:
        path = output_root / case / "run.json"
        if path.is_file():
            record = json.loads(path.read_text(encoding="utf-8"))
            settings = record["settings"]
            summaries.append({
                name: settings[name] for name in (
                    "case", "branch", "commit", "hidden", "learning_rate",
                    "batch_size", "momentum", "epochs", "seed"
                )
            } | record["summary"])
    write_csv(output_root / "summary.csv", summaries)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="action", required=True)
    subcommands.add_parser("build", help="Build currently checked-out sources")
    experiment = subcommands.add_parser("run", help="Run the committed experiment cases")
    experiment.add_argument("cases", nargs="*", metavar="CASE",
                            help="Available cases: " + ", ".join(CASES))
    experiment.add_argument("--output", default="results/unified/control", type=Path,
                            help="Path relative to the repository root")
    args = parser.parse_args()
    # 单独构建时使用当前工作目录的源码，运行对照实验时使用各分支已提交的版本
    if args.action == "build":
        compile_program(ROOT, ROOT / "build" / "mlp.exe")
    else:
        cases = args.cases or list(CASES)
        if any(case not in CASES for case in cases):
            parser.error("unknown case; choose from " + ", ".join(CASES))
        if args.output.is_absolute() or ".." in args.output.parts:
            parser.error("--output must stay inside the repository")
        run_experiments(cases, args.output)


if __name__ == "__main__":
    main()
