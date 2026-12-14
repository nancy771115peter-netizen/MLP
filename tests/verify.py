"""Build and exercise the current checkout without including main.c in a test."""
from pathlib import Path
import subprocess
import sys
import tempfile

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
import experiment as ex


def check_options(executable, work):
    # 从正式程序入口检查选项，避免包含 main.c 并临时给 main 改名
    def run(*args):
        return subprocess.run([executable, *args], cwd=work, capture_output=True)

    for option, values in {
        "--patience": ("-1", "1.5", "10001", "999999999999999999999999999999", ""),
        "--min-delta": ("-0.01", "nan", "inf", "1e9999", "1e-9999", "0.001junk", ""),
        "--model-dir": ("",), "--learning-rate": ("0", "-1"),
        "--hidden": ("0", "2049"), "--epochs": ("0", "10001"),
        "--augment": ("nan", "2.1"), "--train-seed": ("-1",),
        "--final-ratio": ("0",), "--xavier": ("yes",),
        "--shuffle": ("2",), "--validation-only": ("2",),
    }.items():
        for value in values:
            result = run(option, value)
            assert result.returncode == 2 and b"Invalid value" in result.stderr, (option, value)
    assert b"Duplicate option" in run("--patience", "2", "--patience", "3").stderr
    assert b"missing value" in run("--model-dir").stderr
    assert b"Use --help" in run("--evaluate", "x", "--epochs", "2").stderr
    assert b"Use --help" in run("--tuned", "--evaluate", "x").stderr

    # 用五张空白图运行一轮，检查训练参数的两个边界以及科学计数法
    (work/"tiny.csv").write_text(("0" + ",0"*1024 + "\n")*5, encoding="ascii")
    for patience, minimum in [("0", "0"), ("10000", "1e-4")]:
        result = run("--dataset", "tiny.csv", "--validation-only", "1", "--epochs", "1",
                     "--patience", patience, "--min-delta", minimum, "--model-dir", "custom")
        assert result.returncode == 0, result.stderr
        log = result.stdout.decode("ascii")
        saved = work / ex.STOP.search(log)[5].strip()
        assert saved.is_file() and saved.parent.parent.name == "custom"
        assert f"Patience: {patience} " in log
        assert float(log.split("min_delta=")[1].split()[0]) == float(minimum)
    print("PASS: command-line options")


def main():
    (root/"build").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root/"build") as scratch:
        work = Path(scratch)
        for folder in ("training_control", "course_sgd"):
            (work/"build"/folder).mkdir(parents=True, exist_ok=True)
        cc = ["gcc", *ex.CFLAGS, "-Werror"]
        subprocess.run([*cc, "-c", *(root/src for src in ex.SOURCES)], cwd=work, check=True)
        objects = [p for p in work.glob("*.o") if p.stem != "main"]
        for test in sorted((root/"tests").glob("test_*.c")):
            exe = work/(test.stem + ".exe")
            subprocess.run([*cc, test, *objects, "-lm", "-o", exe], cwd=work, check=True)
            result = subprocess.run([exe], cwd=work, stderr=subprocess.PIPE)
            if result.returncode:
                raise RuntimeError(f"{test.name} failed: {result.stderr!r}")
        program = work/"mlp.exe"
        subprocess.run(["gcc", "main.o", *objects, "-lm", "-o", program], cwd=work, check=True)
        check_options(program, work)


if __name__ == "__main__":
    main()
