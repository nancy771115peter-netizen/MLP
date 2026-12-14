"""Compile and run the stand-alone C tests in an isolated scratch directory."""
from pathlib import Path
import subprocess
import tempfile

root = Path(__file__).resolve().parents[1]
sources = ["data.c", "mlp.c", "model_io.c", "pixel.c", "train.c", "train_control.c"]
(root/"build").mkdir(exist_ok=True)
with tempfile.TemporaryDirectory(dir=root/"build") as scratch:
    work = Path(scratch)
    for folder in ("training_control", "course_sgd"):
        (work/"build"/folder).mkdir(parents=True, exist_ok=True)
    for src in sources:
        subprocess.run(["gcc", "-std=c11", "-O3", "-Wall", "-Wextra", "-Wpedantic",
                        "-Werror", "-march=native", "-ffp-contract=off", "-fno-math-errno",
                        "-c", str(root/src)], cwd=work, check=True)
    for test in sorted((root/"tests").glob("test_*.c")):
        exe = work/(test.stem + ".exe")
        subprocess.run(["gcc", "-std=c11", "-O2", "-Wall", "-Wextra", "-Wpedantic", "-Werror",
                        str(test), *[p.name for p in work.glob("*.o")], "-lm", "-o", str(exe)],
                       cwd=work, check=True)
        result = subprocess.run([str(exe)], cwd=work, stderr=subprocess.PIPE)
        if result.returncode:
            raise RuntimeError(f"{test.name}: {result.returncode}, {result.stderr!r}")
