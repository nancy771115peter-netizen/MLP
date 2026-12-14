"""Integration tests using each branch's commit and a temporary labelled CSV."""
from pathlib import Path
import subprocess
import tempfile
import sys
import re
import csv

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import experiment as ex
from runs import BRANCHES, binaries, check_gradients, digest

def run(exe, args, fail=False):
    process=subprocess.run([exe,*args],stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
    log=process.stdout.decode("ascii",errors="replace").replace("\r\n","\n")
    if (process.returncode!=0)!=fail:
        raise AssertionError(log)
    return log

def fit(exe, flags):
    args=["--dataset","tiny.csv","--test-dataset","missing.csv","--validation-only","1",
          "--epochs","4","--patience","0","--hidden","11","--shuffle","1",
          "--xavier","1","--final-ratio","0.1","--augment","1",*flags]
    log=run(exe,args)
    assert "missing.csv" not in log and not ex.TEST.search(log)
    out=ex.STOP.search(log)
    epochs=ex.EPOCH.findall(log)
    assert len(epochs)==4 and min(float(row[3]) for row in epochs)==float(out[4])
    assert list(map(int,ex.SPLIT.search(log).groups()))==[64,16,0]
    split=re.search(r"Split id=(\w+)",log)[1]
    model=out[5]
    # 不提供可用的训练数据，独立测试应只需要模型文件和评测文件。
    result=run(exe,["--evaluate",model,"--test-dataset","tiny.csv"])
    assert ex.TEST.search(result)[1]=="80" and not ex.EPOCH.search(result)
    return split, digest(model), [row[:7] for row in epochs], result

def compare_preset(exe, extra):
    common=["--dataset","tiny.csv","--validation-only","1","--epochs","4"]
    args=["--hidden","256","--patience","0","--min-delta","0","--shuffle","1",
          "--xavier","1","--final-ratio","0.05"]
    logs=[run(exe,["--tuned",*common]),run(exe,[*common,*args,*extra])]
    assert [a[:7] for a in ex.EPOCH.findall(logs[0])]==[a[:7] for a in ex.EPOCH.findall(logs[1])]
    assert digest(ex.STOP.search(logs[0])[5])==digest(ex.STOP.search(logs[1])[5])

def main():
    import os
    os.chdir(ex.ROOT)
    (ex.ROOT/"build").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=ex.ROOT/"build") as tmp:
        tools=binaries(Path(tmp))
        check_gradients(Path(tmp),tools)
        prev=Path.cwd()
        try:
            os.chdir(tmp)
            with open("tiny.csv","w",newline="") as f:
                writer=csv.writer(f)
                for i in range(80):
                    writer.writerow([i%4]+[(i+j)%256 if (i+j)%5==0 else 0 for j in range(1024)])
            sgd,batch,momentum=[tools[k][0] for k in BRANCHES.values()]
            compare_preset(sgd,["--train-seed","103","--augment","1.3","--learning-rate","0.012"])
            compare_preset(batch,["--train-seed","43","--augment","1","--learning-rate","0.18",
                                  "--batch-size","16"])
            compare_preset(momentum,["--train-seed","43","--augment","1","--learning-rate","0.002",
                                     "--momentum","0.8"])
            seed=["--train-seed","31"]
            a=fit(sgd,seed)
            assert fit(sgd,seed)==a
            assert fit(batch,[*seed,"--batch-size","1"])==a
            assert fit(momentum,[*seed,"--momentum","0"])==a
            b=fit(sgd,["--train-seed","32"])
            assert b[0]==a[0] and b[1]!=a[1] and b[2]!=a[2]
            assert fit(batch,[*seed,"--batch-size","7"])[2]!=a[2]
            assert fit(momentum,[*seed,"--momentum","0.8"])[2]!=a[2]
            for flag,val in [("--train-seed","-1"),("--augment","nan"),("--augment","2.1"),
                             ("--shuffle","2"),("--final-ratio","0"),("--xavier","yes"),
                             ("--validation-only","2")]:
                log=run(sgd,[flag,val],fail=True)
                assert "Invalid value" in log
            run(sgd,["--evaluate","tiny.csv","--epochs","2"],fail=True)
            run(sgd,["--evaluate","tiny.csv","--test-dataset","tiny.csv"],fail=True)
            print("PASS: tuned presets, reproducibility, isolated validation/test, fixed split, B=1 and beta=0, "
                  "argument rejection, 243 numerical derivatives")
        finally:
            os.chdir(prev)

if __name__=="__main__":
    main()
