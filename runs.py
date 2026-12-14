"""Validation-only search and frozen checkpoint testing for the pixel MLP.
Run at the repository root. The first invocation pins all branch revisions.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter
import argparse
import csv
import hashlib
import json
import math
import re
import subprocess
import statistics
import experiment as ex

BRANCHES = {"sgd": "main", "mb": "mini-batch", "mom": "momentum"}
SEEDS = (43, 73, 103)

def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def save(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")

def load(path):
    return json.loads(path.read_text(encoding="utf-8"))

def binaries(root):
    manifest = root/"source.json"
    if not manifest.exists():
        versions = {branch: ex.capture(["git", "rev-parse", "refs/heads/"+branch])
                    for branch in [*BRANCHES.values(), "gradient-check"]}
        save(manifest, {"commits": versions, "compiler": ex.capture(["gcc","-dumpfullversion"]),
                        "train_sha256": digest("dataset/train.csv")})
    source = load(manifest)
    if source["compiler"] != ex.capture(["gcc", "-dumpfullversion"]):
        raise ValueError("Compiler changed: use a new output directory")
    if digest("dataset/train.csv") != source["train_sha256"]:
        raise ValueError("train.csv has changed")
    tools = {}
    for branch, revision in source["commits"].items():
        source_dir = Path("build").resolve()/revision
        if not source_dir.is_dir():
            import io, tarfile
            archive = subprocess.check_output(["git", "archive", revision])
            with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
                tar.extractall(source_dir, filter="data")
        check = branch == "gradient-check"
        exe = source_dir/("check.exe" if check else "mlp.exe")
        if not exe.is_file():
            ex.compile_program(source_dir,exe,("gradient_check.c","mlp.c") if check else ex.SOURCES)
        tools[branch] = (exe, revision)
    return tools

def config(method, hidden, rate, epochs, param, aug=1., shuffle=1, xavier=1, ratio=0.05, seed=43):
    return dict(branch=BRANCHES[method], hidden=hidden, learning_rate=rate, epochs=epochs,
                batch_size=param if method=="mb" else 1, momentum=param if method=="mom" else 0.,
                shuffle=shuffle, xavier=xavier, augment=aug, final_ratio=ratio, train_seed=seed)

def screen():
    # 同一划分、同一个训练种子。对调参候选不运行测试集。
    jobs = {}
    for method, rate, param in [("sgd",0.012,1),("mb",0.18,16),("mom",0.002,0.8)]:
        jobs[method+"_base"] = config(method,128,rate,36,param)
    for name, method, rate, param in [
        ("lr","sgd",0.006,1),("lr","mb",0.32,16),("lr","mom",0.001,0.8),
        ("hi","sgd",0.020,1),("b32","mb",0.32,32),("b90","mom",0.001,0.9)]:
        jobs[method+"_"+name] = config(method,128,rate,36,param)
    for method, rate, param in [("sgd",0.012,1),("mb",0.18,16),("mom",0.002,0.8)]:
        jobs[method+"_wide"] = config(method,256,rate,96,param)
    jobs["sgd_fixed"] = dict(jobs["sgd_base"],final_ratio=1.)
    jobs["sgd_init"] = dict(jobs["sgd_base"],xavier=0)
    jobs["sgd_order"] = dict(jobs["sgd_base"],shuffle=0)
    jobs["sgd_noaug"] = dict(jobs["sgd_base"],augment=0.)
    return jobs

def train(root, tools, item):
    name, conf = item
    d = root/name
    exe, revision = tools[conf["branch"]]
    stamp = d/"run.json"
    if stamp.exists():
        result = load(stamp)
        if result["commit"] != revision or result["settings"] != conf or \
           digest(result["summary"]["model_file"]) != result["model_sha256"]:
            raise ValueError("Mismatching saved configuration or model: "+name)
        return result["summary"]
    d.mkdir(exist_ok=True)
    flags = ["--validation-only", "1", "--patience", "0", "--min-delta", "0",
             "--model-dir", str(d/"models")]
    for k,v in conf.items():
        if k=="branch" or k=="batch_size" and conf["branch"]!="mini-batch" or \
           k=="momentum" and conf["branch"]!="momentum":
            continue
        flags += ["--"+k.replace("_","-"), str(v)]
    print("train",name,flush=True)
    start = perf_counter()
    with (d/"console.txt").open("wb") as f:
        subprocess.run([exe,*flags],stdout=f,stderr=subprocess.STDOUT,check=True)
    elapsed = perf_counter()-start
    out = (d/"console.txt").read_text(encoding="ascii")
    tr, va, te = map(int,ex.SPLIT.search(out).groups())
    if (tr,va,te)!=(7660,1915,0) or ex.TEST.search(out):
        raise ValueError("Unexpected sample counts or test exposure")
    split = re.search(r"Split id=([0-9a-f]+)",out)[1]
    reason, completed, epoch, val_loss, model = ex.STOP.search(out).groups()
    model = Path(model).as_posix()
    rates = re.findall(r" \| rate="+ex.NUMBER,out)
    history, total = [],0.
    for i,m in enumerate(ex.EPOCH.finditer(out)):
        it, budget, tl, vl, acc, best, _, seconds = m.groups()
        total += float(seconds)
        step = math.ceil(tr/conf["batch_size"])
        if int(it)!=i+1 or int(budget)!=conf["epochs"]:
            raise ValueError("Unexpected epoch sequence")
        history.append(dict(epoch=i+1, rate=float(rates[i]), online_train_loss=float(tl),
                            validation_loss=float(vl), validation_accuracy_pct=float(acc),
                            best_epoch_so_far=int(best), train_seconds=float(seconds),
                            cumulative_train_seconds=round(total,6), cumulative_updates=(i+1)*step))
    best = min(history,key=lambda row:row["validation_loss"])
    if reason!="max_epochs" or len(history)!=int(completed) or int(completed)!=conf["epochs"] \
       or best["epoch"]!=int(epoch) or best["validation_loss"]!=float(val_loss):
        raise ValueError("Bad checkpoint or epoch count")
    ex.write_csv(d/"epochs.csv",history)
    summary = dict(case=name,**conf,commit=revision,split_id=split,best_epoch=int(epoch),
                   val_loss=float(val_loss),val_acc=best["validation_accuracy_pct"],
                   train_seconds=round(total,6),run_seconds=round(elapsed,3),model_file=model)
    save(stamp,dict(settings=conf,arguments=flags,commit=revision,summary=summary,
                    model_sha256=digest(model)))
    print(f"done {name}: val={summary['val_acc']:.3f}% best={epoch} elapsed={elapsed:.1f}s",flush=True)
    return summary

def run_jobs(root,tools,jobs,workers):
    with ThreadPoolExecutor(workers) as pool:
        rows=list(pool.map(lambda item:train(root,tools,item),jobs.items()))
    if len({row["split_id"] for row in rows})!=1:
        raise ValueError("Different train/validation split")
    return rows

def repeats():
    return {f"{m}_wide_{s}":dict(screen()[m+"_wide"],train_seed=s)
            for m in BRANCHES for s in SEEDS[1:]}

def refine():
    # 在较宽网络上复核较大的批量学习率，并试验更强的训练图像变换。
    return {f"{m}_alt_{s}":dict(screen()[m+"_wide"],train_seed=s,**changes)
            for s in SEEDS for m,changes in [
                ("mb",dict(learning_rate=0.32)),("sgd",dict(augment=1.3))]}

def check_gradients(root,tools):
    exe, _ = tools["gradient-check"]
    result = subprocess.run([exe],capture_output=True,check=True)
    rows = list(csv.DictReader(result.stdout.decode("ascii").splitlines()))
    if len(rows)!=243 or any(x["passed"]!="1" for x in rows):
        raise ValueError("Numerical check failed")
    (root/"gradient_check.csv").write_bytes(result.stdout)
    (root/"gradient_check.txt").write_bytes(result.stderr)

def csv_rows(path):
    with path.open("r",encoding="utf-8",newline="") as file:
        return list(csv.DictReader(file))

def audit(root,old):
    """Compare the recorded control curves before attributing a speed change to the code."""
    columns=("online_train_loss","validation_loss","validation_accuracy_pct",
             "best_epoch_so_far","cumulative_updates")
    previous = {x["case"]:x for x in csv_rows(old/"summary.csv")}
    new = {x["case"]:x for x in csv_rows(root/"control"/"summary.csv")}
    if set(new)!=set(previous) or set(new)!=set(ex.CASES):
        raise ValueError("Expected seven matching control cases")
    rows=[]
    for name,now in new.items():
        before=previous[name]
        a,b=[d/name for d in (old,root/"control")]
        left,right=[load(d/"run.json")["settings"] for d in (a,b)]
        if any(left[k]!=right[k] for k in ("branch","hidden","learning_rate","batch_size",
                    "momentum","epochs","seed","patience","min_delta","dataset_sha256")):
            raise ValueError("Settings or input data changed")
        x,y=[csv_rows(d/"epochs.csv") for d in (a,b)]
        matches=sum(all(i[k]==j[k] for k in columns) for i,j in zip(x,y))
        rows.append(dict(case=name,old_commit=before["commit"],commit=now["commit"],
                         epochs_matched=matches,accuracy_pct=now["test_accuracy_pct"],
                         best_epoch=now["best_epoch"],previous_seconds=before["run_seconds"],
                         run_seconds=now["run_seconds"],
                         speedup=float(before["run_seconds"])/float(now["run_seconds"])))
        if len(x)!=20 or len(y)!=20 or matches!=20 or any(now[k]!=before[k] for k in
                ("best_epoch","test_accuracy_pct","test_loss","test_samples")):
            raise ValueError("Control changed: "+name)
    ex.write_csv(root/"replay.csv",rows)

def select(root,tools):
    # 编辑完配置后再生成选择清单。这里只用验证集，不能读取任何测试指标。
    configs=screen() | repeats() | refine()
    rows={}
    for name,conf in configs.items():
        if not (root/name/"run.json").exists():
            raise ValueError("Finish validation first: "+name)
        row=train(root,tools,(name,conf))
        rows[name]=row
    if len({row["split_id"] for row in rows.values()})!=1:
        raise ValueError("Membership differs across experiments")
    ex.write_csv(root/"validation.csv",list(rows.values()))
    choices=[]
    locked=[]
    for m in BRANCHES:
        candidates=[[m+"_wide",m+"_wide_73",m+"_wide_103"]]
        if m!="mom": candidates.append([f"{m}_alt_{s}" for s in SEEDS])
        groups=[]
        for names in candidates:
            group=[rows[n] for n in names]
            acc=[r["val_acc"] for r in group]
            groups.append(dict(branch=BRANCHES[m],case=names[0],mean_val=statistics.mean(acc),
                               sd_val=statistics.stdev(acc),mean_val_loss=statistics.mean(
                                   r["val_loss"] for r in group),cases=names))
        # 先比较验证准确率均值，再以较小的跨种子波动及验证损失打破平局。
        chosen=min(groups,key=lambda a:(-a["mean_val"],a["sd_val"],a["mean_val_loss"]))
        for entry in groups:
            choices.append({k:v for k,v in entry.items() if k!="cases"} |
                           {"selected":int(entry==chosen)})
        for n in chosen["cases"]:
            locked.append(dict(case=n,commit=rows[n]["commit"],seed=rows[n]["train_seed"],
                               model_sha256=digest(rows[n]["model_file"])))
    lockfile=root/"selected.json"
    if lockfile.exists() and load(lockfile)!=locked:
        raise ValueError("Selection changed: use a fresh output directory")
    save(lockfile,locked)
    ex.write_csv(root/"selection.csv",choices)

def evaluate(root,tools):
    lock=load(root/"selected.json")
    if len(lock)!=9 or len({item["case"] for item in lock})!=9:
        raise ValueError("Expected 3 methods x 3 seeds")
    final=[]
    test_hash=digest("dataset/test.csv")
    for item in lock:
        d=root/item["case"]
        record=load(d/"run.json")
        info=record["summary"]
        exe,revision=tools[info["branch"]]
        if digest(info["model_file"])!=item["model_sha256"] or item["commit"]!=revision or \
           info["train_seed"]!=item["seed"] or info["commit"]!=revision:
            raise ValueError("Wrong executable or checkpoint")
        path=d/"test.json"
        if path.exists():
            row=load(path)
            if row["test_sha256"]!=test_hash or row["model_sha256"]!=item["model_sha256"]:
                raise ValueError("Test inputs changed")
        else:
            start=perf_counter()
            result=subprocess.run([exe,"--evaluate",info["model_file"],
                                   "--test-dataset","dataset/test.csv"],capture_output=True,check=True)
            elapsed=perf_counter()-start
            (d/"test.txt").write_bytes(result.stdout)
            match=ex.TEST.fullmatch(result.stdout.decode("ascii").strip())
            if not match or int(match[1])!=2390:
                raise ValueError("Invalid test metrics")
            row=info|dict(test_samples=int(match[1]),test_loss=float(match[2]),
                          test_accuracy_pct=float(match[3]),test_seconds=round(elapsed,3),
                          test_sha256=test_hash,model_sha256=item["model_sha256"])
            save(path,row)
        final.append(row)
    ex.write_csv(root/"final.csv",final)
    summary=[]
    for method in BRANCHES.values():
        rows=[r for r in final if r["branch"]==method]
        a=[r["test_accuracy_pct"] for r in rows]
        if sorted(r["train_seed"] for r in rows)!=list(SEEDS): raise ValueError("Wrong seeds")
        summary.append(dict(branch=method,mean_pct=statistics.mean(a),sd_pct=statistics.stdev(a),
                            mean_test_loss=statistics.mean(r["test_loss"] for r in rows),
                            mean_train_seconds=statistics.mean(r["train_seconds"] for r in rows),
                            mean_total_seconds=statistics.mean(r["run_seconds"]+r["test_seconds"] for r in rows)))
    ex.write_csv(root/"summary.csv",summary)
    for s in summary: print(s)

def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase",choices=["screen","repeat","refine","select","test","check","audit"])
    cli.add_argument("--output",type=Path,default=Path("results/pixel-v2"))
    cli.add_argument("--workers",type=int,default=3)
    args=cli.parse_args()
    root=args.output
    if root.is_absolute() or ".." in root.parts or not root.parts or not 1<=args.workers<=12:
        cli.error("Choose a repository subdirectory and 1..12 workers")
    root.mkdir(parents=True,exist_ok=True)
    if args.phase=="audit":
        audit(root,Path("results"))
        return
    tools=binaries(root)
    if args.phase=="select": select(root,tools)
    elif args.phase=="test": evaluate(root,tools)
    elif args.phase=="check": check_gradients(root,tools)
    else:
        jobs={"screen":screen,"repeat":repeats,"refine":refine}[args.phase]()
        ex.write_csv(root/(args.phase+".csv"),run_jobs(root,tools,jobs,args.workers))

if __name__=="__main__":
    main()
