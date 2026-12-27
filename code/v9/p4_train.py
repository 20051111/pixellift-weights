"""P5 pilot. One route at a time, on a Colab GPU only."""

import argparse, importlib.util, json, subprocess, time
from pathlib import Path
from zipfile import ZipFile
import torch
from p4_data import ROOT, ROUTES, WEIGHTS, SPLITS, batches, manifests, sha
from p4_model import CONFIG, model, forward, objective, sample, evaluate


def require_gpu():
    if not torch.cuda.is_available():
        raise RuntimeError("Colab GPU required. CPU training disabled.")
    if importlib.util.find_spec("google.colab") is None:
        raise RuntimeError("Select Google Colab")
    info = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.free,memory.total,driver_version", "--format=csv"],
        text=True,
    )
    free, total = torch.cuda.mem_get_info()
    print(info, flush=True)
    if free < 2 * 2**30:
        raise RuntimeError("Less than 2 GiB free. Stop and review.")
    return dict(
        name=torch.cuda.get_device_name(),
        free=free,
        total=total,
        smi=info,
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
    )


def save(dest, payload):
    tmp = dest.with_suffix(".tmp")
    if dest.suffix == ".pt":
        torch.save(payload, tmp)
    else:
        tmp.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n")
    tmp.replace(dest)


def signature(route, experiment):
    src = {
        p: sha((ROOT / "code/v9" / p).read_bytes())
        for p in ("p4_train.py", "p4_data.py", "p4_model.py")
    }
    return dict(
        route=route,
        experiment=experiment,
        weight=WEIGHTS[route],
        splits=SPLITS,
        config=CONFIG,
        code=src,
    )


def run(route, experiment, pairs, dest):
    gpu = require_gpu()
    var = CONFIG["experiments"][experiment]
    if var.get("only", route) != route:
        raise ValueError("inapplicable route")
    sign = signature(route, experiment)
    out = dest / route / experiment
    out.mkdir(parents=True, exist_ok=True)
    with ZipFile(pairs) as z:
        train, val = [batches(z, v, route) for v in manifests().values()]
    torch.manual_seed(CONFIG["seed"])
    device = torch.device("cuda:0")
    net = model(route, var, device)
    if not all(p.device == device for p in net.parameters()):
        raise RuntimeError("model device")
    base = model(route, CONFIG["experiments"]["frozen"], device)
    ref, errors = evaluate(base, val, route, {}, device)
    del base
    report = dict(
        signature=sign,
        gpu=gpu,
        train=len(train[0]),
        validation=len(val[0]),
        baseline=ref,
        history=[],
        best=None,
        steps=0,
        stale=0,
        done=False,
    )
    print(route, experiment, "frozen family MAE", ref["family_mae"], flush=True)
    if not var["train"]:
        report["done"] = True
        save(out / "metrics.json", report)
        return
    opt = torch.optim.AdamW(net.parameters(), lr=CONFIG["lr"], weight_decay=CONFIG["weight_decay"])
    last = out / "last.pt"
    if last.exists():
        ck = torch.load(last, weights_only=True, map_location="cpu")
        if ck["report"]["signature"] != sign:
            raise ValueError("checkpoint source/config mismatch")
        report = ck["report"]
        net.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        del ck
        if report["done"]:
            save(out / "metrics.json", report)
            print("already complete", flush=True)
            return
    report.setdefault("sessions", []).append(dict(step=report["steps"], gpu=gpu))
    start = time.monotonic()
    for step in range(report["steps"] + 1, CONFIG["steps"] + 1):
        net.train()
        rows, x, y = sample(train, step, var, device)
        if x.device != device or y.device != device:
            raise RuntimeError("batch device")
        opt.zero_grad(set_to_none=True)
        pred, _ = forward(net, x, rows, var)
        loss = objective(pred, x, y, var, step / CONFIG["steps"])
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(
            net.parameters(), CONFIG["clip"], error_if_nonfinite=True
        )
        opt.step()
        report["steps"] = step
        if step == 1 or step % 8 == 0:
            torch.cuda.synchronize()
            event = dict(
                step=step,
                loss=loss.item(),
                grad=grad.item(),
                elapsed=round(time.monotonic() - start, 2),
            )
            print(route, experiment, device, event, flush=True)
            report.setdefault("log", []).append(event)
        if step % CONFIG["interval"] and step != CONFIG["steps"]:
            continue
        score, each = evaluate(net, val, route, var, device)
        score.update(
            step=step,
            better=sum(a < b for a, b in zip(each, errors)),
            worse=sum(a > b for a, b in zip(each, errors)),
        )
        report["history"].append(score)
        best = report["best"]
        if best is None or score["family_mae"] < best["family_mae"]:
            report.update(best=score, stale=0)
            save(out / "best.pt", dict(signature=sign, score=score, net=net.record()))
        else:
            report["stale"] += 1
        report["done"] = report["stale"] >= CONFIG["patience"] or step == CONFIG["steps"]
        report["peak_bytes"] = torch.cuda.max_memory_allocated()
        save(last, dict(report=report, model=net.state_dict(), optimizer=opt.state_dict()))
        save(out / "metrics.json", report)
        print("checked", step, score["family_mae"], "vs frozen", ref["family_mae"], flush=True)
        if report["done"]:
            break


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pairs", type=Path, default=ROOT / "pairs.zip")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--route", choices=ROUTES, default="gt5-block")
    p.add_argument("--experiment", choices=CONFIG["experiments"], default="tune")
    a = p.parse_args()
    run(a.route, a.experiment, a.pairs, a.out)
