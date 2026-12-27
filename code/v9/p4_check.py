"""Read all non-bypassed pairs. Never update parameters during preflight."""

import json, sys
from pathlib import Path
from zipfile import ZipFile
from collections import Counter
import torch
from p4_data import ROUTES, batches, manifests, material_counts, WEIGHTS, SPLITS
from p4_model import evaluate, CONFIG, forward, model, objective, sample


@torch.no_grad()
def check(datafile):
    torch.set_num_threads(3)
    torch.manual_seed(CONFIG["seed"])
    data = manifests()
    report = {
        "weights": WEIGHTS,
        "splits": SPLITS,
        "torch": str(torch.__version__),
        "optimizer_steps": 0,
    }
    for k, v in data.items():
        report[k] = dict(
            counts=Counter(r["route"] for r in v), gt_forms_per_iconset=material_counts(v)
        )
    with ZipFile(datafile) as z:
        for route in ROUTES:
            tr, va = [batches(z, v, route) for v in data.values()]
            report[route] = {"tile_train": sum(r["tile"] for r in tr[0]), "smoke": {}}
            for key, var in CONFIG["experiments"].items():
                if var.get("only", route) != route:
                    continue
                net = model(route, var, "cpu").eval()
                rows, x, y = sample(tr, 1, var, "cpu")
                if var.get("wrap") or var.get("mirror"):
                    i = next(i for i, r in enumerate(tr[0]) if r["tile"])
                    rows[0] = tr[0][i]
                    x[0], y[0] = tr[1][i], tr[2][i]
                pred, _ = forward(net, x, rows, var)
                v = objective(pred, x, y, var, 0.0)
                report[route]["smoke"][key] = float(v)
                if key == "frozen":
                    metrics, _ = evaluate(net, va, route, var, "cpu")
                    report[route]["validation"] = metrics
                    print(route, metrics["mae"], metrics["family_mae"], flush=True)
    return report


if __name__ == "__main__":
    result = check(Path(sys.argv[1]))
    Path(sys.argv[2]).write_text(json.dumps(result, sort_keys=True, indent=2) + "\n")
