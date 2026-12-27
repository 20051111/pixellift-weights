"""Build a private, single-route Colab bundle outside git, plus its public-safe notebook."""

import io, json, sys
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED
from p4_data import ROOT, ROUTES, manifests, sha, SPLITS, record


def add(z, n, b):
    z.writestr(ZipInfo(n), b, compress_type=ZIP_DEFLATED, compresslevel=6)


def build(route, pairs, dest, notebook):
    if dest.resolve().is_relative_to(ROOT) or route not in ROUTES:
        raise ValueError("private bundle location or route")
    record(route)
    keys = {
        r[k]
        for rows in manifests().values()
        for r in rows
        if r["route"] == route
        for k in ("lr", "hr")
    }
    data = io.BytesIO()
    with ZipFile(pairs) as src, ZipFile(data, "w") as z:
        for key in sorted(keys):
            raw = src.read(key)
            if sha(raw) != key:
                raise ValueError(key)
            add(z, key, raw)
    files = ["weights/SHA256SUMS.txt", "weights/v8.1/" + route + ".pt"]
    files += ["reports/v9/p2/" + s + ".csv.gz" for s in SPLITS]
    files += [
        "code/v8.1/" + n + ".py" for n in ["net8", "net7", "pixel_edges", "model_v4", "export8"]
    ]
    files += ["code/v9/" + n for n in ["p4.json", "p4_data.py", "p4_model.py", "p4_train.py"]]
    with ZipFile(dest, "w") as z:
        for n in files:
            add(z, n, (ROOT / n).read_bytes())
        add(z, "pairs.zip", data.getvalue())
    digest = sha(dest.read_bytes())
    code = """from google.colab import files
from pathlib import Path
from zipfile import ZipFile
import hashlib, io, subprocess, sys, torch, shutil
if not torch.cuda.is_available():
    raise RuntimeError("请先在更改运行时类型中选择 GPU，本脚本禁止在 CPU 训练")
print(torch.cuda.get_device_name(), torch.cuda.mem_get_info())
expected = 'DIGEST'
route = 'ROUTE'
root = Path('/content/pixellift-' + expected[:12])
out = root / 'results'
if not (root / 'ready').exists():
    print('请选择私有训练包 FILENAME')
    uploads = files.upload()
    if len(uploads) != 1:
        raise ValueError('仅选择一个 ZIP')
    raw = next(iter(uploads.values()))
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError('包版本不匹配，已停止')
    root.mkdir(exist_ok=True)
    with ZipFile(io.BytesIO(raw)) as z:
        z.extractall(root)
    (root / 'ready').touch()

def pilot(experiment):
    subprocess.run([sys.executable, '-u', str(root/'code/v9/p4_train.py'),
                    '--out', str(out), '--route', route, '--experiment', experiment], check=True)
pilot('tune')
""".replace("DIGEST", digest).replace("ROUTE", route).replace("FILENAME", dest.name)
    extra = {"gt5-block": "axis", "new-block": "wrap"}.get(route)
    more = (
        "pilot('scratch')\n"
        + ("pilot('" + extra + "')\n" if extra else "")
        + ("pilot('mirror')\n" if route == "new-block" else "")
    )
    download = """archive = shutil.make_archive('/content/PixelLift-P5-' + route + '-results', 'zip', out)
files.download(archive)
"""
    cells = []

    def cell(kind, text):
        c = dict(cell_type=kind, metadata={}, source=text.splitlines(keepends=True))
        if kind == "code":
            c.update(execution_count=None, outputs=[])
        cells.append(c)

    cell(
        "markdown",
        f"# PixelLift V9 · P5 · {route}\n连接 Colab GPU。运行第一格后选取 {dest.name}。中断后在同一运行时重跑，将从最近一次验证断点继续。",
    )
    cell("code", code)
    cell("markdown", "## 对照实验\n首组通过数值检查后运行。")
    cell("code", more)
    cell("markdown", "## 下载本次结果\n包含指标、最佳候选与断点。关闭运行时前保存。")
    cell("code", download)
    doc = dict(
        nbformat=4,
        nbformat_minor=4,
        metadata=dict(
            accelerator="GPU",
            kernelspec=dict(name="python3", display_name="Python 3"),
            colab=dict(name=notebook.name),
        ),
        cells=cells,
    )
    notebook.write_text(json.dumps(doc, ensure_ascii=False, indent=1) + "\n")
    print(route, len(keys), dest.stat().st_size, digest)


if __name__ == "__main__":
    build(sys.argv[1], *map(Path, sys.argv[2:]))
