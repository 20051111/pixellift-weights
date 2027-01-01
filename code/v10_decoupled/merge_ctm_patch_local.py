r"""Merge `v112_ctm_patch.zip` into the local resource pack and verify zero NN2 CTM residue.

Usage:
    python code/v10_decoupled/merge_ctm_patch_local.py \
        --patch-zip v112_ctm_patch.zip \
        --pack-zip exports/Modernity-GTNH-PixelLift-V11.2-2x-PRFix.zip
"""

from __future__ import annotations

import argparse
import io
import re
import time
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

CTM_RE = re.compile(r"[_-]ctm\.png$", re.I)


def is_pure_nn2(png_bytes: bytes) -> bool:
    with Image.open(io.BytesIO(png_bytes)) as im:
        arr = np.array(im.convert("RGBA"), dtype=np.uint8)
    h, w = arr.shape[:2]
    if h < 2 or w < 2 or (h % 2 != 0) or (w % 2 != 0):
        return False
    a00 = arr[0::2, 0::2]
    return bool(
        np.array_equal(a00, arr[0::2, 1::2])
        and np.array_equal(a00, arr[1::2, 0::2])
        and np.array_equal(a00, arr[1::2, 1::2])
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--patch-zip", required=True, help="Path to v112_ctm_patch.zip from Colab GPU")
    ap.add_argument(
        "--pack-zip",
        default=str(Path(__file__).resolve().parents[2] / "exports" / "Modernity-GTNH-PixelLift-V11.2-2x-PRFix.zip"),
        help="Target resource pack zip to update in place (or pair with --out-zip)",
    )
    ap.add_argument("--out-zip", default="", help="Optional separate output zip path")
    ap.add_argument("--dry-run", action="store_true", help="Only report matches and NN2 stats without writing")
    args = ap.parse_args()

    patch_p = Path(args.patch_zip)
    pack_p = Path(args.pack_zip)
    out_p = Path(args.out_zip) if args.out_zip else pack_p

    t0 = time.monotonic()
    with zipfile.ZipFile(patch_p, "r") as zpatch:
        patch_names = {n for n in zpatch.namelist() if CTM_RE.search(n)}
        patch_data = {n: zpatch.read(n) for n in patch_names}

    print(f"[MergeCTM] Loaded {len(patch_data)} CTM PNGs from {patch_p.name}")

    replaced = 0
    kept_non_ctm = 0
    remaining_nn2 = 0
    total_ctm = 0

    if args.dry_run:
        with zipfile.ZipFile(pack_p, "r") as zsrc:
            for n in zsrc.namelist():
                if CTM_RE.search(n):
                    total_ctm += 1
                    if n in patch_data:
                        replaced += 1
                    elif is_pure_nn2(zsrc.read(n)):
                        remaining_nn2 += 1
        print(f"[MergeCTM] DRY-RUN | total_ctm={total_ctm}, would_replace={replaced}, unmatched_nn2={remaining_nn2}")
        return

    tmp_p = out_p.with_suffix(".ctm_tmp.zip")
    with zipfile.ZipFile(pack_p, "r") as zsrc, zipfile.ZipFile(
        tmp_p, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=4, allowZip64=True
    ) as zdst:
        for info in zsrc.infolist():
            n = info.filename
            if CTM_RE.search(n):
                total_ctm += 1
                if n in patch_data:
                    zdst.writestr(n, patch_data[n])
                    replaced += 1
                    if is_pure_nn2(patch_data[n]):
                        remaining_nn2 += 1
                else:
                    raw = zsrc.read(n)
                    zdst.writestr(info, raw)
                    if is_pure_nn2(raw):
                        remaining_nn2 += 1
            else:
                zdst.writestr(info, zsrc.read(n))
                kept_non_ctm += 1

    tmp_p.replace(out_p)
    sz_mb = out_p.stat().st_size / 1024.0 / 1024.0
    print(
        f"[MergeCTM] Done in {time.monotonic()-t0:.1f}s | out={out_p} ({sz_mb:.2f} MB) | "
        f"replaced={replaced}/{total_ctm} CTM PNGs | remaining_nn2={remaining_nn2} | kept={kept_non_ctm}"
    )


if __name__ == "__main__":
    main()
