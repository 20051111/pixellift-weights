"""Local intake. Only reviewed A/B rows can be candidates. Never starts training."""

import argparse, csv, gzip, io, json, zipfile
from pathlib import Path
from collections import Counter, defaultdict
from PIL import Image
from p80_render import ROOT, sha, filehash, OLD, MAIN, EXTRA, load_inputs, source, eligible, route
from p80_pack import TAG, decode
import numpy as np

REPORT = ROOT / "reports/v9"


def read(p):
    with gzip.open(p, "rt") if p.suffix == ".gz" else p.open() as f:
        return list(csv.DictReader(f))


def write(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")


def require(x, label):
    if not x:
        raise ValueError(label)


def approved_inputs(rows):
    # Require an exact original P2 train path and original byte hash as well as the same P7.9 route.
    blocked = set()
    by = {r["path"]: r for r in rows}

    def fields(r):
        return {(k, r[k]) for k in ["path", "lr", "hr", "l3", "lock"] if r.get(k)}

    forbidden = set()
    for split in ["validation", "test"]:
        for p in [
            REPORT / "p2" / (split + ".csv.gz"),
            REPORT / "p79/split_v2" / (split + "_v2.csv.gz"),
        ]:
            for r in read(p):
                forbidden.update(fields(r))
                blocked.add(r["path"])
    for r in read(REPORT / "p2/decisions.csv.gz"):
        if r["p0_match"] == "1" or r["near_p0"] == "1":
            forbidden.update(fields(r))
            blocked.add(r["path"])
    blocked.update(r["path"] for r in read(REPORT / "p0/cases.csv"))
    signatures = {
        by[n][k] for n in blocked if n in by for k in ("family", "input_rgba") if by[n][k]
    }
    eligible_rows = {}
    for p in (REPORT / "p79").glob("oof_5fold_lock_*.csv"):
        rt = p.stem.split("lock_")[1]
        for x in read(p):
            n = x["path"]
            r = by.get(n)
            if not r or not eligible(r) or route(r) != rt or x["lr"] != r["input_sha256"]:
                continue
            if n in blocked or fields(x) & forbidden or {r["input_rgba"], r["family"]} & signatures:
                continue
            eligible_rows[n] = x
    return eligible_rows


def validate(rec, ref):
    for k in [
        "path",
        "route",
        "chosen",
        "method",
        "source",
        "result_sha",
        "input_sha256",
        "output_sha256",
    ]:
        require(rec.get(k) == ref[k], k)
    require(
        rec.get("preference") in ("", "beta", "legacy", "tie", "neither", "original"), "preference"
    )
    score = rec.get("score")
    require(score is None or type(score) is int and 1 <= score <= 5, "score")
    require(type(rec.get("consent")) is bool and type(rec.get("blind")) is bool, "consent/blind")
    require(rec.get("severity") in ["轻微", "明显", "影响识别", "崩溃"], "severity")
    tags = rec.get("issues")
    require(
        isinstance(tags, list)
        and len(tags) <= 32
        and all(type(s) is str and len(s) <= 40 for s in tags),
        "issues",
    )
    require(type(rec.get("note")) is str and len(rec["note"]) <= 1000, "note")
    require(score or rec["preference"] or tags or rec["note"], "empty")
    # Do not count a second import of the same evaluation.
    return sha(
        json.dumps(
            [
                rec[k]
                for k in [
                    "path",
                    "at",
                    "preference",
                    "score",
                    "issues",
                    "note",
                    "consent",
                    "severity",
                    "blind",
                ]
            ],
            ensure_ascii=False,
        ).encode()
    )


def intake(src, archive, routes, inbox):
    require(not inbox.resolve().is_relative_to(ROOT), "use an external inbox")
    for folder in (
        "raw",
        "reviewed",
        "accepted",
        "rejected",
        "regression",
        "preferences",
        "corrections",
    ):
        (inbox / folder).mkdir(exist_ok=True, parents=True)
    q = json.loads((REPORT / "p80/summary.json").read_text())
    require(
        filehash(routes) == q["routes_sha256"] and filehash(archive) == q["sha256"],
        "release mismatch",
    )
    rows = load_inputs(src)
    allowed = approved_inputs(rows)
    refs = {r["path"]: r for r in read(routes)}
    queue = []
    seen = set()
    rejected = []
    pending = []
    classes = Counter()
    counts = Counter()
    flags = defaultdict(set)
    with zipfile.ZipFile(src / OLD) as old, zipfile.ZipFile(archive) as beta:
        for p in sorted((inbox / "raw").glob("*.json")):
            try:
                obj = json.loads(p.read_text())
                require(
                    obj["version"] == TAG
                    and obj["pack_sha256"] == q["sha256"]
                    and isinstance(obj["reviews"], list),
                    "version",
                )
            except Exception as e:
                rejected.append([p.name, str(e)])
                continue
            for i, rec in enumerate(obj["reviews"]):
                try:
                    n = rec["path"]
                    r = refs[n]
                    key = validate(rec, r)
                    if key in seen:
                        continue
                    seen.add(key)
                    counts[n] += 1
                    proposal = inbox / "reviewed" / (key + ".json")
                    approval = json.loads(proposal.read_text()) if proposal.exists() else {}
                    base = dict(
                        id=key,
                        path=n,
                        route=r["route"],
                        issues=rec["issues"],
                        severity=rec["severity"],
                        score=rec["score"],
                        preference=rec["preference"],
                    )
                    ready = rec["consent"] and n in allowed and rec["severity"] != "崩溃"
                    kind = "D" if (rec["score"] or 0) >= 4 and not rec["issues"] else "C"
                    if (
                        ready
                        and rec["preference"] in ("legacy", "beta")
                        and not np.array_equal(decode(old.read(n)), decode(beta.read(n)))
                    ):
                        kind = "B"
                    corrected = inbox / "corrections" / (key + ".png")
                    if ready and corrected.exists():
                        with Image.open(corrected) as im:
                            require(
                                im.format == "PNG" and im.size == (32, 32) and im.n_frames == 1,
                                "correction format",
                            )
                            im.load()
                        arr = decode(corrected.read_bytes())
                        require(
                            arr[:, :, 3].any()
                            and all(
                                not np.array_equal(arr, decode(z.read(n))) for z in [old, beta]
                            ),
                            "invalid correction",
                        )
                        kind = "A"
                    approved = (
                        kind in ("A", "B")
                        and approval.get("approved") is True
                        and approval.get("id") == key
                        and approval.get("class") == kind
                        and approval.get("rights_verified") is True
                    )
                    if approved:
                        t = allowed[n]
                        row = dict(
                            id=key,
                            path=n,
                            route=r["route"],
                            lock=t["lock"],
                            l3=t["l3"],
                            family=r["family"],
                            fold=t["fold"],
                            input_sha256=r["input_sha256"],
                            source=r["source"],
                            kind=kind,
                            retention=False,
                            pseudo=False,
                        )
                        if kind == "A":
                            digest = filehash(corrected)
                            require(approval.get("target_sha256") == digest, "approval hash")
                            row.update(target_sha256=digest)
                        else:
                            win, lose = (
                                ("result_sha", "output_sha256")
                                if rec["preference"] == "beta"
                                else ("output_sha256", "result_sha")
                            )
                            row.update(
                                chosen_sha256=r[win],
                                rejected_sha256=r[lose],
                                winner=rec["preference"],
                                beta_method=r["method"],
                                beta_chosen=r["chosen"],
                            )
                        flags[(n, kind)].add(row.get("winner", row.get("target_sha256")))
                        pending.append(row)
                    classes[kind] += 1
                    queue.append(
                        dict(
                            base,
                            kind=kind,
                            consent=rec["consent"],
                            eligible=ready,
                            reviewed=approved,
                        )
                    )
                except Exception as e:
                    rejected.append([p.name, i, str(e)])
    accepted = [r for r in pending if len(flags[r["path"], r["kind"]]) == 1]
    for r in queue:
        r["reports"] = counts[r["path"]]
    queue.sort(
        key=lambda r: (
            r["severity"] == "崩溃",
            r["reports"],
            r["severity"] == "影响识别",
            -(r["score"] or 3),
        ),
        reverse=True,
    )
    write(inbox / "queue.json", queue)
    write(inbox / "rejected/invalid.json", rejected)
    write(inbox / "accepted/candidates.json", accepted)
    write(inbox / "regression/cases.json", [r for r in queue if r["kind"] in ("C", "D")])
    write(inbox / "preferences/pairs.json", [r for r in accepted if r["kind"] == "B"])
    print(
        dict(
            valid=len(queue),
            rejected=len(rejected),
            classes=dict(classes),
            approved_candidates=len(accepted),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for n in ["src", "archive", "routes", "inbox"]:
        p.add_argument(n, type=Path)
    intake(**vars(p.parse_args()))
