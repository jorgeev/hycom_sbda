"""One table over video-evaluation arms, read from their ``summary.json``.

    python -m eval.sweep_summary_video <root> [<root> ...] [--size 256] [--out <dir>]

Every ``<root>/**/figs_video_<size>/summary.json`` written by
``eval.diagnostics_video`` is one row (an arm: a checkpoint pair, a switch
sigma, a sampler). Columns are the headline ratios; the first row is the
real-vs-real floor when an arm carries one. Writes ``sweep_<size>.md`` and
``sweep_<size>.csv`` into ``--out`` (default: the first root).

Only machine-readable scalars are read -- nothing is parsed out of report text.
"""
from __future__ import annotations

import argparse
import csv
import json
import os


def find(roots, size):
    hits = []
    for root in roots:
        for d, _, files in os.walk(root):
            if "summary.json" in files and os.path.basename(d) == f"figs_video_{size}":
                hits.append(os.path.join(d, "summary.json"))
    return sorted(hits)


def columns(variables):
    """(header, key, field) triples; ``field`` picks value / generated-side value."""
    ssh = next((v for v in ("ssh_nt", "ssh") if v in variables), variables[0])
    cols = []
    for v in variables:
        cols.append((f"std {v}", f"ratio std/{v}", "value"))
    for v in variables:
        cols.append((f"mean-sd {v}", f"ratio mean_sd/{v}", "value"))
    for band in ("10-40 km", "40-150 km", "150-300 km", "300-450 km", "450-900 km"):
        for v in (ssh, "sst", "uag"):
            if v in variables:
                cols.append((f"psd {band} {v}", f"ratio psd {band}/{v}", "value"))
    for v in variables:
        cols.append((f"incr {v}", f"ratio incr_std/{v}", "value"))
    for v in variables:
        cols.append((f"flicker {v}", f"ratio flicker 10-40 km/{v}", "a"))
    cols += [("EKE geo", "ratio eke_geostrophic", "value"),
             ("EKE ageo", "ratio eke_ageostrophic", "value"),
             ("corr Frob", "corr_frobenius", "value")]
    return cols


def row_of(block, cols):
    out = []
    for _, key, field in cols:
        d = block.get(key)
        out.append(None if d is None else d.get(field))
    return out


def arm_name(path, roots):
    d = os.path.dirname(os.path.dirname(path))
    for r in roots:
        if os.path.abspath(d).startswith(os.path.abspath(r)):
            rel = os.path.relpath(d, r)
            return rel if len(roots) == 1 else os.path.join(os.path.basename(r.rstrip("/")), rel)
    return d


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("roots", nargs="+")
    ap.add_argument("--size", default="256")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    hits = find(args.roots, args.size)
    if not hits:
        raise SystemExit(f"no figs_video_{args.size}/summary.json under {args.roots}")
    loaded = []
    for p in hits:
        with open(p) as f:
            loaded.append((arm_name(p, args.roots), json.load(f)))
    variables = loaded[0][1]["meta"]["vars"]
    cols = columns(variables)
    rows = []
    floor = next((r["floor"] for _, r in loaded if "floor" in r), None)
    if floor is not None:
        rows.append(("real other split / real (floor)", "", "", "", row_of(floor, cols)))
    for name, r in loaded:
        gm = r["meta"].get("gen_meta", {})
        p, s = gm.get("prior", {}), gm.get("sampler", {})
        rows.append((name, p.get("step_small"), p.get("step_large"),
                     f"{s.get('sampler', '')} d={p.get('sigma_divide', '')}",
                     row_of(r["gen"], cols)))
    keep = [i for i in range(len(cols)) if any(r[4][i] is not None for r in rows)]
    head = ["arm", "small", "large", "sampler"] + [cols[i][0] for i in keep]
    fmt = lambda v: "" if v is None else f"{v:.2f}"
    out = args.out or args.roots[0]
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, f"sweep_{args.size}.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(head)
        for r in rows:
            w.writerow(list(r[:4]) + [fmt(r[4][i]) for i in keep])
    # the markdown table is transposed: metrics down, arms across (arms are few)
    with open(os.path.join(out, f"sweep_{args.size}.md"), "w") as f:
        f.write(f"# Video prior sweep, size {args.size}\n\n"
                "Ratios generated / real (1 = right); `flicker` is the generated "
                "side's D(2 h)/D(1 h) (4 = smooth, 1 = frame noise); `corr Frob` is a "
                "distance (0 = right).\n\n")
        f.write("| metric | " + " | ".join(r[0] for r in rows) + " |\n")
        f.write("|---|" + "---|" * len(rows) + "\n")
        for lab, j in (("small step", 1), ("large step", 2), ("sampler", 3)):
            f.write(f"| {lab} | " + " | ".join(str(r[j] if r[j] is not None else "")
                                              for r in rows) + " |\n")
        for i in keep:
            f.write(f"| {cols[i][0]} | " + " | ".join(fmt(r[4][i]) for r in rows) + " |\n")
    print(f"[sweep] {len(loaded)} arms -> {out}/sweep_{args.size}.md, .csv")


if __name__ == "__main__":
    main()
