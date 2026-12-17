#!/usr/bin/env python3
"""Audit completed runs and produce per-round and aggregate CSV tables. Stdlib only."""
import argparse
import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

MIX = {512: 3, 1024: 7, 2048: 12, 4096: 12}
PURE = {512: 9, 1024: 8, 2048: 16, 4096: 17}


def require(condition, what):
    if not condition:
        raise ValueError(what)


def variants(n):
    widths = dict.fromkeys(["stream3", "tuned", "final32", "ref"], 20)
    if n in MIX:
        widths.update(tuned_auto=MIX[n], ref_auto=PURE[n])
    if n == 8192:
        widths.update(peak=20, dense=20)
    return widths


def stats(times):
    deciles = statistics.quantiles(times, n=10, method="inclusive")
    return dict(samples=len(times), p10_us=round(deciles[0], 6),
                p50_us=round(deciles[4], 6), p90_us=round(deciles[8], 6))


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def summarize(folder):
    runs = {}
    inputs = {}
    with (folder / "checks.jsonl").open() as f:
        for line in f:
            row = json.loads(line)
            n, v, r = row["n"], row["variant"], row["round"]
            key = (n, v, r)
            require(key not in runs and row["cores"] == variants(n)[v], key)
            require(row["passed"] and row["min_diag"] > 0 and 0 <= row["residual"] < 1e-4, key)
            for ref in ("generator", "fp64"):
                m = row[ref]
                require(m["wrong"] == 0 and 0 <= m["max_rel"] < 1e-3, key)
                for i, j in (m["abs_at"], m["rel_at"]):
                    require(0 <= j <= i < n, key)
            hashes = (row["a_sha256"], row["u_sha256"])
            require(row["seed"] == 149 and inputs.setdefault(n, hashes) == hashes, key)
            runs[key] = row

    samples = defaultdict(list)
    with (folder / "samples.csv").open() as f:
        for row in csv.DictReader(f):
            key = (int(row["n"]), row["variant"], int(row["round"]))
            require(key in runs, f"no accuracy check for {key}")
            require(int(row["sample"]) == len(samples[key]), key)
            for col in ("cores", "position"):
                require(int(row[col]) == runs[key][col], key)
            value = float(row["device_us"])
            require(math.isfinite(value) and value > 0, key)
            samples[key].append(value)

    rounds, summary = [], []
    for n in sorted(inputs):
        choices = variants(n)
        ranks = list(range(1, len(choices)+1))
        missing = [(n, v, r) for r in ranks for v in choices if (n, v, r) not in runs]
        require(not missing, f"incomplete benchmark, missing {missing}")
        for r in ranks:
            require(sorted(runs[n, v, r]["position"] for v in choices) == ranks, (n, r))
        for v, cores in choices.items():
            keys = [(n, v, r) for r in ranks]
            checks = [runs[k] for k in keys]
            require(sorted(c["position"] for c in checks) == ranks, (n, v))
            all_times = []
            for k in keys:
                require(len(samples[k]) == 41, k)
                all_times.extend(samples[k])
                rounds.append(dict(n=n, variant=v, cores=cores, round=k[2],
                                   position=runs[k]["position"], **stats(samples[k])))
            base = "final32" if v in ("ref", "ref_auto", "final32") else "stream3"
            base_times = [us for r in ranks for us in samples[n, base, r]]
            wins = sum(statistics.median(samples[k]) < statistics.median(samples[n, base, k[2]])
                       for k in keys)
            ratio = statistics.median(base_times) / statistics.median(all_times)
            worst = {}
            for ref in ("generator", "fp64"):
                for m in ("max_abs", "max_rel", "fro_rel"):
                    worst[ref+"_"+m] = max(c[ref][m] for c in checks)
            modes = sorted({c["mode"] for c in checks if c["mode"] is not None})
            summary.append(dict(n=n, variant=v, cores=cores, rounds=len(keys), **stats(all_times),
                                baseline=base, speedup=round(ratio, 7),
                                saved_pct=round(100*(1-1/ratio), 5), faster_rounds=wins,
                                modes="/".join(map(str, modes)),
                                distinct_factors=len({c["factor_sha256"] for c in checks}), **worst,
                                max_residual=max(c["residual"] for c in checks),
                                min_diag=min(c["min_diag"] for c in checks),
                                wrong=sum(c[t]["wrong"] for c in checks for t in ("generator", "fp64"))))
    require(len(runs) == len(rounds) and len(runs) > 0, "unexpected or missing runs")
    write_csv(folder / "rounds.csv", rounds)
    write_csv(folder / "summary.csv", summary)
    print(f"{len(rounds)} verified outputs, {sum(len(x) for x in samples.values())} events")
    for s in summary:
        if s["variant"] == "tuned":
            print(s["n"], s["p50_us"], s["speedup"], s["saved_pct"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    summarize(parser.parse_args().folder)
