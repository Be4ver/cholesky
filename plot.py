"""Create a static SVG for GitHub and a self-contained interactive comparison."""
import argparse
import csv
import json
from pathlib import Path
from string import Template


def speed_chart(rows):
    title = "混合精度 Cholesky · 固定 20 个 AIC"
    h = 155 + 52*len(rows)
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 940 {h}" '
             f'width="940" height="{h}" role="img" aria-label="{title}">',
             '<rect width="100%" height="100%" rx="12" fill="#f7fafb"/>',
             '<g font-family="Arial, Microsoft YaHei, sans-serif" fill="#193044">']

    def text(x, y, content, size=15, color="#193044", anchor="start", weight=400):
        parts.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" '
                     f'fill="{color}" text-anchor="{anchor}">{content}</text>')

    text(28, 38, title, 22, weight=700)
    text(910, 38, "设备耗时中位数  ·  μs", 15, "#506779", "end")
    for x, label in [(89, "阶数"), (205, "优化前"), (325, "优化后"), (911, "加速比")]:
        text(x, 81, label, 15, "#53677a", "end")
    x0 = 554
    for tick in [0.5, 1, 1.5, 2]:
        x = x0 + int((tick-1)*262)
        color = "#8596a5" if tick == 1 else "#deE5e9"
        parts.append(f'<path d="M{x} 93V{h-52}" stroke="{color}"/>')
        text(x, 81, f"{tick:.1f}×", 14, "#506779", "middle")
    for i, (a, b) in enumerate(rows):
        y = 119 + i*52
        ratio = a["p50_us"] / b["p50_us"]
        color = "#007969" if ratio > 1 else "#b94625"
        for x, label in [(89, a["n"]), (205, f'{a["p50_us"]:.2f}'), (325, f'{b["p50_us"]:.2f}')]:
            text(x, y+6, label, 18, anchor="end")
        x1 = round(x0 + (ratio-1)*262, 2)
        parts.append(f'<path d="M{x0} {y}H{x1}" stroke="{color}" stroke-width="7"/>')
        parts.append(f'<circle cx="{x1}" cy="{y}" r="6" fill="{color}"/>')
        text(911, y+6, f"{ratio:.3f}×", 17, color, "end", 700)
    text(28, h-20, "加速比 = 优化前耗时 / 优化后耗时。小于 1 表示变慢，大于 1 表示加快。", 14, "#53677a")
    return "\n".join(parts+["</g></svg>", ""])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    f = parser.parse_args().folder
    data = {}
    with (f / "summary.csv").open() as file:
        for row in csv.DictReader(file):
            d = {k: float(v) for k, v in row.items()
                 if k not in {"n", "baseline", "variant", "modes"}}
            d.update(n=int(row["n"]), rounds_us=[])
            data.setdefault(row["n"], {})[row["variant"]] = d
    with (f / "rounds.csv").open() as file:
        for row in csv.DictReader(file):
            data[row["n"]][row["variant"]]["rounds_us"].append(float(row["p50_us"]))
    chart = speed_chart([(d["stream3"], d["tuned"]) for d in data.values()])
    (f / "speedup.svg").write_text(chart, encoding="utf-8")
    template = Path(__file__).with_name("viewer.html.in").read_text(encoding="utf-8")
    (f / "report.html").write_text(Template(template).substitute(
        DATA=json.dumps(data, separators=(",", ":"))), encoding="utf-8")


if __name__ == "__main__":
    main()
