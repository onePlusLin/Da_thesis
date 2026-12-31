"""Paired calculations from measured cycles. No plotting packages required."""

import csv
import html
from pathlib import Path

p = Path(__file__).resolve().parents[1]


def read(name):
    with (p / name).open() as f:
        return list(csv.DictReader(f))


a = {(r["model"], r["variant"]): int(r["pmu"]) for r in read("checked.csv") if r["suite"] == "main"}
names = list(dict.fromkeys(n for n, t in a if "MobileNet" not in n))
short = [
    "MobileBERT · 128",
    "MobileBERT · 256",
    "MobileBERT · 512",
    "MiniViT · 196",
    "Llama 风格 · 256",
    "Conformer · 256",
    "MobileViT · 256",
]
hw = read("factorial_summary.csv")
parts = [
    '<svg xmlns="http://www.w3.org/2000/svg" width="1150" height="902" viewBox="0 0 1150 902" role="img"><title>Regor 单核编译优化的实际贡献与交叉实验</title><style>text{font-family:"Noto Sans CJK SC",sans-serif;font-variant-numeric:tabular-nums}</style>'
]
ink = "#122D41"
muted = "#455E70"
blue = "#2861A0"
teal = "#00796A"


def box(x, y, w, h, c):
    parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}"/>')


def label(x, y, t, size=16, c=ink, b=400, anchor="start"):
    parts.append(
        f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{b}" fill="{c}" text-anchor="{anchor}">{html.escape(t)}</text>'
    )


def right(x, y, t, c=ink, b=500):
    label(x, y, t, 17, c, b, "end")


box(0, 0, 1150, 902, "white")
label(35, 47, "7 个 Transformer 或混合结构子图，哪些优化缩短了 NPU 执行时间？", 25, ink, 700)
label(
    35,
    79,
    "Corstone-320 FVP   /   Ethos-U85-256   /   384 KiB   ·   每根条形以该子图的上游 NPU 周期为 100%",
    16,
    muted,
)
for x, c, t in [
    (36, blue, "先融合 Mul + Rescale 省下的周期"),
    (370, teal, "再做两级归约省下的周期"),
    (665, "#E0E9EE", "优化后仍需的周期"),
]:
    box(x, 103, 16, 16, c)
    label(x + 24, 118, t, 15)
box(35, 140, 1080, 1, ink)
label(35, 167, "工作负载", 16, muted, 600)
for val in (0, 25, 50, 75, 100):
    x = 246 + val * 5.6
    label(x, 167, str(val) + "%", 14, muted, 500, "middle")
    box(x, 180, 1, 280, "#E0E8EF")
right(965, 167, "周期降幅", muted)
right(1105, 167, "加速比", muted)
for i, n in enumerate(names):
    b, r, d, c = [a[n, t] for t in ("base", "R", "RD", "RDPC")]
    assert b >= r >= d == c
    y = 201 + 40 * i
    label(35, y + 5, short[i], 17)
    x = 246
    for u, color in [(b - r, blue), (r - d, teal), (d, "#E0E9EE")]:
        w = 560 * u / b
        box(x, y - 11, w, 22, color)
        x += w
    right(965, y + 6, f"{100 * (1 - c / b):.1f}%")
    right(1105, y + 6, f"{b / c:.2f}×", teal, 700)
box(35, 463, 1080, 1, ink)
label(
    35,
    495,
    "加速比取上游周期除以优化后周期。7 项几何平均由 1.32× 提高到 1.49×。追加 PACK 和 CASC 后周期不变。",
    16,
    muted,
)
label(35, 553, "把 MAC 数量与 SRAM 预算分开看", 24, ink, 700)
label(
    35,
    584,
    "独立交叉实验    /    5 份固定 INT8 子图    /    各格单独比较上游与四项全开，数值越高表示相对收益越大",
    16,
    muted,
)
xs = [340, 490, 620, 775, 915, 1105]
cols = names[1:2] + names[3:] + ["gm"]
box(35, 607, 1080, 1, ink)
label(35, 637, "MAC  /  SRAM", 16, muted, 600)
for x, t in zip(xs, ["BERT 256", "MiniViT", "Llama", "Conformer", "MobileViT", "几何平均"]):
    right(x, 637, t, muted, 600)
for i, row in enumerate(hw):
    y = 667 + 39 * i
    box(35, y - 18, 1080, 1, "#D3E1E8")
    box(964, y - 17, 151, 38, "#E6F2F0")
    label(35, y + 7, row["mac"] + "  /  " + row["kib"] + " KiB", 17)
    for x, n in zip(xs, cols):
        right(x, y + 7, f"{float(row[n]):.2f}×", teal if n == "gm" else ink, 700 if n == "gm" else 400)
box(35, 807, 1080, 1, ink)
label(
    35,
    841,
    "上图按原始消融日志复算。下表使用统一的 512 KiB 执行器，改变模拟 MAC 配置和编译器 SRAM 预算。",
    15,
    muted,
)
label(
    35,
    872,
    "均为 NPU 模拟 PMU 周期，未计入 CPU 量化、反量化或运行时开销。每个输入形状使用一份固定样本。",
    15,
    muted,
)
parts.append("</svg>")
(p / "review.svg").write_text("\n".join(parts) + "\n")
