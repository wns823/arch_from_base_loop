"""Before/after architecture figure for the plant enhancer case (mode improve, Borzoi trunk).
Same colours as arch_changes.png. usage: python docs/arch_changes_plant.py docs/arch_changes_plant.png  (needs matplotlib)"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

W, H = 13.33, 5.5
INK, GRAY, LINE, ORANGE = "#1F2933", "#7B8794", "#9AA5B1", "#C8691C"
OLD = dict(fill="#F3F5F7", line="#CBD2D9", text=INK)
NEW = dict(fill="#FBF0E6", line=ORANGE, text="#8A4510")
KEEP = dict(fill="#EAF1F7", line="#2F6690", text=INK)
GONE = dict(fill="#FFFFFF", line="#CBD2D9", text="#A0A9B4")

fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis("off")
plt.rcParams["font.family"] = "DejaVu Sans"


def box(x, y, w, h, t, st, fs=11):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.06", fc=st["fill"], ec=st["line"],
                                lw=2 if st is NEW else 1.25, ls="--" if st is GONE else "-"))
    if t:
        tx = ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=fs, color=st["text"],
                     fontweight="bold" if st is NEW else "normal", linespacing=1.15)
        if st is GONE:
            ax.plot([x + 0.12, x + w - 0.12], [y + h / 2, y + h / 2], color=st["text"], lw=1)
        return tx


def arr(x1, y1, x2, y2):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", color=LINE, lw=1.5, mutation_scale=12))


def label(x, y, t, **kw):
    ax.text(x, y, t, ha=kw.pop("ha", "left"), va="center", fontsize=kw.pop("fs", 11), color=kw.pop("color", GRAY), **kw)


def chain(x, y, items, h=0.6, gap=0.22):
    for i, (t, st, w, fs) in enumerate(items):
        box(x, y, w, h, t, st, fs)
        if i < len(items) - 1:
            arr(x + w, y + h / 2, x + w + gap, y + h / 2)
        x += w + gap


ax.text(0.2, 1.5, "Plant\nenhancers", fontsize=16, fontweight="bold", color=INK, va="center")
ax.text(0.2, 2.25, "Jores et al. 2026\n5 of its targets", fontsize=11, color=GRAY, va="center")

# legend
box(8.0, 5.16, 0.4, 0.26, "", NEW); label(8.48, 5.29, "new")
box(9.15, 5.16, 0.4, 0.26, "", KEEP); label(9.63, 5.29, "pretrained, fine-tuned")
box(11.45, 5.16, 0.4, 0.26, "", OLD); label(11.93, 5.29, "unchanged")

# ---- before
label(1.6, 0.27, "Before (base model: pretrained Borzoi + new linear head)", fs=14, fontweight="bold")
chain(1.6, 0.6, [
    ("170-bp DNA", OLD, 1.05, 11), ("zero-pad\nto 256 bp", OLD, 1.05, 10), ("conv tower\n(÷128)", KEEP, 1.25, 10),
    ("transformer ×8", KEEP, 1.45, 11), ("U-net upsampling ×2\n+ final convs (1920)", OLD, 2.05, 10),
    ("mean → Linear\n(1920 → 5)", OLD, 1.45, 10), ("5 activities", OLD, 1.1, 10)])
label(1.6, 1.48, "MSE loss · LR 1e-4 · batch 64 · weight decay 1e-4  ·  230M parameters      validation R² 0.514 (4 epochs)",
      style="italic")

ax.plot([1.6, 13.1], [1.85, 1.85], color="#E4E7EB", lw=1)

# ---- after
label(1.6, 2.15, "After (found by the search: run r4, candidate 027)", fs=14, fontweight="bold", color=ORANGE)
y = 2.5
box(1.6, y, 1.05, 0.6, "170-bp DNA", OLD, 11); arr(2.65, y + 0.3, 2.87, y + 0.3)
box(2.87, y, 1.25, 0.6, "random shift\n±24 bp (train)", NEW, 9); arr(4.12, y + 0.3, 4.34, y + 0.3)
box(4.34, y, 1.25, 0.6, "conv tower\n(÷128)", KEEP, 10); arr(5.59, y + 0.3, 5.81, y + 0.3)
box(5.81, y, 1.45, 0.6, "transformer ×8\ndropout 0.3", KEEP, 10); arr(7.26, y + 0.3, 7.48, y + 0.3)
box(7.48, y, 2.15, 0.6, "mean of transformer\ntokens (tap moved up)", NEW, 10); arr(9.63, y + 0.3, 9.85, y + 0.3)
box(9.85, y, 1.75, 0.6, "LayerNorm → Linear\n(1536 → 5)", NEW, 10); arr(11.6, y + 0.3, 11.82, y + 0.3)
box(11.82, y, 1.1, 0.6, "5 activities", OLD, 10)
box(7.48, y + 0.8, 2.15, 0.45, "U-net upsampling + final convs", GONE, 9)
label(9.85, y + 1.025, "removed: 230M → 171M parameters", style="italic", color="#8A4510")

t = 3.95
box(1.6, t, 2.6, 0.5, "Huber loss on per-target\nstandardized error", NEW, 10)
box(4.4, t, 1.85, 0.5, "weight EMA 0.999", NEW, 10)
label(6.45, t + 0.25, "LR 5e-4 · batch 32 · weight decay 0.05 · warm-up 10%", color=INK)
label(1.6, t + 0.85, "validation R² 0.634 (4 epochs) → 0.659 (10 epochs)      test R² 0.661 = 1.053 × plantGREP (paper, 0.6275)",
      style="italic", fontweight="bold", color="#8A4510")

fig.savefig(sys.argv[1], dpi=220, facecolor="white")
print("written", sys.argv[1])
