"""
Parse RESULTS_SUMMARY.md and plot per-epoch training progress.

Focus: loss-component analysis — *which* components got better. The absolute
component scale (l_trend ~0.85 dwarfs l_var ~0.32) hides relative improvement, so
this module plots each component normalized to its starting value plus an explicit
%-reduction ranking. Metrics (RankIC, Sharpe, top10-bot10) are plotted on a true
per-epoch x-axis, continuous across the warm-started folds.

Source of truth is the markdown tables in RESULTS_SUMMARY.md (self-contained), parsed
back into the Fold/Epoch dataclasses defined in summarize_results.py.

Usage:
    python scripts/plot_progress.py [--input RESULTS_SUMMARY.md] [--out-dir plots/]

Programmatic:
    from scripts.plot_progress import parse_summary_md, plot_loss_components, plot_metric_progress
    folds = parse_summary_md("RESULTS_SUMMARY.md")
    plot_loss_components(folds, "plots")
    plot_metric_progress(folds, "plots")
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).parent.parent

# Reuse the dataclasses from the sibling summary module.
sys.path.insert(0, str(Path(__file__).parent))
from summarize_results import Fold, Epoch, SplitMetrics  # noqa: E402

# ─── Regex patterns ──────────────────────────────────────────────────────────
# "### Fold 0  (2862 train / 72 val / 24 OOD windows)"
_FOLD_HDR_RE = re.compile(
    r"###\s*Fold\s+(\d+)\s*\((\d+)\s*train\s*/\s*(\d+)\s*val\s*/\s*(\d+)\s*OOD"
)
_RESUME_RE    = re.compile(r"Resumed from checkpoint at epoch\s+(\d+)")
_WARMSTART_RE = re.compile(r"Warm-started from fold\s+(\d+)")
_TRAIN_HDR_RE = re.compile(r"####\s*Train loss")
_INDIST_HDR_RE = re.compile(r"####\s*\[In-Dist\]")
_OOD_HDR_RE    = re.compile(r"####\s*\[OOD")
_TABLE_ROW_RE  = re.compile(r"^\|(.+)\|\s*$")


# ─── Cell parsing helpers ────────────────────────────────────────────────────
def _split_row(line: str) -> list[str]:
    """Split a markdown table row into trimmed cells."""
    m = _TABLE_ROW_RE.match(line.strip())
    if not m:
        return []
    return [c.strip() for c in m.group(1).split("|")]


def _is_separator(cells: list[str]) -> bool:
    return bool(cells) and all(set(c) <= {"-", ":"} and c for c in cells)


def _parse_ep_cell(cell: str) -> tuple[Optional[int], bool, Optional[int]]:
    """'16 [B]' -> (16, True, None);  '8 P1' -> (8, False, 1);  '7' -> (7, False, None)."""
    parts = cell.split()
    if not parts:
        return None, False, None
    try:
        num = int(parts[0])
    except ValueError:
        return None, False, None
    is_best = "[B]" in cell
    patience: Optional[int] = None
    pm = re.search(r"P(\d+)", cell)
    if pm:
        patience = int(pm.group(1))
    return num, is_best, patience


def _num(cell: str) -> Optional[float]:
    """Parse a numeric cell; '–'/'-'/'' -> None. Strips '+' and '%'."""
    c = cell.strip().strip("%").strip()
    if c in ("", "–", "-", "—"):
        return None
    try:
        return float(c)
    except ValueError:
        return None


# ─── Parser ───────────────────────────────────────────────────────────────────
def parse_summary_md(path: str | Path = "RESULTS_SUMMARY.md") -> list[Fold]:
    """Parse the markdown summary back into Fold/Epoch objects."""
    p = Path(path)
    if not p.is_absolute():
        p = (ROOT / p) if (ROOT / p).exists() else p

    folds: list[Fold] = []
    fold: Optional[Fold] = None
    section: str = "none"  # "train" | "in_dist" | "ood" | "none"
    # Per-fold epoch registry so the three tables merge by epoch number.
    epoch_map: dict[int, Epoch] = {}

    def _get_epoch(num: int) -> Epoch:
        e = epoch_map.get(num)
        if e is None:
            e = Epoch(number=num)
            epoch_map[num] = e
            fold.epochs.append(e)  # type: ignore[union-attr]
        return e

    for raw in p.open(encoding="utf-8", errors="replace"):
        line = raw.rstrip("\n")
        stripped = line.strip()

        m = _FOLD_HDR_RE.search(stripped)
        if m:
            fold = Fold(
                index=int(m.group(1)),
                train_windows=int(m.group(2)),
                val_windows=int(m.group(3)),
                ood_windows=int(m.group(4)),
            )
            folds.append(fold)
            section = "none"
            epoch_map = {}
            continue

        if fold is None:
            continue

        m = _RESUME_RE.search(stripped)
        if m:
            fold.resume_from_epoch = int(m.group(1))
            continue
        m = _WARMSTART_RE.search(stripped)
        if m:
            fold.warm_start_fold = int(m.group(1))
            continue

        if _TRAIN_HDR_RE.search(stripped):
            section = "train"
            continue
        if _INDIST_HDR_RE.search(stripped):
            section = "in_dist"
            continue
        if _OOD_HDR_RE.search(stripped):
            section = "ood"
            continue

        cells = _split_row(stripped)
        if not cells or _is_separator(cells):
            continue
        ep_num, is_best, patience = _parse_ep_cell(cells[0])
        if ep_num is None:  # header row or non-data line
            continue

        e = _get_epoch(ep_num)
        if section == "train":
            # Ep | Total | l_dist | l_trend | l_hard | l_var | l_ccc | LR
            e.train_loss = _num(cells[1]) if len(cells) > 1 else None
            e.l_dist     = _num(cells[2]) if len(cells) > 2 else None
            e.l_trend    = _num(cells[3]) if len(cells) > 3 else None
            e.l_hard     = _num(cells[4]) if len(cells) > 4 else None
            e.l_var      = _num(cells[5]) if len(cells) > 5 else None
            e.l_ccc      = _num(cells[6]) if len(cells) > 6 else None
            e.lr         = _num(cells[7]) if len(cells) > 7 else None
            if is_best:
                e.is_best = True
            if patience is not None:
                e.patience = patience
        elif section in ("in_dist", "ood"):
            # Ep | RankIC d1 | RankIC d40 | Top10-Univ | Top10-Bot10 | ~Sharpe | Hit% | Val Loss
            target: SplitMetrics = e.in_dist if section == "in_dist" else e.ood
            target.rank_ic_d1     = _num(cells[1]) if len(cells) > 1 else None
            target.rank_ic_d40    = _num(cells[2]) if len(cells) > 2 else None
            target.top10_universe = _num(cells[3]) if len(cells) > 3 else None
            target.top10_bot10    = _num(cells[4]) if len(cells) > 4 else None
            target.sharpe         = _num(cells[5]) if len(cells) > 5 else None
            target.hit_rate       = _num(cells[6]) if len(cells) > 6 else None
            target.val_loss       = _num(cells[7]) if len(cells) > 7 else None
            if is_best:
                e.is_best = True
            if patience is not None and e.patience is None:
                e.patience = patience

    # Keep each fold's epochs in epoch order.
    for fld in folds:
        fld.epochs.sort(key=lambda e: e.number)
    return folds


# ─── Global per-epoch x-axis ─────────────────────────────────────────────────
_COMPONENTS = ["l_dist", "l_trend", "l_hard", "l_var", "l_ccc"]
_COMP_COLORS = {
    "l_dist":  "tab:blue",
    "l_trend": "tab:orange",
    "l_hard":  "tab:green",
    "l_var":   "tab:red",
    "l_ccc":   "tab:purple",
}


def _global_axis(folds: list[Fold]) -> tuple[dict[int, list[float]], list[tuple[float, int]]]:
    """Return per-fold global-x lists and a list of (boundary_x, fold_index) markers.

    Global x = (sum of prior folds' max epoch number) + epoch.number, so epoch numbers
    that reset each fold become a continuous monotonic axis and missing epochs (Fold 4
    ep 35–43) show as a real horizontal break.
    """
    offsets: dict[int, list[float]] = {}
    boundaries: list[tuple[float, int]] = []
    running = 0.0
    for fld in folds:
        if not fld.epochs:
            offsets[fld.index] = []
            continue
        xs = [running + e.number for e in fld.epochs]
        offsets[fld.index] = xs
        boundaries.append((running + fld.epochs[0].number - 0.5, fld.index))
        running += fld.epochs[-1].number
    return offsets, boundaries


def _draw_boundaries(ax, boundaries: list[tuple[float, int]], label: bool = False) -> None:
    for bx, fidx in boundaries:
        ax.axvline(bx, color="green", ls="--", lw=0.8, alpha=0.6)
        if label:
            ax.text(bx, ax.get_ylim()[1], f" F{fidx}", color="green",
                    fontsize=7, va="top", ha="left")


# ─── Plotting ─────────────────────────────────────────────────────────────────
def _import_mpl():
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        return plt
    except ImportError:
        raise SystemExit("matplotlib is required for plotting: pip install matplotlib")


def _all_epochs(folds: list[Fold]) -> list[Epoch]:
    return [e for fld in folds for e in fld.epochs]


def plot_loss_components(folds: list[Fold], out_dir: str | Path = "plots") -> list[Path]:
    """Normalized component trajectories + %-reduction ranking + per-fold small-multiples."""
    plt = _import_mpl()
    out = Path(out_dir)
    if not out.is_absolute():
        out = ROOT / out
    out.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    offsets, boundaries = _global_axis(folds)

    # ── 1. Global normalized trajectories (start = 100%) ─────────────────────
    fig, ax = plt.subplots(figsize=(12, 6))
    fig.suptitle("Loss components — normalized to first epoch (start = 100%)", fontsize=12)
    for comp in _COMPONENTS + ["train_loss"]:
        xs: list[float] = []
        ys: list[float] = []
        base: Optional[float] = None
        for fld in folds:
            for e, gx in zip(fld.epochs, offsets[fld.index]):
                v = getattr(e, comp)
                if v is None:
                    continue
                if base is None:
                    base = v
                if base:
                    xs.append(gx)
                    ys.append(100.0 * v / base)
        if xs:
            label = "Total" if comp == "train_loss" else comp
            color = "black" if comp == "train_loss" else _COMP_COLORS.get(comp)
            lw = 2.0 if comp == "train_loss" else 1.3
            ax.plot(xs, ys, "-o", ms=2.5, lw=lw, color=color, label=label)
    ax.axhline(100, color="grey", ls=":", lw=0.8)
    _draw_boundaries(ax, boundaries, label=True)
    ax.set_xlabel("Global epoch (folds joined; gaps = missing epochs)")
    ax.set_ylabel("% of starting value")
    ax.legend(fontsize=8, ncol=3)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    p = out / "progress_loss_components_normalized.png"
    fig.savefig(p, dpi=120)
    plt.close(fig)
    written.append(p)

    # ── 2. Total %-reduction ranking (first overall -> last overall) ─────────
    reductions: list[tuple[str, float]] = []
    eps = _all_epochs(folds)
    for comp in _COMPONENTS + ["train_loss"]:
        vals = [getattr(e, comp) for e in eps if getattr(e, comp) is not None]
        if len(vals) >= 2 and vals[0]:
            reductions.append((
                "Total" if comp == "train_loss" else comp,
                100.0 * (vals[0] - vals[-1]) / vals[0],
            ))
    reductions.sort(key=lambda kv: kv[1])  # ascending -> biggest reduction on top in barh
    fig, ax = plt.subplots(figsize=(9, 5))
    fig.suptitle("Which components improved most  (total % reduction, start → end)", fontsize=12)
    labels = [k for k, _ in reductions]
    vals = [v for _, v in reductions]
    colors = ["black" if lbl == "Total" else _COMP_COLORS.get(lbl, "grey") for lbl in labels]
    bars = ax.barh(labels, vals, color=colors, edgecolor="white")
    for bar, v in zip(bars, vals):
        ax.text(bar.get_width(), bar.get_y() + bar.get_height() / 2,
                f" {v:+.1f}%", va="center",
                ha="left" if v >= 0 else "right", fontsize=9)
    ax.axvline(0, color="grey", lw=0.8)
    ax.set_xlabel("% reduction  (positive = improved)")
    ax.grid(True, alpha=0.3, axis="x")
    plt.tight_layout()
    p = out / "progress_loss_components_improvement.png"
    fig.savefig(p, dpi=120)
    plt.close(fig)
    written.append(p)

    # ── 3. Per-fold normalized small-multiples ───────────────────────────────
    nf = len(folds)
    if nf:
        fig, axes = plt.subplots(1, nf, figsize=(3.4 * nf, 4.2), sharey=True)
        if nf == 1:
            axes = [axes]
        fig.suptitle("Loss components per fold — normalized to that fold's first epoch", fontsize=12)
        for ax, fld in zip(axes, folds):
            for comp in _COMPONENTS:
                base: Optional[float] = None
                xs2: list[int] = []
                ys2: list[float] = []
                for e in fld.epochs:
                    v = getattr(e, comp)
                    if v is None:
                        continue
                    if base is None:
                        base = v
                    if base:
                        xs2.append(e.number)
                        ys2.append(100.0 * v / base)
                if xs2:
                    ax.plot(xs2, ys2, "-o", ms=2, lw=1.1,
                            color=_COMP_COLORS.get(comp), label=comp)
            ax.axhline(100, color="grey", ls=":", lw=0.8)
            ax.set_title(f"Fold {fld.index}", fontsize=10)
            ax.set_xlabel("Epoch")
            ax.grid(True, alpha=0.3)
        axes[0].set_ylabel("% of fold-start value")
        axes[-1].legend(fontsize=7)
        plt.tight_layout()
        p = out / "progress_loss_components_by_fold.png"
        fig.savefig(p, dpi=120)
        plt.close(fig)
        written.append(p)

    return written


def plot_metric_progress(folds: list[Fold], out_dir: str | Path = "plots") -> list[Path]:
    """Per-epoch metric trajectories (In-Dist vs OOD) on the global epoch axis."""
    plt = _import_mpl()
    out = Path(out_dir)
    if not out.is_absolute():
        out = ROOT / out
    out.mkdir(parents=True, exist_ok=True)

    offsets, boundaries = _global_axis(folds)

    panels = [
        ("rank_ic_d40", "RankIC (H40)", 0.0),
        ("sharpe",      "~Sharpe (H40)", 0.0),
        ("top10_bot10", "Top10 − Bottom10 (%)", 0.0),
    ]
    fig, axes = plt.subplots(len(panels), 1, figsize=(12, 10), sharex=True)
    fig.suptitle("Per-epoch metric progress (global timeline)", fontsize=13)

    for ax, (attr, ylabel, ref) in zip(axes, panels):
        for split_label, split_attr, color in [
            ("In-Dist", "in_dist", "steelblue"),
            ("OOD", "ood", "darkorange"),
        ]:
            xs: list[float] = []
            ys: list[float] = []
            for fld in folds:
                for e, gx in zip(fld.epochs, offsets[fld.index]):
                    v = getattr(getattr(e, split_attr), attr)
                    if v is not None:
                        xs.append(gx)
                        ys.append(v)
            if xs:
                ax.plot(xs, ys, "-o", ms=2.5, color=color, label=split_label)
        ax.axhline(ref, color="grey", ls=":", lw=0.8)
        _draw_boundaries(ax, boundaries, label=(ax is axes[0]))
        ax.set_ylabel(ylabel)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
    axes[-1].set_xlabel("Global epoch (folds joined; gaps = missing epochs)")
    plt.tight_layout()
    p = out / "progress_metrics.png"
    fig.savefig(p, dpi=120)
    plt.close(fig)
    return [p]


# ─── CLI ──────────────────────────────────────────────────────────────────────
def main() -> None:
    ap = argparse.ArgumentParser(description="Plot per-epoch training progress from RESULTS_SUMMARY.md.")
    ap.add_argument("--input", "-i", default="RESULTS_SUMMARY.md", help="Path to RESULTS_SUMMARY.md")
    ap.add_argument("--out-dir", "-o", default="plots", help="Directory for plot images")
    args = ap.parse_args()

    folds = parse_summary_md(args.input)
    total_epochs = sum(len(f.epochs) for f in folds)
    print(f"Parsed {len(folds)} fold(s) · {total_epochs} epoch records from {args.input}")

    written = plot_loss_components(folds, args.out_dir) + plot_metric_progress(folds, args.out_dir)
    print(f"Wrote {len(written)} plot(s) -> {args.out_dir}/")
    for p in written:
        print(f"  {p.name}")


if __name__ == "__main__":
    main()
