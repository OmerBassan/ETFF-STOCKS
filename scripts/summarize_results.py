"""
Parse and summarize the multi-sector training log (results.md).

Handles the format:
  - Fold headers:  # MULTI-SECTOR FOLD N
  - In-Dist and OOD metric blocks per epoch
  - Train loss with component breakdown  [l_dist= l_trend= l_hard= l_rank_ic=]
  - Checkpoint / patience lines

Usage:
    python scripts/summarize_results.py [--input results.md] [--output RESULTS_SUMMARY.md]
    python scripts/summarize_results.py --print
    python scripts/summarize_results.py --plot [--plot-dir plots/]
    python scripts/summarize_results.py --print --plot

Programmatic:
    from scripts.summarize_results import parse_results, summarize_results
    folds = parse_results("results.md")
    report = summarize_results("results.md")
"""

from __future__ import annotations

import argparse
import re
import statistics
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).parent.parent

# ─── Regex patterns ──────────────────────────────────────────────────────────
_NUM    = r"(-?\d+\.?\d*(?:e[+-]?\d+)?)"
_SIGNED = r"([+-]?\d+\.?\d*(?:e[+-]?\d+)?)"

_FOLD_HDR_RE  = re.compile(r"#\s*MULTI-SECTOR FOLD\s+(\d+)")
_SECTORS_RE   = re.compile(r"Sectors:\s*\[([^\]]+)\]\s*\|\s*n_max:\s*(\d+)")
_WINDOWS_RE   = re.compile(
    r"Train windows:\s*(\d+)\s*\|\s*Val windows:\s*(\d+)"
    r"(?:\s*\|\s*OOD windows:\s*(\d+))?"
)
# "Fold 0 | Epoch 1/100"  (inside === block)
_EPOCH_HDR_RE = re.compile(r"Fold\s+(\d+)\s*\|\s*Epoch\s+(\d+)/(\d+)")
# Train loss=1.5975  [l_dist=0.440 l_trend=0.870 l_hard=0.823 l_var=0.497 l_ccc=0.746]
_TRAIN_LOSS_RE = re.compile(
    r"Train loss=" + _NUM
    + r"\s*\[l_dist=" + _NUM
    + r"\s+l_trend=" + _NUM
    + r"\s+l_hard=" + _NUM
    + r"\s+l_var=" + _NUM
    + r"\s+l_ccc=" + _NUM + r"\]"
)
_LR_RE        = re.compile(r"(?:^|\s)LR=" + _NUM)
_INDIST_RE    = re.compile(r"\[In-Dist")
_OOD_RE       = re.compile(r"\[OOD")
# Actual format: RankIC(H40)=+0.4498  (single 40d head; no d1 in current logs)
_RANK_IC_RE   = re.compile(r"RankIC\(H\d+\)=" + _SIGNED)
# top10-universe=+1.182%   top10-bot10=+3.970%
_TOP10_RE     = re.compile(
    r"top10-universe=" + _SIGNED + r"%\s+top10-bot10=" + _SIGNED + r"%"
)
# ~Sharpe(H40)=+2.88   hit=58.5%   loss=3.3331
_SHARPE_RE    = re.compile(
    r"~Sharpe\(H\d+\)=" + _SIGNED + r"\s+hit=" + _NUM + r"%\s+loss=" + _NUM
)
_BEST_RE      = re.compile(r"\[BEST\].*improved by\s+(\S+)")
_PATIENCE_RE  = re.compile(r"\[PATIENCE\]\s+(\d+)/(\d+)")
# [EARLY STOPPING] fold 0 at epoch 52 (best val 2.0416)
_EARLY_STOP_RE = re.compile(r"\[EARLY STOPPING\] fold \d+ at epoch (\d+)")
# "resume from epoch 6 (best val 1.9750)"
_RESUME_RE    = re.compile(r"resume from epoch\s+(\d+)")
# "warm-start from fold 0 best.pt (epoch 15)"
_WARMSTART_RE = re.compile(r"warm-start from fold\s+(\d+)")


# ─── Data model ──────────────────────────────────────────────────────────────
@dataclass
class SplitMetrics:
    rank_ic_d1:    Optional[float] = None
    rank_ic_d40:   Optional[float] = None
    top10_universe: Optional[float] = None
    top10_bot10:   Optional[float] = None
    sharpe:        Optional[float] = None
    hit_rate:      Optional[float] = None
    val_loss:      Optional[float] = None


@dataclass
class Epoch:
    number:    int
    total:     int = 0
    train_loss: Optional[float] = None
    l_dist:    Optional[float] = None
    l_trend:   Optional[float] = None
    l_hard:    Optional[float] = None
    l_var:     Optional[float] = None
    l_ccc:     Optional[float] = None
    lr:        Optional[float] = None
    in_dist:   SplitMetrics = field(default_factory=SplitMetrics)
    ood:       SplitMetrics = field(default_factory=SplitMetrics)
    is_best:   bool = False
    patience:  Optional[int] = None


@dataclass
class Fold:
    index:               int
    sectors:             list[str] = field(default_factory=list)
    n_max:               int = 0
    train_windows:       int = 0
    val_windows:         int = 0
    ood_windows:         int = 0
    epochs:              list[Epoch] = field(default_factory=list)
    early_stopping_epoch: Optional[int] = None
    resume_from_epoch:   Optional[int] = None   # epoch number resumed from checkpoint
    warm_start_fold:     Optional[int] = None   # source fold for warm-start

    @property
    def best_epoch(self) -> Optional[Epoch]:
        flagged = [e for e in self.epochs if e.is_best]
        if flagged:
            return flagged[-1]
        ranked = [e for e in self.epochs if e.in_dist.rank_ic_d40 is not None]
        if ranked:
            return max(ranked, key=lambda e: e.in_dist.rank_ic_d40)
        return self.epochs[-1] if self.epochs else None

    @property
    def missing_epochs(self) -> list[tuple[int, int]]:
        """Return list of (gap_start, gap_end) ranges for consecutive missing epoch numbers."""
        if len(self.epochs) < 2:
            return []
        gaps: list[tuple[int, int]] = []
        nums = [e.number for e in self.epochs]
        for i in range(len(nums) - 1):
            if nums[i + 1] != nums[i] + 1:
                gaps.append((nums[i] + 1, nums[i + 1] - 1))
        return gaps


# ─── Parser ───────────────────────────────────────────────────────────────────
_CACHE: dict = {}


def parse_results(path: str | Path = "results.md") -> list[Fold]:
    """Parse the training log; cached on (path, mtime, size)."""
    p = Path(path)
    if not p.is_absolute():
        p = (ROOT / p) if (ROOT / p).exists() else p
    stat = p.stat()
    key = (str(p.resolve()), stat.st_mtime, stat.st_size)
    if key in _CACHE:
        return _CACHE[key]

    folds: list[Fold] = []
    fold:  Optional[Fold]  = None
    epoch: Optional[Epoch] = None
    current_split: str = "none"  # "in_dist" | "ood" | "none"

    with p.open(encoding="utf-8", errors="replace") as fh:
        for raw in fh:
            stripped = raw.strip()

            # ── Fold header ──────────────────────────────────────────────────
            m = _FOLD_HDR_RE.search(stripped)
            if m:
                fold = Fold(index=int(m.group(1)))
                folds.append(fold)
                epoch = None
                current_split = "none"
                continue

            # ── Early stopping ───────────────────────────────────────────────
            m = _EARLY_STOP_RE.search(stripped)
            if m and fold is not None:
                fold.early_stopping_epoch = int(m.group(1))
                continue

            # ── Resume / warm-start ──────────────────────────────────────────
            m = _RESUME_RE.search(stripped)
            if m and fold is not None:
                fold.resume_from_epoch = int(m.group(1))
                continue

            m = _WARMSTART_RE.search(stripped)
            if m and fold is not None:
                fold.warm_start_fold = int(m.group(1))
                continue

            # ── Epoch header (checked before fold-None guard so orphan epochs
            #    at the top of a truncated file auto-create their fold) ────────
            m = _EPOCH_HDR_RE.search(stripped)
            if m:
                fold_idx = int(m.group(1))
                if fold is None:
                    # File starts mid-fold (e.g. truncated log); synthesise fold.
                    fold = Fold(index=fold_idx)
                    folds.append(fold)
                if fold_idx == fold.index:
                    epoch = Epoch(number=int(m.group(2)), total=int(m.group(3)))
                    fold.epochs.append(epoch)
                    current_split = "none"
                continue

            if fold is None:
                continue

            m = _SECTORS_RE.search(stripped)
            if m:
                fold.sectors = [s.strip().strip("'\"") for s in m.group(1).split(",")]
                fold.n_max = int(m.group(2))
                continue

            m = _WINDOWS_RE.search(stripped)
            if m:
                fold.train_windows = int(m.group(1))
                fold.val_windows   = int(m.group(2))
                fold.ood_windows   = int(m.group(3)) if m.group(3) else 0
                continue

            if epoch is None:
                continue

            # ── Train-level lines ────────────────────────────────────────────
            m = _TRAIN_LOSS_RE.search(stripped)
            if m:
                epoch.train_loss = float(m.group(1))
                epoch.l_dist     = float(m.group(2))
                epoch.l_trend    = float(m.group(3))
                epoch.l_hard     = float(m.group(4))
                epoch.l_var      = float(m.group(5))
                epoch.l_ccc      = float(m.group(6))
                continue

            m = _LR_RE.search(stripped)
            if m and "LR=" in stripped:
                epoch.lr = float(m.group(1))
                continue

            # ── Split section markers ────────────────────────────────────────
            if _INDIST_RE.search(stripped):
                current_split = "in_dist"
                continue
            if _OOD_RE.search(stripped):
                current_split = "ood"
                continue

            # ── Metric lines (routed to correct split) ───────────────────────
            target: Optional[SplitMetrics] = None
            if current_split == "in_dist":
                target = epoch.in_dist
            elif current_split == "ood":
                target = epoch.ood

            if target is not None:
                m = _RANK_IC_RE.search(stripped)
                if m:
                    # Single 40d head: log prints RankIC(H40)=VALUE only.
                    target.rank_ic_d40 = float(m.group(1))
                    continue

                m = _TOP10_RE.search(stripped)
                if m:
                    target.top10_universe = float(m.group(1))
                    target.top10_bot10    = float(m.group(2))
                    continue

                m = _SHARPE_RE.search(stripped)
                if m:
                    target.sharpe   = float(m.group(1))
                    target.hit_rate = float(m.group(2))
                    target.val_loss = float(m.group(3))
                    continue

            # ── Checkpoint / patience ────────────────────────────────────────
            if _BEST_RE.search(stripped):
                epoch.is_best = True
                current_split = "none"
                continue

            m = _PATIENCE_RE.search(stripped)
            if m:
                epoch.patience = int(m.group(1))
                continue

    _CACHE[key] = folds
    return folds


# ─── Text summary ─────────────────────────────────────────────────────────────
def _fmt(v: Optional[float], decimals: int = 4, signed: bool = False) -> str:
    if v is None:
        return "–"
    if signed:
        return f"{v:+.{decimals}f}"
    return f"{v:.{decimals}f}"


def _split_table(label: str, epochs: list[Epoch], attr: str) -> str:
    """Render a per-epoch table for either in_dist or ood split."""
    rows = [
        f"#### {label}",
        "| Ep | RankIC d1 | RankIC d40 | Top10-Univ | Top10-Bot10 | ~Sharpe | Hit% | Val Loss |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for e in epochs:
        m: SplitMetrics = getattr(e, attr)
        best_tag = " [B]" if e.is_best else (f" P{e.patience}" if e.patience else "")
        rows.append(
            f"| {e.number}{best_tag} "
            f"| {_fmt(m.rank_ic_d1, 4, True)} "
            f"| {_fmt(m.rank_ic_d40, 4, True)} "
            f"| {_fmt(m.top10_universe, 3, True)}% "
            f"| {_fmt(m.top10_bot10, 3, True)}% "
            f"| {_fmt(m.sharpe, 2, True)} "
            f"| {_fmt(m.hit_rate, 1)}% "
            f"| {_fmt(m.val_loss, 4)} |"
        )
    return "\n".join(rows)


def _train_table(epochs: list[Epoch]) -> str:
    rows = [
        "#### Train loss",
        "| Ep | Total | l_dist | l_trend | l_hard | l_var | l_ccc | LR |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for e in epochs:
        rows.append(
            f"| {e.number} "
            f"| {_fmt(e.train_loss, 4)} "
            f"| {_fmt(e.l_dist, 3)} "
            f"| {_fmt(e.l_trend, 3)} "
            f"| {_fmt(e.l_hard, 3)} "
            f"| {_fmt(e.l_var, 3)} "
            f"| {_fmt(e.l_ccc, 3)} "
            f"| {f'{e.lr:.2e}' if e.lr is not None else '-'} |"
        )
    return "\n".join(rows)


def _best_snapshot(fold: Fold) -> str:
    b = fold.best_epoch
    if b is None:
        return ""
    total = fold.early_stopping_epoch or (fold.epochs[-1].number if fold.epochs else "?")
    lines = [f"**Best epoch: {b.number}** of {total}  (train loss {_fmt(b.train_loss, 4)})"]

    if fold.resume_from_epoch is not None:
        lines.append(f"_Resumed from checkpoint at epoch {fold.resume_from_epoch} (epochs 1–{fold.resume_from_epoch} not in log)_")
    if fold.warm_start_fold is not None:
        lines.append(f"_Warm-started from fold {fold.warm_start_fold} best checkpoint_")

    gaps = fold.missing_epochs
    if gaps:
        gap_strs = ", ".join(
            f"{s}–{e}" if s != e else str(s) for s, e in gaps
        )
        lines.append(f"**Missing epochs in log: {gap_strs}**")

    if b.in_dist.rank_ic_d40 is not None:
        lines.append(
            f"In-Dist  — RankIC d40={_fmt(b.in_dist.rank_ic_d40, 4, True)}  "
            f"~Sharpe={_fmt(b.in_dist.sharpe, 2, True)}  "
            f"top10-bot10={_fmt(b.in_dist.top10_bot10, 3, True)}%"
        )
    if b.ood.rank_ic_d40 is not None:
        lines.append(
            f"OOD      — RankIC d40={_fmt(b.ood.rank_ic_d40, 4, True)}  "
            f"~Sharpe={_fmt(b.ood.sharpe, 2, True)}  "
            f"top10-bot10={_fmt(b.ood.top10_bot10, 3, True)}%"
        )
    return "\n".join(lines)


def _cross_fold_best_table(folds: list[Fold]) -> str:
    rows = [
        "| Fold | Best/Total Ep | In RankIC(H40) | In Sharpe | In Top10-Bot10 "
        "| OOD RankIC(H40) | OOD Sharpe | Train Loss |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for fld in folds:
        b = fld.best_epoch
        if b is None:
            continue
        total = fld.early_stopping_epoch or (fld.epochs[-1].number if fld.epochs else "?")
        rows.append(
            f"| {fld.index} "
            f"| {b.number}/{total} "
            f"| {_fmt(b.in_dist.rank_ic_d40, 4, True)} "
            f"| {_fmt(b.in_dist.sharpe, 2, True)} "
            f"| {_fmt(b.in_dist.top10_bot10, 3, True)}% "
            f"| {_fmt(b.ood.rank_ic_d40, 4, True)} "
            f"| {_fmt(b.ood.sharpe, 2, True)} "
            f"| {_fmt(b.train_loss, 4)} |"
        )
    return "\n".join(rows)


def _flags(folds: list[Fold]) -> str:
    notes: list[str] = []
    for fld in folds:
        if fld.resume_from_epoch is not None:
            notes.append(
                f"**Fold {fld.index}** — Resumed from epoch {fld.resume_from_epoch}; "
                f"epochs 1–{fld.resume_from_epoch} absent from log."
            )
        for gap_start, gap_end in fld.missing_epochs:
            count = gap_end - gap_start + 1
            notes.append(
                f"**Fold {fld.index}** — {count} epoch(s) missing from log "
                f"(ep {gap_start}–{gap_end}), likely notebook crash/restart."
            )
        b = fld.best_epoch
        if b is None:
            continue
        if b.in_dist.rank_ic_d40 is not None and b.in_dist.rank_ic_d40 < 0:
            notes.append(f"**Fold {fld.index}** — In-Dist RankIC d40 negative ({b.in_dist.rank_ic_d40:+.4f}).")
        if b.in_dist.rank_ic_d1 is not None and b.in_dist.rank_ic_d1 < 0:
            notes.append(f"**Fold {fld.index}** — In-Dist RankIC d1 negative ({b.in_dist.rank_ic_d1:+.4f}): short-horizon signal inversion.")
        if b.in_dist.top10_bot10 is not None and b.in_dist.top10_bot10 < 0:
            notes.append(f"**Fold {fld.index}** — In-Dist top10-bot10 negative ({b.in_dist.top10_bot10:+.3f}%): long book underperforming short.")
        if b.ood.rank_ic_d40 is not None and b.ood.rank_ic_d40 < 0:
            notes.append(f"**Fold {fld.index}** — OOD RankIC d40 negative — no generalization to defense sector.")
        if b.in_dist.sharpe is not None and b.in_dist.sharpe < 1.0:
            notes.append(f"**Fold {fld.index}** — In-Dist Sharpe < 1.0 ({b.in_dist.sharpe:+.2f}) at best epoch.")
    if not notes:
        return "_No flags raised._\n"
    return "\n".join(f"- {n}" for n in notes) + "\n"


def _aggregate_table(folds: list[Fold]) -> str:
    metrics = {
        "In RankIC(H40)":  lambda b: b.in_dist.rank_ic_d40,
        "In Sharpe":       lambda b: b.in_dist.sharpe,
        "In Top10-Bot10":  lambda b: b.in_dist.top10_bot10,
        "OOD RankIC(H40)": lambda b: b.ood.rank_ic_d40,
        "OOD Sharpe":      lambda b: b.ood.sharpe,
        "Train Loss":      lambda b: b.train_loss,
        "In Val Loss":     lambda b: b.in_dist.val_loss,
    }
    best_epochs = [fld.best_epoch for fld in folds if fld.best_epoch is not None]
    if len(best_epochs) < 2:
        return "_Need 2+ folds for aggregate stats._\n"

    rows = ["| Metric | Mean | Std | Min | Max |", "|---|---|---|---|---|"]
    for label, getter in metrics.items():
        vals = [getter(b) for b in best_epochs if getter(b) is not None]
        if len(vals) < 2:
            continue
        rows.append(
            f"| {label} | {statistics.mean(vals):+.4f} | {statistics.pstdev(vals):.4f} "
            f"| {min(vals):+.4f} | {max(vals):+.4f} |"
        )
    return "\n".join(rows) + "\n"


def summarize_results(path: str | Path = "results.md") -> str:
    folds = parse_results(path)
    out: list[str] = ["# Training Results Summary\n"]

    if not folds:
        out.append("_No folds found._\n")
        return "\n".join(out)

    total_epochs = sum(len(f.epochs) for f in folds)
    out.append(f"**{len(folds)} fold(s)** · **{total_epochs} epoch records** parsed from `{Path(path).name}`.\n")

    if folds[0].sectors:
        out.append(f"Sectors: {', '.join(folds[0].sectors)}  |  n_max={folds[0].n_max}\n")

    out.append("## Best-epoch comparison across folds\n")
    out.append(_cross_fold_best_table(folds))
    out.append("")

    out.append("## Aggregate stats (best epochs)\n")
    out.append(_aggregate_table(folds))

    out.append("## Flags\n")
    out.append(_flags(folds))

    out.append("## Per-fold detail\n")
    for fld in folds:
        out.append(f"### Fold {fld.index}  ({fld.train_windows} train / {fld.val_windows} val / {fld.ood_windows} OOD windows)\n")
        out.append(_best_snapshot(fld))
        out.append("\n")
        if fld.epochs:
            out.append(_train_table(fld.epochs))
            out.append("\n")
            out.append(_split_table("[In-Dist]", fld.epochs, "in_dist"))
            out.append("\n")
            out.append(_split_table("[OOD/Defense]", fld.epochs, "ood"))
            out.append("\n")

    out.append("---\n_[B] = best checkpoint  |  Pn = patience counter_\n")
    return "\n".join(out)


# ─── Plotting ─────────────────────────────────────────────────────────────────
def plot_results(folds: list[Fold], plot_dir: str | Path = "plots") -> list[Path]:
    """Generate per-fold metric plots. Returns list of written file paths."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.ticker as mticker
    except ImportError:
        raise SystemExit("matplotlib is required for --plot: pip install matplotlib")

    out_dir = Path(plot_dir)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    written: list[Path] = []

    for fld in folds:
        if not fld.epochs:
            continue
        eps = [e.number for e in fld.epochs]
        title_prefix = f"Fold {fld.index} — {', '.join(fld.sectors)}"

        # ── 1. Train loss + components ────────────────────────────────────────
        fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
        fig.suptitle(f"{title_prefix}\nTrain loss", fontsize=12)

        ax = axes[0]
        ax.plot(eps, [e.train_loss for e in fld.epochs], "k-o", ms=3, label="Total")
        best_ep = fld.best_epoch
        if best_ep:
            ax.axvline(best_ep.number, color="green", ls="--", lw=1, label=f"Best (ep {best_ep.number})")
        ax.set_ylabel("Loss")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

        ax2 = axes[1]
        for label, vals in [
            ("l_dist",  [e.l_dist  for e in fld.epochs]),
            ("l_trend", [e.l_trend for e in fld.epochs]),
            ("l_hard",  [e.l_hard  for e in fld.epochs]),
            ("l_var",   [e.l_var   for e in fld.epochs]),
            ("l_ccc",   [e.l_ccc   for e in fld.epochs]),
        ]:
            v = [x for x in vals if x is not None]
            e2 = [eps[i] for i, x in enumerate(vals) if x is not None]
            if v:
                ax2.plot(e2, v, "-o", ms=2, label=label)
        ax2.set_xlabel("Epoch")
        ax2.set_ylabel("Component loss")
        ax2.legend(fontsize=8)
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        p = out_dir / f"fold{fld.index}_train_loss.png"
        fig.savefig(p, dpi=120)
        plt.close(fig)
        written.append(p)

        # ── 2. RankIC d1 and d40 (In-Dist + OOD) ────────────────────────────
        fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
        fig.suptitle(f"{title_prefix}\nRank-IC trajectories", fontsize=12)

        for ax, horizon, key in [
            (axes[0], "d1",  "rank_ic_d1"),
            (axes[1], "d40", "rank_ic_d40"),
        ]:
            for split_label, attr, color in [("In-Dist", "in_dist", "steelblue"), ("OOD", "ood", "darkorange")]:
                vals = [getattr(getattr(e, attr), key) for e in fld.epochs]
                v = [x for x in vals if x is not None]
                e2 = [eps[i] for i, x in enumerate(vals) if x is not None]
                if v:
                    ax.plot(e2, v, "-o", ms=3, color=color, label=split_label)
            ax.axhline(0, color="grey", ls=":", lw=0.8)
            if best_ep:
                ax.axvline(best_ep.number, color="green", ls="--", lw=1)
            ax.set_ylabel(f"RankIC {horizon}")
            ax.legend(fontsize=8)
            ax.grid(True, alpha=0.3)
        axes[1].set_xlabel("Epoch")

        plt.tight_layout()
        p = out_dir / f"fold{fld.index}_rank_ic.png"
        fig.savefig(p, dpi=120)
        plt.close(fig)
        written.append(p)

        # ── 3. ~Sharpe(H40) and top10 spreads ────────────────────────────────
        fig, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True)
        fig.suptitle(f"{title_prefix}\nReturn quality", fontsize=12)

        for ax, metric, ylabel in [
            (axes[0], "sharpe",        "~Sharpe(H40)"),
            (axes[1], "top10_universe", "Top10 - Universe (%)"),
            (axes[2], "top10_bot10",   "Top10 - Bottom10 (%)"),
        ]:
            for split_label, attr, color in [("In-Dist", "in_dist", "steelblue"), ("OOD", "ood", "darkorange")]:
                vals = [getattr(getattr(e, attr), metric) for e in fld.epochs]
                v = [x for x in vals if x is not None]
                e2 = [eps[i] for i, x in enumerate(vals) if x is not None]
                if v:
                    ax.plot(e2, v, "-o", ms=3, color=color, label=split_label)
            ax.axhline(0, color="grey", ls=":", lw=0.8)
            if best_ep:
                ax.axvline(best_ep.number, color="green", ls="--", lw=1)
            ax.set_ylabel(ylabel)
            ax.legend(fontsize=8)
            ax.grid(True, alpha=0.3)
        axes[2].set_xlabel("Epoch")

        plt.tight_layout()
        p = out_dir / f"fold{fld.index}_returns.png"
        fig.savefig(p, dpi=120)
        plt.close(fig)
        written.append(p)

        # ── 4. Val loss (In-Dist + OOD) ──────────────────────────────────────
        fig, ax = plt.subplots(figsize=(10, 4))
        fig.suptitle(f"{title_prefix}\nValidation loss", fontsize=12)
        for split_label, attr, color in [("In-Dist", "in_dist", "steelblue"), ("OOD", "ood", "darkorange")]:
            vals = [getattr(getattr(e, attr), "val_loss") for e in fld.epochs]
            v = [x for x in vals if x is not None]
            e2 = [eps[i] for i, x in enumerate(vals) if x is not None]
            if v:
                ax.plot(e2, v, "-o", ms=3, color=color, label=split_label)
        if best_ep:
            ax.axvline(best_ep.number, color="green", ls="--", lw=1, label=f"Best (ep {best_ep.number})")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Val Loss")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        p = out_dir / f"fold{fld.index}_val_loss.png"
        fig.savefig(p, dpi=120)
        plt.close(fig)
        written.append(p)

        # ── 5. Hit rate ───────────────────────────────────────────────────────
        fig, ax = plt.subplots(figsize=(10, 4))
        fig.suptitle(f"{title_prefix}\nHit Rate", fontsize=12)
        for split_label, attr, color in [("In-Dist", "in_dist", "steelblue"), ("OOD", "ood", "darkorange")]:
            vals = [getattr(getattr(e, attr), "hit_rate") for e in fld.epochs]
            v = [x for x in vals if x is not None]
            e2 = [eps[i] for i, x in enumerate(vals) if x is not None]
            if v:
                ax.plot(e2, v, "-o", ms=3, color=color, label=split_label)
        ax.axhline(50, color="grey", ls=":", lw=0.8, label="Coin-flip 50%")
        if best_ep:
            ax.axvline(best_ep.number, color="green", ls="--", lw=1)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Hit Rate (%)")
        ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.1f%%"))
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        p = out_dir / f"fold{fld.index}_hit_rate.png"
        fig.savefig(p, dpi=120)
        plt.close(fig)
        written.append(p)

    # ── 6. Cross-fold summary bar chart (best epochs) ────────────────────────
    best_list = [(fld.index, fld.best_epoch) for fld in folds if fld.best_epoch]
    if len(best_list) >= 2:
        fold_ids = [str(fi) for fi, _ in best_list]
        metrics_bar = {
            "RankIC d40\n(In-Dist)":  [b.in_dist.rank_ic_d40  for _, b in best_list],
            "RankIC d40\n(OOD)":      [b.ood.rank_ic_d40       for _, b in best_list],
            "~Sharpe\n(In-Dist)":     [b.in_dist.sharpe        for _, b in best_list],
            "~Sharpe\n(OOD)":         [b.ood.sharpe             for _, b in best_list],
        }
        n_metrics = len(metrics_bar)
        fig, axes = plt.subplots(1, n_metrics, figsize=(4 * n_metrics, 5))
        fig.suptitle("Cross-fold best-epoch comparison", fontsize=13)
        if n_metrics == 1:
            axes = [axes]
        for ax, (mlabel, mvals) in zip(axes, metrics_bar.items()):
            colors = ["steelblue" if (v or 0) >= 0 else "tomato" for v in mvals]
            bars = ax.bar(fold_ids, [v or 0 for v in mvals], color=colors, edgecolor="white")
            ax.axhline(0, color="grey", lw=0.8)
            ax.set_title(mlabel, fontsize=10)
            ax.set_xlabel("Fold")
            for bar, val in zip(bars, mvals):
                if val is not None:
                    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                            f"{val:+.3f}", ha="center", va="bottom", fontsize=8)
            ax.grid(True, alpha=0.3, axis="y")
        plt.tight_layout()
        p = out_dir / "cross_fold_summary.png"
        fig.savefig(p, dpi=120)
        plt.close(fig)
        written.append(p)

    return written


# ─── CLI ──────────────────────────────────────────────────────────────────────
def main() -> None:
    ap = argparse.ArgumentParser(description="Summarize multi-sector training log.")
    ap.add_argument("--input",    "-i", default="results.md",        help="Path to results.md")
    ap.add_argument("--output",   "-o", default="RESULTS_SUMMARY.md", help="Output markdown path")
    ap.add_argument("--print",    dest="print_only", action="store_true", help="Print to stdout only")
    ap.add_argument("--plot",     action="store_true",                help="Generate matplotlib plots")
    ap.add_argument("--plot-dir", default="plots",                    help="Directory for plot images")
    args = ap.parse_args()

    folds = parse_results(args.input)
    report = summarize_results(args.input)

    if args.print_only:
        print(report)
    else:
        out_path = Path(args.output)
        if not out_path.is_absolute():
            out_path = ROOT / out_path
        out_path.write_text(report, encoding="utf-8")
        print(f"Wrote summary -> {out_path}  ({len(report):,} chars)")

    if args.plot:
        paths = plot_results(folds, args.plot_dir)
        print(f"Wrote {len(paths)} plot(s) -> {args.plot_dir}/")
        for p in paths:
            print(f"  {p.name}")


if __name__ == "__main__":
    main()
