"""
Causal-build guard (audit A1).

A non-causal (look-ahead-leaked) residual parquet must never be traded silently:
if the residual TARGET sees day-t factor loadings, the RankIC 0.33–0.49 could be the
leak rather than signal. This confirms the loaded sector parquet was built causally
BEFORE any inference/backtest, by:

  1. (future-proof) reading a `causal` flag from the parquet's pyarrow metadata; else
  2. scanning data/logs/phase2_*.log for the most recent build of that sector and
     requiring the `[CAUSAL]` marker that factor_model logs next to
     `Sector mode: grouping = <sector>`.

Raises CausalGuardError when causality cannot be CONFIRMED — fail loud, not silent.
TODO(phase2): stamp `causal=true` into parquet metadata at build time so step 1
becomes authoritative and the log scan is only a legacy fallback.
"""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent.parent
LOGS_DIR = PROJECT_ROOT / "data" / "logs"


class CausalGuardError(RuntimeError):
    """Raised when a parquet's residual target cannot be confirmed causal."""


def _sector_from_path(data_path) -> str | None:
    """Derive 'grid' from '.../Processed_Features_grid.parquet' (None if not a sector file)."""
    stem = Path(data_path).stem
    prefix = "Processed_Features_"
    return stem[len(prefix):] if stem.startswith(prefix) and len(stem) > len(prefix) else None


def _parquet_causal_flag(data_path: Path):
    """Return True/False if the parquet carries an explicit `causal` metadata flag, else None."""
    try:
        import pyarrow.parquet as pq
        md = pq.read_metadata(str(data_path)).metadata or {}
        for k, v in md.items():
            if k.decode(errors="ignore").lower() == "causal":
                return v.decode(errors="ignore").strip().lower() in ("1", "true", "yes")
    except Exception:
        pass
    return None


def _log_confirms_causal(sector: str):
    """(confirmed, evidence): scan the most-recent phase2 log that built this sector."""
    if not LOGS_DIR.exists():
        return None, "no data/logs directory"
    logs = sorted(LOGS_DIR.glob("phase2_*.log"),
                  key=lambda p: p.stat().st_mtime, reverse=True)
    needle = f"grouping = {sector}"
    for log in logs:
        try:
            text = log.read_text(errors="ignore")
        except Exception:
            continue
        if needle in text:
            if "[CAUSAL]" in text:
                return True, f"{log.name} (grouping={sector}, [CAUSAL])"
            return False, f"{log.name} built {sector} WITHOUT the [CAUSAL] marker"
    return None, f"no phase2 log mentions 'grouping = {sector}'"


def confirm_causal(data_path) -> tuple[bool, str]:
    """Best-effort causal confirmation. Returns (confirmed, evidence); True only when
    positively confirmed (metadata flag or a [CAUSAL] build log)."""
    data_path = Path(data_path)
    flag = _parquet_causal_flag(data_path)
    if flag is True:
        return True, "parquet metadata causal=true"
    if flag is False:
        return False, "parquet metadata causal=false"
    sector = _sector_from_path(data_path)
    if sector is None:
        return False, f"cannot derive sector from {data_path.name}"
    confirmed, ev = _log_confirms_causal(sector)
    return (confirmed is True), ev


def assert_causal(data_path, allow_unconfirmed: bool = False) -> None:
    """Raise CausalGuardError unless the parquet's residual target is confirmed causal.

    allow_unconfirmed=True downgrades the failure to a printed warning (diagnostic use).
    """
    ok, ev = confirm_causal(data_path)
    if ok:
        print(f"[CAUSAL-GUARD] OK — {ev}")
        return
    msg = (f"[CAUSAL-GUARD] Could NOT confirm the residual target in "
           f"'{Path(data_path).name}' is causal ({ev}). Trading a non-causal "
           f"(look-ahead) target would make RankIC a leak. Rebuild with:\n"
           f"    python -m src.phase2.main --sector <name> --causal")
    if allow_unconfirmed:
        print("WARNING: " + msg)
        return
    raise CausalGuardError(msg)
