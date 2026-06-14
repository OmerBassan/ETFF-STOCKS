#!/usr/bin/env bash
# Full backtest suite: fold 4 + fold 3, all 4 TRAINED sectors, full clean-OOS
# window (main_backtest default config: test_start=2025-01-01 .. test_end=2026-06-10,
# sizing=topk, neutralize=dual, confidence=0.25, pnl=return).
# Saves each sector's daily returns so the integrated (equal-weight combined)
# Sharpe can be computed across sectors afterwards.
set -e
cd "c:/Users/Omer Bassan/Desktop/Projects/Generative ETF Forecaster"

SECTORS="semiconductors grid regional_banks utilities"

run_fold () {
  local fold=$1 ckpt=$2
  echo "############################################################"
  echo "# FOLD ${fold}  (checkpoint: ${ckpt})"
  echo "############################################################"
  cp "${ckpt}" checkpoints/best_model.pt
  for s in ${SECTORS}; do
    echo "===================== FOLD${fold} SECTOR: ${s} ====================="
    PYTHONIOENCODING=utf-8 python -m src.phase6.main_backtest --infer \
      --data data/output/Processed_Features_${s}.parquet
    cp data/output/backtest/model_daily_returns.csv   logs/f${fold}_${s}_daily.csv
    cp data/output/backtest/baseline_daily_returns.csv logs/f${fold}_${s}_base.csv
  done
}

run_fold 4 checkpoints/fold4/best.pt
run_fold 3 checkpoints/best3.pt
echo "[[[ SUITE COMPLETE ]]]"
