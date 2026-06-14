"""
Resilient Trainer for Colab
Training loop with automatic checkpointing and recovery
"""

import time
from collections import defaultdict

import torch
from tqdm import tqdm

# Loss components emitted by VectorTrendLoss.forward()'s loss_dict (sans 'total').
_LOSS_COMPONENTS = [
    'l_dist', 'l_trend', 'l_hard', 'l_var', 'l_regime', 'l_diversity', 'l_ic', 'l_rank_ic',
    'l_ccc',
]


class ResilientTrainer:
    """Training loop with automatic checkpointing and recovery"""

    def __init__(self, model, optimizer, criterion, checkpoint_manager, device,
                 patience=15, min_delta=0.001, scheduler=None,
                 selection_metric="val_loss", metrics_csv=None, run_tag=None):
        self.model = model
        self.optimizer = optimizer
        self.criterion = criterion
        self.checkpoint_mgr = checkpoint_manager
        self.device = device
        self.scheduler = scheduler

        # Per-epoch metrics CSV (evolution log). None → disabled (legacy behaviour).
        self.run_tag = run_tag
        self.metrics_logger = None
        if metrics_csv is not None:
            from colab_utils.metrics_logger import MetricsCSVLogger
            self.metrics_logger = MetricsCSVLogger(metrics_csv)

        # Early stopping parameters
        self.patience = patience
        self.min_delta = min_delta
        self.epochs_without_improvement = 0

        # Model-selection metric (R2). "val_loss" reproduces the legacy behaviour.
        # Trading metrics like "rank_ic"/"top10_return"/"ic" are higher-better and read
        # from val_metrics; val_loss is lower-better. See TRAINING_PAINPOINTS.md R2.
        self.selection_metric = selection_metric
        self.higher_is_better = selection_metric != "val_loss"
        self.best_score = -float('inf') if self.higher_is_better else float('inf')

        self.start_time = time.time()
        self.best_val_loss = float('inf')
    
    def train_fold(self, train_loader, val_loader, num_epochs, start_epoch=0):
        """
        Train with automatic checkpointing
        
        Args:
            train_loader: Training DataLoader
            val_loader: Validation DataLoader
            num_epochs: Total epochs to train
            start_epoch: Resume from this epoch (0 for fresh start)
        """
        for epoch in range(start_epoch, num_epochs):
            epoch_start = time.time()
            
            # Training
            train_loss, train_components = self._train_epoch(train_loader, epoch)

            # Validation
            val_loss, val_metrics = self._validate(val_loader)
            
            # Print progress
            print(f"\n{'='*60}")
            print(f"Epoch {epoch+1}/{num_epochs}")
            print(f"{'='*60}")
            print(f"  Train Loss: {train_loss:.4f}")
            print(f"  Val Loss: {val_loss:.4f}")
            print(f"  Hit Rate: {val_metrics['hit_rate']:.2%}")
            print(f"  Top-10 Return: {val_metrics['top10_return']:.4f}")
            if 'top10_minus_universe' in val_metrics:
                sel_tag = lambda m: ("  ← selection" if self.selection_metric == m else "")
                print(f"  Universe Mean: {val_metrics['universe_mean_return']:.4f}  "
                      f"(baseline, residual space)")
                print(f"  Top10 - Universe: {val_metrics['top10_minus_universe']:+.4f}"
                      + sel_tag('top10_minus_universe'))
                print(f"  Top10 - Bottom10: {val_metrics['top10_minus_bottom10']:+.4f}  "
                      f"(long-short spread)" + sel_tag('top10_minus_bottom10'))
                print(f"  Top10 beat-universe rate: {val_metrics['top10_beat_universe_rate']:.2%}")
            if 'ic' in val_metrics:
                print(f"  IC(H40): {val_metrics['ic']:.4f}  Rank-IC(H40): {val_metrics.get('rank_ic', 0):.4f}"
                      + ("  ← selection" if self.selection_metric in ('ic', 'rank_ic', 'rank_ic_day5') else ""))
            print(f"  MSE: {val_metrics['mse']:.4f}")
            print(f"  MAE: {val_metrics['mae']:.4f}")
            # Per-component breakdown, TRAIN vs VAL, so it is visible which parts of
            # the loss are improving and which are left behind (train↓ but val flat =
            # that component is overfitting; both flat = that term isn't learning).
            vc = val_metrics.get('loss_components', {})
            tc = train_components or {}
            if vc or tc:
                short = {'l_dist': 'dist', 'l_trend': 'trend', 'l_var': 'var',
                         'l_hard': 'hard', 'l_regime': 'regime', 'l_diversity': 'div',
                         'l_ic': 'ic', 'l_rank_ic': 'rankic', 'l_ccc': 'ccc'}
                parts = [f"{lbl}={tc.get(key,0):.3f}/{vc.get(key,0):.3f}"
                         for key, lbl in short.items()
                         if (tc.get(key, 0) or vc.get(key, 0))]
                print(f"  Loss comps (train/val)  " + "  ".join(parts))
            
            # Print expert usage if available
            if 'expert_usage' in val_metrics:
                usage = val_metrics['expert_usage']
                # Format as [25%, 25%, 25%, 25%]
                usage_str = ", ".join([f"{u:.1%}" for u in usage])
                print(f"  Expert Usage: [{usage_str}]")
            
            # Show current learning rate
            current_lr = self.optimizer.param_groups[0]['lr']
            print(f"  Learning Rate: {current_lr:.2e}")
            
            # Create checkpoint state
            state = {
                'epoch': epoch,
                'fold': self.checkpoint_mgr.fold_idx,
                'model_state_dict': self.model.state_dict(),
                'optimizer_state_dict': self.optimizer.state_dict(),
                'train_loss': train_loss,
                'val_loss': val_loss,
                'best_val_loss': self.best_val_loss,
                'elapsed_time': time.time() - self.start_time,
                'timestamp': time.strftime("%Y-%m-%d %H:%M:%S"),
                'val_metrics': val_metrics
            }
            
            # Save latest checkpoint (every epoch)
            self.checkpoint_mgr.save_checkpoint(state, 'latest')
            
            # Save best checkpoint and check for improvement.
            # R2: selection can key off a trading metric (rank_ic/top10_return/ic)
            # instead of val_loss. The val_loss path below is byte-for-byte the legacy
            # behaviour so default runs are unchanged.
            if self.selection_metric == "val_loss":
                improvement = self.best_val_loss - val_loss
                improved = improvement > self.min_delta
                if improved:
                    self.best_val_loss = val_loss
            else:
                score = val_metrics.get(self.selection_metric)
                if score is None:        # metric missing → safe fallback to val_loss
                    score = -val_loss
                improvement = score - self.best_score
                improved = improvement > self.min_delta
                if improved:
                    self.best_score = score
                    self.best_val_loss = min(self.best_val_loss, val_loss)

            if improved:
                state['best_val_loss'] = self.best_val_loss
                state['best_score'] = (self.best_val_loss if self.selection_metric == "val_loss"
                                       else self.best_score)
                state['selection_metric'] = self.selection_metric
                self.checkpoint_mgr.save_checkpoint(state, 'best')
                self.epochs_without_improvement = 0
                print(f"  🏆 New best model! ({self.selection_metric} improved by {improvement:.6f})")
            else:
                self.epochs_without_improvement += 1
                remaining = self.patience - self.epochs_without_improvement
                print(f"  ⏳ No improvement for {self.epochs_without_improvement} epochs (patience: {remaining} remaining)")
            
            # Save hourly backup
            if self.checkpoint_mgr.save_if_hourly(state):
                print("  💾 Hourly backup saved")
            
            # Per-epoch metrics CSV (full evolution log). Captures train AND val
            # loss components plus every signal metric — nothing left print-only.
            if self.metrics_logger is not None:
                self._log_epoch_metrics(epoch, current_lr, train_loss, val_loss,
                                        train_components, val_metrics, improved)

            # Learning rate scheduler step
            if self.scheduler is not None:
                self.scheduler.step()  # CosineAnnealingWarmRestarts: no argument
            
            epoch_time = time.time() - epoch_start
            total_time = time.time() - self.start_time
            print(f"  Epoch time: {epoch_time/60:.1f} min")
            print(f"  Total time: {total_time/3600:.1f} hours")
            print(f"{'='*60}\n")
            
            # Early stopping check
            if self.epochs_without_improvement >= self.patience:
                print(f"\n{'='*60}")
                print(f"⛔ EARLY STOPPING TRIGGERED")
                print(f"{'='*60}")
                print(f"No improvement for {self.patience} consecutive epochs.")
                print(f"Best validation loss: {self.best_val_loss:.6f}")
                print(f"Stopping training at epoch {epoch+1}/{num_epochs}")
                print(f"{'='*60}\n")
                break
    
    def _log_epoch_metrics(self, epoch, lr, train_loss, val_loss,
                           train_components, val_metrics, improved):
        """Append one row to the per-epoch metrics CSV."""
        tc = train_components or {}
        vc = val_metrics.get('loss_components', {}) or {}

        row = {
            'run_tag': self.run_tag,
            'fold': self.checkpoint_mgr.fold_idx,
            'epoch': epoch + 1,
            'timestamp': time.strftime("%Y-%m-%d %H:%M:%S"),
            'lr': lr,
            'train_loss': train_loss,
            'val_loss': val_loss,
        }
        # Loss components, train AND val, side by side (the headline of this log).
        for key in _LOSS_COMPONENTS:
            row[f'train_{key}'] = tc.get(key, 0.0)
            row[f'val_{key}'] = vc.get(key, 0.0)
        # Signal / fit metrics (skip the nested loss_components dict & arrays handled below).
        for key in ('hit_rate', 'top10_return', 'mse', 'mae', 'ic', 'rank_ic',
                    'rank_ic_day5', 'universe_mean_return',
                    'top10_minus_universe', 'bottom10_return', 'top10_minus_bottom10',
                    'top10_beat_universe_rate'):
            if key in val_metrics:
                row[key] = val_metrics[key]
        # Routing + stopping state.
        if 'expert_usage' in val_metrics:
            row['expert_usage'] = list(val_metrics['expert_usage'])
        row['is_best'] = int(bool(improved))
        row['epochs_without_improvement'] = self.epochs_without_improvement
        row['selection_metric'] = self.selection_metric

        self.metrics_logger.log(row)

    @staticmethod
    def _compute_gamma_proxy(features, sigma):
        """
        Build a soft 3-class regime posterior from observable signals.
        This replaces the missing HMM gamma so l_regime_spec is non-zero.

        Bull   (Expert 0): assets with positive recent wavelet trend
        Bear   (Expert 1): assets with negative recent wavelet trend
        Crisis (Expert 2): assets with above-average cross-sectional volatility

        Args:
            features: (B, T, N, 4) — [Wavelet_Trend, Medium, Short, Volume]
            sigma:    (B, N)        — local volatility

        Returns:
            gamma: (B, N, 3) — soft regime posteriors summing to 1
        """
        # Average wavelet trend over last 5 timesteps for stability
        trend = features[:, -5:, :, 0].mean(dim=1)          # (B, N)

        p_bull = torch.sigmoid( trend * 2.0)                 # (B, N)
        p_bear = torch.sigmoid(-trend * 2.0)                 # (B, N)

        # Crisis: normalise sigma within each batch, flag high-vol assets
        sigma_mean = sigma.mean(dim=1, keepdim=True)
        sigma_std  = sigma.std(dim=1, keepdim=True).clamp(min=1e-8)
        p_crisis   = torch.sigmoid((sigma - sigma_mean) / sigma_std * 2.0)  # (B, N)

        gamma = torch.stack([p_bull, p_bear, p_crisis], dim=-1)  # (B, N, 3)
        return gamma / gamma.sum(dim=-1, keepdim=True)

    def _train_epoch(self, train_loader, epoch):
        """Single training epoch.

        Returns:
            (avg_loss, train_components) — train_components is the per-batch mean of
            each loss component, so the *training-side* breakdown is captured (it was
            previously discarded; only val's last-batch breakdown survived).
        """
        self.model.train()
        total_loss = 0
        comp_sums = defaultdict(float)
        running_dist = 0.0
        running_ccc  = 0.0

        pbar = tqdm(train_loader, desc=f"Training Epoch {epoch+1}")
        for batch_idx, (features, mask, sigma_gate, sigma_loss, hurst, targets) in enumerate(pbar):
            features   = features.to(self.device)
            mask       = mask.to(self.device)
            sigma_gate = sigma_gate.to(self.device)   # raw vol → gate / regime proxy
            sigma_loss = sigma_loss.to(self.device)   # residual vol → loss / rescale
            hurst      = hurst.to(self.device)
            targets    = targets.to(self.device)

            # Regime proxy — raw-vol signal gives l_regime_spec a non-zero signal from epoch 1
            gamma = self._compute_gamma_proxy(features, sigma_gate)

            self.optimizer.zero_grad()
            predictions, gate_probs, context, all_expert_preds = self.model(
                features, mask, sigma_loss, gamma=gamma, hurst=hurst, training=True,
                sigma_gate=sigma_gate
            )

            if torch.isnan(predictions).any() or torch.isnan(gate_probs).any():
                nan_pred = torch.isnan(predictions).sum().item()
                nan_gate = torch.isnan(gate_probs).sum().item()
                print(f"\n⚠️  WARNING: NaN detected in model output at batch {batch_idx}")
                print(f"   Predictions NaN: {nan_pred}/{predictions.numel()}")
                print(f"   Gate probs NaN:  {nan_gate}/{gate_probs.numel()}")
                print(f"   Skipping batch to prevent gradient corruption...")
                continue

            # pred: (B, 2, N) → (B, N, 2)
            pred_for_loss = predictions.transpose(1, 2)

            # Pass Z-score targets directly. The loss normalises pred to Z-score
            # internally using sigma, so all MSE components are O(1) — comparable
            # to l_trend which is scale-invariant and always O(1).
            target_for_loss = targets  # (B, N, 2) — Z-score

            loss, loss_dict = self.criterion(
                pred_for_loss, target_for_loss,
                gate_probs=gate_probs,
                all_expert_preds=all_expert_preds,
                gamma=gamma,
                sigma=sigma_loss,
            )

            if torch.isnan(loss) or torch.isinf(loss):
                print(f"\n⚠️  WARNING: Invalid loss at batch {batch_idx}: {loss.item()}")
                continue

            loss.backward()

            grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), 5.0)
            if torch.isnan(grad_norm) or torch.isinf(grad_norm):
                print(f"\n⚠️  WARNING: Invalid gradients at batch {batch_idx}")
                self.optimizer.zero_grad()
                continue

            self.optimizer.step()
            total_loss += loss.item()
            for key, val in loss_dict.items():
                comp_sums[key] += val
            running_dist += loss_dict.get('l_dist', 0.0)
            running_ccc  += loss_dict.get('l_ccc', 0.0)
            n = batch_idx + 1
            pbar.set_postfix(
                loss=f'{total_loss/n:.4f}',
                l_dist=f'{running_dist/n:.4f}',
                l_ccc=f'{running_ccc/n:.4f}',
            )

        n = len(train_loader)
        if n == 0:
            return float('nan'), {}
        train_components = {key: s / n for key, s in comp_sums.items()}
        return total_loss / n, train_components
    
    def _validate(self, val_loader):
        """Validation with metrics"""
        self.model.eval()
        total_loss = 0
        comp_sums = defaultdict(float)
        n_val_batches = 0
        all_preds = []
        all_targets = []
        n_experts_count = self.model.experts.n_experts if hasattr(self.model, 'experts') else 3
        expert_gate_sum = torch.zeros(n_experts_count, device=self.device)
        total_samples = 0

        with torch.no_grad():
            for features, mask, sigma_gate, sigma_loss, hurst, targets in tqdm(val_loader, desc="Validating"):
                features   = features.to(self.device)
                mask       = mask.to(self.device)
                sigma_gate = sigma_gate.to(self.device)
                sigma_loss = sigma_loss.to(self.device)
                hurst      = hurst.to(self.device)
                targets    = targets.to(self.device)

                gamma = self._compute_gamma_proxy(features, sigma_gate)

                predictions, gate_probs, context, all_expert_preds = self.model(
                    features, mask, sigma_loss, gamma=gamma, hurst=hurst, training=False,
                    sigma_gate=sigma_gate
                )

                expert_gate_sum += gate_probs.sum(dim=(0, 1))
                total_samples   += gate_probs.shape[0] * gate_probs.shape[1]

                pred_for_loss   = predictions.transpose(1, 2)  # (B, N, 2)
                target_for_loss = targets                      # (B, N, 2) — Z-score residuals

                loss, loss_dict = self.criterion(
                    pred_for_loss, target_for_loss,
                    gate_probs=gate_probs,
                    all_expert_preds=all_expert_preds,
                    gamma=gamma,
                    sigma=sigma_loss,
                )
                total_loss += loss.item()
                for key, val in loss_dict.items():
                    comp_sums[key] += val
                n_val_batches += 1

                all_preds.append(predictions.transpose(1, 2).cpu())
                all_targets.append((targets * sigma_loss.unsqueeze(-1)).cpu())
        
        # Calculate metrics
        from src.phase5.metrics import evaluate_predictions
        metrics = evaluate_predictions(
            torch.cat(all_preds),
            torch.cat(all_targets)
        )

        # Add expert usage to metrics
        if total_samples > 0:
            expert_usage = expert_gate_sum / total_samples
            metrics['expert_usage'] = expert_usage.cpu().numpy()

        # Val loss breakdown — MEAN across all val batches (was last-batch only,
        # which made the printed/logged breakdown noisy and unrepresentative).
        metrics['loss_components'] = {
            key: s / max(1, n_val_batches) for key, s in comp_sums.items()
        }

        return total_loss / len(val_loader), metrics
