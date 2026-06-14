"""
Checkpoint Manager for Colab Training
Handles three-tier checkpointing: epoch, hourly, best
"""

import torch
import time
from pathlib import Path
from datetime import datetime


class CheckpointManager:
    """Manages model checkpoints with hourly backups"""
    
    def __init__(self, drive_manager, fold_idx):
        self.drive = drive_manager
        self.fold_idx = fold_idx
        self.checkpoint_dir = self.drive.get_path(f"checkpoints/fold{fold_idx}")
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        self.last_hourly_save = time.time()
        self.hourly_interval = 3600  # 1 hour in seconds
        self.max_hourly_backups = 3
    
    def save_checkpoint(self, state, checkpoint_type='latest'):
        """
        Save checkpoint to Drive
        
        Args:
            state: dict with model/optimizer/metadata
            checkpoint_type: 'latest', 'best', or 'hourly'
        """
        if checkpoint_type == 'hourly':
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"hourly_{timestamp}.pt"
            self._cleanup_old_hourly()
        else:
            filename = f"{checkpoint_type}.pt"
        
        path = self.checkpoint_dir / filename
        torch.save(state, path)
        print(f"✓ Checkpoint saved: {filename}")
        
        # Update session state
        self._update_session_state(state, filename)
        
        return path
    
    def should_save_hourly(self):
        """Check if it's time for hourly backup"""
        return (time.time() - self.last_hourly_save) >= self.hourly_interval
    
    def save_if_hourly(self, state):
        """Save hourly backup if interval passed"""
        if self.should_save_hourly():
            self.save_checkpoint(state, 'hourly')
            self.last_hourly_save = time.time()
            return True
        return False
    
    def load_latest(self):
        """Load latest checkpoint"""
        latest_path = self.checkpoint_dir / "latest.pt"
        if latest_path.exists():
            print(f"Loading checkpoint from: {latest_path}")
            return torch.load(latest_path, weights_only=False)
        return None
    
    def load_best(self):
        """Load best checkpoint"""
        best_path = self.checkpoint_dir / "best.pt"
        if best_path.exists():
            return torch.load(best_path, weights_only=False)
        return None
    
    def _cleanup_old_hourly(self):
        """Keep only last N hourly backups"""
        hourly_files = sorted(
            self.checkpoint_dir.glob("hourly_*.pt"),
            key=lambda x: x.stat().st_mtime
        )
        # Remove oldest if exceeding limit
        while len(hourly_files) >= self.max_hourly_backups:
            print(f"Removing old hourly backup: {hourly_files[0].name}")
            hourly_files[0].unlink()
            hourly_files.pop(0)
    
    def _update_session_state(self, state, checkpoint_file):
        """Update global session state"""
        session_state = {
            "current_fold": self.fold_idx,
            "current_epoch": state['epoch'],
            "last_checkpoint": f"fold{self.fold_idx}/{checkpoint_file}",
            "last_save_time": datetime.now().isoformat(),
            "total_training_time": state.get('elapsed_time', 0),
            "status": "training"
        }
        self.drive.save_json(session_state, "checkpoints/session_state.json")
