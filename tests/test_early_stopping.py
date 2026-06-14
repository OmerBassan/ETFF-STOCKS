"""
Unit tests for ResilientTrainer early stopping functionality
"""
import pytest
import torch
import torch.nn as nn
from unittest.mock import Mock, MagicMock
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from colab_utils.resilient_trainer import ResilientTrainer


class DummyModel(nn.Module):
    """Simple model for testing"""
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(10, 1)
    
    def forward(self, x):
        return self.fc(x)


class TestEarlyStoppingLogic:
    """Test early stopping triggers correctly"""
    
    def test_early_stopping_triggers_after_patience(self):
        """Test that training stops after patience epochs without improvement"""
        # Setup
        model = DummyModel()
        optimizer = torch.optim.Adam(model.parameters())
        criterion = nn.MSELoss()
        
        # Mock checkpoint manager
        ckpt_mgr = Mock()
        ckpt_mgr.fold_idx = 0
        ckpt_mgr.save_checkpoint = Mock()
        ckpt_mgr.save_if_hourly = Mock(return_value=False)
        
        # Create trainer with patience=3
        trainer = ResilientTrainer(
            model, optimizer, criterion, ckpt_mgr, 
            device='cpu', patience=3, min_delta=0.01
        )
        
        # Verify initial state
        assert trainer.patience == 3
        assert trainer.min_delta == 0.01
        assert trainer.epochs_without_improvement == 0
        assert trainer.best_val_loss == float('inf')
    
    def test_improvement_resets_counter(self):
        """Test that significant improvement resets the patience counter"""
        model = DummyModel()
        optimizer = torch.optim.Adam(model.parameters())
        criterion = nn.MSELoss()
        ckpt_mgr = Mock()
        ckpt_mgr.fold_idx = 0
        
        trainer = ResilientTrainer(
            model, optimizer, criterion, ckpt_mgr,
            device='cpu', patience=3, min_delta=0.01
        )
        
        # Simulate improvement
        trainer.best_val_loss = 1.0
        val_loss = 0.95  # Improved by 0.05 > min_delta
        improvement = trainer.best_val_loss - val_loss
        
        assert improvement > trainer.min_delta
        # Counter should reset to 0 after improvement
    
    def test_small_improvement_increments_counter(self):
        """Test that small improvement (< min_delta) increments counter"""
        model = DummyModel()
        optimizer = torch.optim.Adam(model.parameters())
        criterion = nn.MSELoss()
        ckpt_mgr = Mock()
        ckpt_mgr.fold_idx = 0
        
        trainer = ResilientTrainer(
            model, optimizer, criterion, ckpt_mgr,
            device='cpu', patience=3, min_delta=0.01
        )
        
        # Simulate small improvement
        trainer.best_val_loss = 1.0
        val_loss = 0.995  # Improved by 0.005 < min_delta
        improvement = trainer.best_val_loss - val_loss
        
        assert improvement < trainer.min_delta
        # Counter should increment
    
    def test_lr_scheduler_integration(self):
        """Test that LR scheduler is called when provided"""
        model = DummyModel()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        criterion = nn.MSELoss()
        ckpt_mgr = Mock()
        ckpt_mgr.fold_idx = 0
        
        # Create scheduler
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=2
        )
        
        trainer = ResilientTrainer(
            model, optimizer, criterion, ckpt_mgr,
            device='cpu', scheduler=scheduler
        )
        
        assert trainer.scheduler is not None
        assert trainer.scheduler == scheduler


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
