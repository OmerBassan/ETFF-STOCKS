import torch
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from model import ETFForecaster
from phase4.loss import VectorTrendLoss

def test_integration():
    print("Starting HMM Integration Verification...")
    
    # 1. Initialize Model
    # Default n_experts should now be 4
    model = ETFForecaster(n_assets=97)
    print(f"Model initialized with {model.get_num_parameters():,} parameters.")
    print(f"Number of experts: {len(model.experts.experts)}")
    assert len(model.experts.experts) == 4, "Should have 4 experts"

    # 2. Mock Inputs
    B, T, N = 2, 180, 97
    features = torch.randn(B, T, N, 2)
    mask = torch.ones(B, T, N)
    sigma = torch.rand(B, N) + 0.5
    gamma = torch.softmax(torch.randn(B, N, 3), dim=-1)  # Mock HMM posteriors
    
    # 3. Forward Pass
    print("Running forward pass...")
    predictions, gate_probs, context, all_expert_preds = model(
        features, mask, sigma, gamma=gamma, training=True
    )
    
    print(f"Predictions shape: {predictions.shape}")  # (B, 2, N)
    print(f"Gate probs shape: {gate_probs.shape}")    # (B, N, 4)
    print(f"All expert predictions shape: {all_expert_preds.shape}") # (B, N, 4, 2)
    
    assert predictions.shape == (B, 2, N)
    assert gate_probs.shape == (B, N, 4)
    assert all_expert_preds.shape == (B, N, 4, 2)
    
    # 4. Loss Calculation
    print("Testing VectorTrendLoss with regime specialization...")
    criterion = VectorTrendLoss(lambda_regime=1.0) # High weight for testing
    target = torch.randn(B, N, 2)
    
    loss, loss_dict = criterion(
        pred=predictions.transpose(1, 2), # (B, N, 2)
        target=target,
        gate_probs=gate_probs,
        all_expert_preds=all_expert_preds,
        gamma=gamma
    )
    
    print(f"Total Loss: {loss.item():.4f}")
    print(f"Loss components: {loss_dict}")
    assert 'l_regime' in loss_dict, "Regime loss should be in loss_dict"
    assert loss_dict['l_regime'] > 0, "Regime loss should be non-zero"

    print("\nIntegration test PASSED successfully!")

if __name__ == "__main__":
    try:
        test_integration()
    except Exception as e:
        print(f"\nIntegration test FAILED: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
