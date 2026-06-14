import torch
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from model import ETFForecaster

def test_dimensions():
    print("Testing Multivariate Dimensions...")
    
    n_assets = 97
    window_size = 180
    batch_size = 2
    
    # Initialize model
    model = ETFForecaster(n_assets=n_assets)
    print(f"Model initialized with {model.get_num_parameters():,} parameters")
    
    # Create dummy data
    # (B, T, N, 2) - Price + Volume
    features = torch.randn(batch_size, window_size, n_assets, 2)
    mask = torch.ones(batch_size, window_size, n_assets)
    sigma = torch.randn(batch_size, n_assets)
    
    print(f"Input shape: {features.shape}")
    
    # Forward pass
    try:
        predictions, gate_probs, context = model(features, mask, sigma)
        
        print(f"Context shape:     {context.shape} (Expected: [B, N, 160])")
        print(f"Gate probs shape:  {gate_probs.shape} (Expected: [B, N, 3])")
        print(f"Predictions shape: {predictions.shape} (Expected: [B, 2, N])")
        
        # Verify specific dimensions
        assert context.shape == (batch_size, n_assets, 160), "❌ WRONG CONTEXT SHAPE!"
        assert predictions.shape == (batch_size, 2, n_assets), "❌ WRONG PREDICTIONS SHAPE!"
        
        print("\nDIMENSION CHECK PASSED!")
        
    except Exception as e:
        print(f"\n❌ FORWARD PASS FAILED: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_dimensions()
