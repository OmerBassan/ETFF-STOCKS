"""
Test script to demonstrate that the current l_ortho loss does NOT prevent expert monopoly.
"""
import torch

def current_l_ortho(expert_weights):
    """
    Copy of the logic from MomentumMiningLoss
    expert_weights: (B, N, 2)
    """
    # Calculate variance of expert selection across batch
    # expert_weights is just (2,) - the "confidence" in top1 vs top2
    expert_usage = expert_weights.mean(dim=(0, 1))  # (2,)
    l_ortho = -expert_usage.var()  # Negative variance (we want to maximize)
    return l_ortho

def test_monopoly_vs_diversity():
    B, N = 10, 5
    
    print("--- Scenario 1: Expert Monopoly ---")
    print("Expert 0 is ALWAYS chosen as top-1 with 0.9 confidence")
    print("Expert 1 is ALWAYS chosen as top-2 with 0.1 confidence")
    # Weights are always [0.9, 0.1]
    weights_monopoly = torch.tensor([[0.9, 0.1]]).expand(B, N, 2)
    
    loss_monopoly = current_l_ortho(weights_monopoly)
    print(f"Loss (Monopoly): {loss_monopoly.item():.6f}")
    
    print("\n--- Scenario 2: Perfect Diversity ---")
    print("But the gate is still sharp [0.9, 0.1]")
    # The loss function DOES NOT SEE INDICES.
    # It only sees the WEIGHT VALUES [0.9, 0.1].
    # So if the model is sharp [0.9, 0.1] for EVERY example, 
    # the input to l_ortho is IDENTICAL to Scenario 1.
    
    weights_diversity = torch.tensor([[0.9, 0.1]]).expand(B, N, 2)
    loss_diversity = current_l_ortho(weights_diversity)
    
    print(f"Loss (Diversity): {loss_diversity.item():.6f}")
    
    # Confirm
    if loss_monopoly == loss_diversity:
        print("\n✅ CONFIRMED: The loss is UNCHANGED between Monopoly and Perfect Diversity.")
        print("It encourages 'confidence' (e.g. [0.9, 0.1]) vs 'uncertainty' ([0.5, 0.5])")
        print("Instead of proper load balancing, it acts as a entropy minimizer for the top-2 distribution.")
    else:
        print("\n❌ Failed to demonstrate the flaw.")

if __name__ == "__main__":
    test_monopoly_vs_diversity()
