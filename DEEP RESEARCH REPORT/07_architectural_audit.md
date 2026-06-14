## **7\. Architectural Audit: Optimizing the Spatio-Temporal Backbone**

The Phase 3 Dual-Axis Transformer backbone utilizes Sparse ALiBi attention, applying a fixed geometric distance penalty to prioritize recent events.1 However, the input features are currently smoothed using 180-day rolling Z-scores, and the high-frequency 1-day wavelet band (cD1) was excluded.1  
By smoothing the inputs and dropping the high-frequency wavelet, the ALiBi transformer is mathematically blinded to the exact 1-to-2 day idiosyncratic price shocks it needs to exploit.1 To restore the model's reactivity, the cD1 wavelet band must be immediately reintroduced, and the rolling Z-score lookback windows should be drastically shortened to accurately capture immediate volatility regime shifts.1

## **Synthesis and Strategic Remediation Roadmap**

To systematically convert this framework into a highly profitable strategy capable of vastly exceeding the 1.5 Sharpe ratio target, the following structural modifications must be executed:

1. **Horizon Compression:** Shift the target and holding period to 3–10 days to align with the true half-life of idiosyncratic reversals, abandoning the 40-day overlapping tranches.  
2. **Dynamic Risk Neutrality:** Transition from lagging OLS betas to a Kalman filter to accurately estimate and hedge dynamic factor risks.  
3. **Causal Verification:** Strictly enforce causal=True in the RMT factor isolation phase to prevent look-ahead bias and ensure tradeable residuals.1  
4. **Data Sampling & Features:** Implement Sequential Bootstrapping to eliminate overlapping label bias, reintroduce the cD1 high-frequency wavelet, and compress Z-score windows to capture acute shocks.  
5. **Loss & Inference Alignment:** Resolve the gradient conflicts in the VectorTrendLoss by prioritizing ranking objectives, and correct the ![][image5] train/serve scaling mismatch to ensure proper sizing calibration.1

[image5]: <data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAACYAAAAZCAYAAABdEVzWAAABM0lEQVR4Xu2Ur0uDQRzGH3EL4tZkIAiCWIZxGKxTBIO2gc2wYjBabDb/gsFgQUyGxcUFBf8Fq0GDBnFNg4Lb8+Xu9Pju1u5eDfeBDy/3vO8LD/cLyGQy0dimbR1aanSLLtN59S4pl3RMr1Quhe7pgh1LqQv68PNFYl4RLnZCv1VWp290TuXRWaWnmC5WobcwJXxkOR/pksqjUqZduo/pYmv0BaaEjyvcUHk0VugN3UK42A7MMs4qJv9Ep0Q79NiOQ8VcVmixA9rH72kLFduzWaHFhjBL6AgVkz30joKLfdInzxFMMZcvYvbmr9I7uqnyJIRmTDinXypz95js0+TIIZBiA5jZcqzTZ5hrRZBL9QxmiZMjsySlfGUfOZr0mh7SHv2gLe/9n7JLj+zTn9FMJvPvmQCLqUn7c/nZewAAAABJRU5ErkJggg==>
