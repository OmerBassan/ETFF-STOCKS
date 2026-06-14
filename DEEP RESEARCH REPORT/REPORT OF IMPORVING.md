# **Enhancing Machine Learning-Driven Statistical Arbitrage: Remediation of Structural, Execution, and Algorithmic Weaknesses**

The pursuit of sustainable alpha in modern statistical arbitrage requires bridging the divide between high-capacity machine learning architectures and the unforgiving microstructural realities of financial markets. An analysis of the current proprietary statistical arbitrage pipeline—operating across the grid, semiconductors, regional banks, defense, and energy utility sectors—reveals a profound dissonance between its sophisticated predictive backbone and its ultimate economic translation. While the model features a state-of-the-art Spatio-Temporal Mixture-of-Experts (MoE) neural network utilizing ALiBi temporal attention, dual-channel spatial Graph Neural Networks (GNNs), and Marchenko-Pastur Random Matrix Theory (RMT) filters 1, its simulated out-of-sample execution fundamentally underperforms a naive mean-reversion baseline.1  
Out-of-sample backtesting within the defense sector yields an annualized return of 1.39% and a Sharpe ratio of 0.22, drastically underperforming the business target of a \>1.5 Sharpe ratio, while producing a highly marginal Deflated Sharpe Ratio (DSR) of 0.073 after adjusting for multiple testing.1 Furthermore, the naive baseline achieves a superior Sharpe ratio of 0.40.1 This indicates that the core issue is not an absence of statistical edge in the neural network's cross-sectional ranking capabilities, which achieve Rank-ICs of up to 0.49.1 Rather, the underperformance stems from structural decay resulting from severe misalignment in holding periods, unmitigated beta drift, label overlap, and competing loss function objectives.  
This comprehensive report provides an exhaustive diagnostic of the mathematical, architectural, and executional vulnerabilities inherent in the current pipeline. It prescribes rigorous, data-driven remediations designed to elevate the model into a robust, beta-neutral strategy capable of consistently surpassing the 1.5 Sharpe threshold.

## **1\. The Horizon Mismatch, Alpha Decay, and the Avellaneda-Lee Framework**

The fundamental thesis of the existing strategy is predicated on the mean reversion of firm-specific, idiosyncratic price dislocations, an approach deeply rooted in the Avellaneda-Lee framework.1 Within this theoretical paradigm, asset returns are orthogonalized to isolate the residual component, which is subsequently modeled as a stationary Ornstein-Uhlenbeck (O-U) process.1

### **The Mathematical Reality of Idiosyncratic Reversion Dynamics**

The pipeline currently trains the neural network to forecast the 40-day cumulative forward residual, utilizing a fixed 40-day holding period managed via daily overlapping tranches.1 This structural choice is highly destructive to risk-adjusted returns. In an O-U process, empirical probes of the current universe indicate that in fast-reverting assets, the theoretical half-life of a dislocation is roughly 18 days.1 However, modern empirical replications demonstrate that actionable mean-reverting alpha decays significantly faster—often within 3 to 10 days—due to aggressive harvesting by competing algorithms.3  
By forcing a 40-day prediction target, the pipeline exposes the portfolio to uncompensated random walk variance and systemic macroeconomic factor drift.1 Furthermore, overlapping tranches systematically dilute high-conviction signals, blending optimal current-day Kelly bets with stale, legacy signals that have already converged.5

### **Remediation Strategy: Horizon Compression**

To achieve the mandate of a greater than 1.5 Sharpe ratio, the rigid 40-day horizon and overlapping tranche architecture must be dismantled. The neural network's objective function must shift to forecasting highly actionable horizons ranging from 3 to 10 days.1 Correspondingly, portfolio weights must reflect the current day's optimal Kelly fraction based on instantaneous predictive edge.

## **2\. The Mechanics of Beta Drift and Dynamic Hedging**

A critical mandate of the statistical arbitrage strategy is maintaining strict beta neutrality.1 Currently, the system neutralizes market beta by regressing the target weight vector against trailing 60-day Ordinary Least Squares (OLS) betas.1

### **The Divergence of Dollar Neutrality and Beta Drift**

Over a multi-week holding period, dollar neutrality and beta neutrality diverge significantly due to the asymmetric compounding of asset returns. This phenomenon, known as beta drift, occurs because winning positions compound and grow in notional size relative to losing positions.7 Furthermore, OLS beta is a static, backward-looking point estimate that adapts too slowly during sudden regime shifts, leaving the portfolio exposed to severe, unhedged factor drift.8

### **Remediation Strategy: State-Space Modeling**

The rolling 60-day OLS must be replaced with a Kalman filter for dynamic hedge ratio estimation.11 The Kalman filter treats the beta coefficient as a hidden state variable that evolves over time, updating continuously with each new price observation. This allows the estimate to adapt instantly to structural breaks in correlation, ensuring the portfolio neutralizes the true, instantaneous factor risk.

## **3\. RMT Factor Isolation and Causal Integrity**

The efficacy of the Avellaneda-Lee framework relies entirely on the precise isolation of the idiosyncratic residual.1 Phase 2 of the pipeline extracts these residuals using Principal Component Analysis (PCA) on a cross-section of returns.

### **The Efficacy of Marchenko-Pastur Filtering**

Unlike naive PCA, which is highly susceptible to small sample size pathologies, the pipeline intelligently applies a Marchenko-Pastur Random Matrix Theory (RMT) filter. By mathematically zeroing out eigenvalues below the analytical noise bound ![][image1], the system successfully filters local noise and extracts clean idiosyncratic residuals without requiring a massive global universe of 500 stocks.1 Because the strategy targets highly co-integrated sectors of 20 to 60 stocks, this RMT filtration is structurally robust and mathematically sound.1

### **The Threat of Contemporaneous Look-Ahead Bias**

However, a critical vulnerability exists in how these residuals are temporally constructed. The pipeline must strictly enforce causal execution during the OLS residual extraction.1 If the system defaults to a non-causal mode where factor loadings are fitted including the contemporaneous day ![][image2], it introduces a severe look-ahead leak.1 This allows the model to strip day ![][image2] factor noise using day ![][image2] data, artificially inflating the Rank-IC and rendering the target untradeable in live markets.1 The pipeline must guarantee that betas are estimated on a strictly causal, rolling window ending at ![][image3].1

## **4\. Execution Friction and the Confidence Gate**

High-frequency mean-reversion strategies frequently fall victim to microstructural noise and continuous transaction cost erosion.

### **Bypassing Bid-Ask Bounce**

Because the strategy systematically executes on Daily Close prices (Adj\_Close), it is structurally insulated from the intraday bid-ask bounce that commonly plagues continuous mean-reversion algorithms.1

### **The Deterministic Confidence Gate**

Rather than relying on overly complex and potentially unstable Deep Reinforcement Learning agents for execution, the system already possesses an elegant and highly effective solution: the Confidence Gate.1 By measuring the cross-sectional standard deviation of active predicted residuals (pred\_spread), the gate functions as a deterministic deadband.1 During low-volatility drift markets where prediction spreads cluster tightly around zero, the gate rightfully prevents trading, thereby avoiding unnecessary 5 basis point transaction costs on marginal predictions.1 Historical tests demonstrate that restricting execution to the top 75% of high-dispersion days increases the strategy's Sharpe ratio substantially.1 This filter provides the exact cost-aware execution gating required to preserve net profitability.1

## **5\. Information Leakage and Overlapping Labels**

The neural network training pipeline correctly implements Purged Walk-Forward Cross-Validation to prevent inter-fold temporal leakage.1 However, Label Concurrency remains a destructive force within the training set.

### **The Mathematics of Overlapping Labels**

Because the target variable represents cumulative forward days, the observation at day ![][image2] shares extensive identical future return data with the observation at day ![][image4].1 When the algorithm batches these highly correlated samples using standard random selection, the network encounters the exact same macroeconomic movement multiple times, interpreting it as independent verifications of a pattern.16 This forces the optimizer into a state of severe overconfidence.

### **Remediation Strategy: Sequential Bootstrapping**

Standard random sampling must be replaced by Sequential Bootstrapping. This algorithm dynamically updates the probability of drawing a specific observation based on how much of its temporal span overlaps with observations already drawn in the current batch, ensuring the network learns from genuinely independent information.16

## **6\. The Loss Function Conflict and Inference Mismatch**

The optimization backbone relies on a VectorTrendLoss composite, which currently generates severe internal contradictions that suppress tradeable alpha generation.1

### **The Accuracy-Performance Conflict**

The loss function simultaneously optimizes a Huber Loss alongside a Hard-Pair ranking loss.1 Huber loss acts as a traditional error minimizer, shrinking predictions toward the mean to minimize absolute error on the noisy center of the distribution. Conversely, statistical arbitrage only monetizes the extreme cross-sectional tails. By weighting Huber loss heavily, the model wastes parameter capacity fitting unpredictable market noise rather than optimizing the rank ordering of actionable outliers.

### **Gradient Interference**

Furthermore, the inclusion of the Concordance Correlation Coefficient (CCC) directly conflicts with Huber loss.1 While Huber pulls predictions toward zero to play it safe, CCC aggressively penalizes variance collapse, pulling gradients outward to match the actual variance of the targets.1 This gradient interference destabilizes the Mixture-of-Experts routing.1 The loss function must pivot to a Rank-IC Hybrid Engine, drastically reducing or eliminating Huber loss in favor of direction-aware, pairwise ranking objectives that prioritize the tails.

### **The Train/Serve Scaling Mismatch**

A critical geometric mismatch currently corrupts live portfolio sizing. During training, the pipeline enables a cumulative target scaling factor of ![][image5] (approximately 6.3) to account for the multi-day horizon.1 However, during inference, this flag is disabled by default.1 Consequently, the model generates live predictions that are mathematically 6.3 times too small.1 The inference pipeline must be immediately aligned to ensure live data geometry perfectly matches the training geometry.1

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

#### **עבודות שצוטטו**

1. Backtest.md  
2. Statistical Arbitrage in the U.S. Equities Market | Request PDF \- ResearchGate, נרשמה גישה בתאריך יוני 10, 2026, [https://www.researchgate.net/publication/227623962\_Statistical\_Arbitrage\_in\_the\_US\_Equities\_Market](https://www.researchgate.net/publication/227623962_Statistical_Arbitrage_in_the_US_Equities_Market)  
3. Avellaneda and Lee Is Not Dead. It Is Just Much Harder to Trade ..., נרשמה גישה בתאריך יוני 10, 2026, [https://medium.com/@oren.j.tapiero/avellaneda-and-lee-is-not-dead-it-is-just-much-harder-to-trade-than-it-looks-b6dac83b5dfa](https://medium.com/@oren.j.tapiero/avellaneda-and-lee-is-not-dead-it-is-just-much-harder-to-trade-than-it-looks-b6dac83b5dfa)  
4. What Are Mean Reversion Trading Strategies? \- Cube Exchange, נרשמה גישה בתאריך יוני 10, 2026, [https://www.cube.exchange/what-is/mean-reversion-trading-strategies](https://www.cube.exchange/what-is/mean-reversion-trading-strategies)  
5. Pairs Trading\_Testing the Consistency of a Statistical Arbitrage Strategy \- Erasmus University Thesis Repository, נרשמה גישה בתאריך יוני 10, 2026, [https://thesis.eur.nl/pub/8530/Cummins,%20R.L.%20(299180).pdf](https://thesis.eur.nl/pub/8530/Cummins,%20R.L.%20\(299180\).pdf)  
6. Machine Learning-Based Bitcoin Trading Under Transaction Costs: Evidence From Walk-Forward Forecasting \- arXiv, נרשמה גישה בתאריך יוני 10, 2026, [https://arxiv.org/html/2606.00060v1](https://arxiv.org/html/2606.00060v1)  
7. QMIT by QuantZ presents the Q2 recap of Smart Beta Book \- Interactive Brokers, נרשמה גישה בתאריך יוני 10, 2026, [https://www.interactivebrokers.com/campus/ibkr-quant-news/qmit-by-quantz-presents-the-q2-recap-of-smart-beta-book/](https://www.interactivebrokers.com/campus/ibkr-quant-news/qmit-by-quantz-presents-the-q2-recap-of-smart-beta-book/)  
8. VOLATILITY AND COMPOUNDING EFFECTS ON BETA AND RETURNS, נרשמה גישה בתאריך יוני 10, 2026, [ftp://ftp.repec.org/opt/ReDIF/RePEc/ibf/ijbfre/ijbfr-v6n4-2012/IJBFR-V6N4-2012-1.pdf](ftp://ftp.repec.org/opt/ReDIF/RePEc/ibf/ijbfre/ijbfr-v6n4-2012/IJBFR-V6N4-2012-1.pdf)  
9. before the new york state public service commission, נרשמה גישה בתאריך יוני 10, 2026, [https://documents.dps.ny.gov/public/Common/ViewDoc.aspx?DocRefId={D95D9314-2C5E-4B14-9C3E-CC9E2917BF27}](https://documents.dps.ny.gov/public/Common/ViewDoc.aspx?DocRefId=%7BD95D9314-2C5E-4B14-9C3E-CC9E2917BF27%7D)  
10. (PDF) Time Dependence of CAPM Betas on the Choice of Interval Frequency and Return Timeframes: Is There an Optimum? \- ResearchGate, נרשמה גישה בתאריך יוני 10, 2026, [https://www.researchgate.net/publication/365240657\_Time\_Dependence\_of\_CAPM\_Betas\_on\_the\_Choice\_of\_Interval\_Frequency\_and\_Return\_Timeframes\_Is\_There\_an\_Optimum](https://www.researchgate.net/publication/365240657_Time_Dependence_of_CAPM_Betas_on_the_Choice_of_Interval_Frequency_and_Return_Timeframes_Is_There_an_Optimum)  
11. On statistical arbitrage under a conditional factor model of equity returns. \- arXiv, נרשמה גישה בתאריך יוני 10, 2026, [https://arxiv.org/pdf/2309.02205](https://arxiv.org/pdf/2309.02205)  
12. Pairs Trading: Complete Strategy Guide with Python 2026 \- Quantt, נרשמה גישה בתאריך יוני 10, 2026, [https://www.quantt.co.uk/resources/pairs-trading-guide](https://www.quantt.co.uk/resources/pairs-trading-guide)  
13. Mathematical aspects of Pairs Trading \- Diva-Portal.org, נרשמה גישה בתאריך יוני 10, 2026, [https://www.diva-portal.org/smash/get/diva2:1477748/FULLTEXT01.pdf](https://www.diva-portal.org/smash/get/diva2:1477748/FULLTEXT01.pdf)  
14. Algorithmic Trading Strategies | Types, Creation, Risk Management & Applications, נרשמה גישה בתאריך יוני 10, 2026, [https://www.quantinsti.com/articles/algorithmic-trading-strategies/](https://www.quantinsti.com/articles/algorithmic-trading-strategies/)  
15. Purged K-Fold: Why Standard Cross-Validation Breaks in Finance, נרשמה גישה בתאריך יוני 10, 2026, [https://ariaanalyst.pro/blog/purgedkfold-financial-ml](https://ariaanalyst.pro/blog/purgedkfold-financial-ml)  
16. MetaTrader 5 Machine Learning Blueprint (Part 5): Sequential Bootstrapping—Debiasing Labels, Improving Returns \- MQL5 Articles, נרשמה גישה בתאריך יוני 10, 2026, [https://www.mql5.com/en/articles/20059](https://www.mql5.com/en/articles/20059)

[image1]: <data:image/png;base64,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>

[image2]: <data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAcAAAAeCAYAAADgiwSAAAAAo0lEQVR4XmNgGOpABV0ABhSBeCG6IAy0ArELuiAIcADxViCWRhbMA+L/aPgnEFuCJHmAWBKII4D4H5QtBsTMIEkYKGeA6MIALEC8Boifo0uAgDgQ3wXiA2jiYGADxL+BeBK6BAgUMUDsC2KAWAFynDBIAmbfWyDWBGJjIF4MxJxgbQyQIHvIAPHGKiA2g0mAgC8QfwTiDUDsiSwBA7DAGAXIAAD8ORoJ0Ewr5QAAAABJRU5ErkJggg==>

[image3]: <data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAACsAAAAaCAYAAAAue6XIAAAA/ElEQVR4Xu2VMQ4BURCGR9BJREOEhEqroBJXcAKlxAUkXEWh0esUWqUoOIFEFG5AI8E/GcXu7IoR2dd4X/IV+2Z299/kvVkij8fzC1lY14vvqMEOTOlCwqRJ3ruF63ApnjzcwAMsqVqSnOEdXuGDjGH7JM0TXXBEj74IO4M32NUFR5jCDkiatK4xhc3BMsmeWcLq69o1prAMn37rFuCTWyT5IItWzGEL8Agraj2OBtzBk9GM3PYRc9gmXJD9wUlgDstjKziyeEC7xhyWx1aL5Hc3haNwOXH4HAxJwu5VLUIbrkgaxyQ3u+JC0bHJzoNNGj65PMY8Ho/H86c8AZR2QB0ZZIUsAAAAAElFTkSuQmCC>

[image4]: <data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAACsAAAAaCAYAAAAue6XIAAABIklEQVR4Xu2VsWoCQRCGR6KQIhBTBUkgNqkttAp5gDR5AstAXiCQtHkHGwsF7e0sbC0lTZ4gIBa+gQERTP5hUnhzK5k9yaaZD77iZnbZ/2BvjshxnEOowLou7uMK3sCSbvwxRyTnvsFpthXmFM7gBzxXPQvXumBkCbfwE36RMWybZPGLbhjp6EIk9xQRtgc38FY3jCQJ+0CySBtLkrAnsEZyZ8bw8uc5liRhGf76rVegSvIy2n6gxh7Ltl8xhz2Dc3ih6ho+eAAXAdeBGnvHGw2YwzbgCJZ1I4Jk14DH1u7I4gEdS7KwPLaaJL+7LnzKtk0cEpb/YI8kYd9VL0cLTkgWPpNsjqVo2BXlxyY73F2k4S+Xx1hRiob9F151wXEcx6Fvr+VHellJ1mYAAAAASUVORK5CYII=>

[image5]: <data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAACYAAAAZCAYAAABdEVzWAAABM0lEQVR4Xu2Ur0uDQRzGH3EL4tZkIAiCWIZxGKxTBIO2gc2wYjBabDb/gsFgQUyGxcUFBf8Fq0GDBnFNg4Lb8+Xu9Pju1u5eDfeBDy/3vO8LD/cLyGQy0dimbR1aanSLLtN59S4pl3RMr1Quhe7pgh1LqQv68PNFYl4RLnZCv1VWp290TuXRWaWnmC5WobcwJXxkOR/pksqjUqZduo/pYmv0BaaEjyvcUHk0VugN3UC42A7MMs4qJv9Ep0Q79NiOQ8VcVmixA9rH72kLFduzWaHFhjBL6AgVkz30joKLfdInzxFMMZcvYvbmr9I7uqnyJIRmTDinXypz95js0+TIIZBiA5jZcqzTZ5hrRZBL9QxmiZMjsySlfGUfOZr0mh7SHv2gLe/9n7JLj+zTn9FMJvPvmQCLqUn7c/nZewAAAABJRU5ErkJggg==>