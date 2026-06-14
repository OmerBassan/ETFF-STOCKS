## **2\. The Mechanics of Beta Drift and Dynamic Hedging**

A critical mandate of the statistical arbitrage strategy is maintaining strict beta neutrality.1 Currently, the system neutralizes market beta by regressing the target weight vector against trailing 60-day Ordinary Least Squares (OLS) betas.1

### **The Divergence of Dollar Neutrality and Beta Drift**

Over a multi-week holding period, dollar neutrality and beta neutrality diverge significantly due to the asymmetric compounding of asset returns. This phenomenon, known as beta drift, occurs because winning positions compound and grow in notional size relative to losing positions.7 Furthermore, OLS beta is a static, backward-looking point estimate that adapts too slowly during sudden regime shifts, leaving the portfolio exposed to severe, unhedged factor drift.8

### **Remediation Strategy: State-Space Modeling**

The rolling 60-day OLS must be replaced with a Kalman filter for dynamic hedge ratio estimation.11 The Kalman filter treats the beta coefficient as a hidden state variable that evolves over time, updating continuously with each new price observation. This allows the estimate to adapt instantly to structural breaks in correlation, ensuring the portfolio neutralizes the true, instantaneous factor risk.
