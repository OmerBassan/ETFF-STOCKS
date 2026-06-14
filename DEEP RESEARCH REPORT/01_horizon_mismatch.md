## **1\. The Horizon Mismatch, Alpha Decay, and the Avellaneda-Lee Framework**

The fundamental thesis of the existing strategy is predicated on the mean reversion of firm-specific, idiosyncratic price dislocations, an approach deeply rooted in the Avellaneda-Lee framework.1 Within this theoretical paradigm, asset returns are orthogonalized to isolate the residual component, which is subsequently modeled as a stationary Ornstein-Uhlenbeck (O-U) process.1

### **The Mathematical Reality of Idiosyncratic Reversion Dynamics**

The pipeline currently trains the neural network to forecast the 40-day cumulative forward residual, utilizing a fixed 40-day holding period managed via daily overlapping tranches.1 This structural choice is highly destructive to risk-adjusted returns. In an O-U process, empirical probes of the current universe indicate that in fast-reverting assets, the theoretical half-life of a dislocation is roughly 18 days.1 However, modern empirical replications demonstrate that actionable mean-reverting alpha decays significantly faster—often within 3 to 10 days—due to aggressive harvesting by competing algorithms.3  
By forcing a 40-day prediction target, the pipeline exposes the portfolio to uncompensated random walk variance and systemic macroeconomic factor drift.1 Furthermore, overlapping tranches systematically dilute high-conviction signals, blending optimal current-day Kelly bets with stale, legacy signals that have already converged.5

### **Remediation Strategy: Horizon Compression**

To achieve the mandate of a greater than 1.5 Sharpe ratio, the rigid 40-day horizon and overlapping tranche architecture must be dismantled. The neural network's objective function must shift to forecasting highly actionable horizons ranging from 3 to 10 days.1 Correspondingly, portfolio weights must reflect the current day's optimal Kelly fraction based on instantaneous predictive edge.
