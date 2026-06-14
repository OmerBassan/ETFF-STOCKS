## **4\. Execution Friction and the Confidence Gate**

High-frequency mean-reversion strategies frequently fall victim to microstructural noise and continuous transaction cost erosion.

### **Bypassing Bid-Ask Bounce**

Because the strategy systematically executes on Daily Close prices (Adj\_Close), it is structurally insulated from the intraday bid-ask bounce that commonly plagues continuous mean-reversion algorithms.1

### **The Deterministic Confidence Gate**

Rather than relying on overly complex and potentially unstable Deep Reinforcement Learning agents for execution, the system already possesses an elegant and highly effective solution: the Confidence Gate.1 By measuring the cross-sectional standard deviation of active predicted residuals (pred\_spread), the gate functions as a deterministic deadband.1 During low-volatility drift markets where prediction spreads cluster tightly around zero, the gate rightfully prevents trading, thereby avoiding unnecessary 5 basis point transaction costs on marginal predictions.1 Historical tests demonstrate that restricting execution to the top 75% of high-dispersion days increases the strategy's Sharpe ratio substantially.1 This filter provides the exact cost-aware execution gating required to preserve net profitability.1
