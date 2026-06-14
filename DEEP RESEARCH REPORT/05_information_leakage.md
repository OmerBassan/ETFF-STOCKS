## **5\. Information Leakage and Overlapping Labels**

The neural network training pipeline correctly implements Purged Walk-Forward Cross-Validation to prevent inter-fold temporal leakage.1 However, Label Concurrency remains a destructive force within the training set.

### **The Mathematics of Overlapping Labels**

Because the target variable represents cumulative forward days, the observation at day ![][image2] shares extensive identical future return data with the observation at day ![][image4].1 When the algorithm batches these highly correlated samples using standard random selection, the network encounters the exact same macroeconomic movement multiple times, interpreting it as independent verifications of a pattern.16 This forces the optimizer into a state of severe overconfidence.

### **Remediation Strategy: Sequential Bootstrapping**

Standard random sampling must be replaced by Sequential Bootstrapping. This algorithm dynamically updates the probability of drawing a specific observation based on how much of its temporal span overlaps with observations already drawn in the current batch, ensuring the network learns from genuinely independent information.16

[image2]: <data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAcAAAAeCAYAAADgiwSAAAAAo0lEQVR4XmNgGOpABV0ABhSBeCG6IAy0ArELuiAIcADxViCWRhbMA+L/aPgnEFuCJHmAWBKII4D4H5QtBsTMIEkYKGeA6MIALEC8Boifo0uAgDgQ3wXiA2jiYGADxL+BeBK6BAgUMUDsC2KAWAFynDBIAmbfWyDWBGJjIF4MxJxgbQyQIHvIAPHGKiA2g0mAgC8QfwTiDUDsiSwBA7DAGAXIAAD8ORoJ0Ewr5QAAAABJRU5ErkJggg==>

[image4]: <data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAACsAAAAaCAYAAAAue6XIAAABIklEQVR4Xu2VsWoCQRCGR6KQIhBTBUkgNqkttAp5gDR5AstAXiCQtHkHGwsF7e0sbC0lTZ4gIBa+gQERTP5hUnhzK5k9yaaZD77iZnbZ/2BvjshxnEOowLou7uMK3sCSbvwxRyTnvsFpthXmFM7gBzxXPQvXumBkCbfwE36RMWybZPGLbhjp6EIk9xQRtgc38FY3jCQJ+0CySBtLkrAnsEZyZ8bw8uc5liRhGf76rVegSvIy2n6gxh7Ltl8xhz2Dc3ih6ho+eAAXAdeBGnvHGw2YwzbgCJZ1I4Jk14DH1u7I4gEdS7KwPLaaJL+7LnzKtk0cEpb/YI8kYd9VL0cLTkgWPpNsjqVo2BXlxyY73F2k4S+Xx1hRiob9F151wXEcx6Fvr+VHellJ1mYAAAAASUVORK5CYII=>
