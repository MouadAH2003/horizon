# Legacy notebooks (2022 to 2023)

The original version of this project: ANN, LSTM and ARIMA notebooks on Microsoft daily closes, plus
the slide deck that presented them (in French). They are kept for history and are not maintained.

What the new package does differently, and why:

- **Evaluation.** The notebooks scaled the whole series before splitting and scored one-step-ahead
  predictions with R², which rewards models for copying yesterday's price. Horizon fits on data before
  each cutoff only, forecasts several days ahead and always compares against the naive forecast.
- **Uncertainty.** Every Horizon forecast has prediction intervals, and their coverage is measured.
- **Reproducibility.** One installable package, pinned lock file, tests and CI instead of notebooks
  that depended on a removed statsmodels module (`statsmodels.tsa.arima_model`).

`requirements.txt` here lists the TensorFlow stack the notebooks need (Python 3.11+).
