# Reduced-Order Risk-Neutral Distribution Forecasting

Code accompanying [*Reduced-Order Forecasting of Risk-Neutral Distributions via Atomic Measures and Martingale Couplings*](paper.pdf).

O. Ben Kaddour and V. M. Preciado 

We investigate whether the cross-maturity structure of option prices can be exploited to reduce the dimensionality of distributional forecasting. We evolve only the shortest-maturity risk-neutral distribution through time and reconstruct successive maturities using learned martingale kernels. This reduces the dimension of the temporal state and preserves static no-arbitrage.

- **Benchmark:** Heston dynamics with 20 atoms per maturity, maturities of 30, 60, and 90 trading days, and forecast horizons of 1–15 days.
- **Evaluation:** call-price RMSE, log-price Wasserstein distance, persistence-relative skill, and static no-arbitrage diagnostics.
- **Implementation:** NumPy simulation and neural training, forecast evaluation, and figure generation. [analysis.ipynb](analysis.ipynb) provides a runnable example.

## Reproducibility

Python 3.10+.

```bash
python -m pip install numpy cvxpy osqp matplotlib
python run.py check
python run.py all --quick --output outputs/quick
python plot.py outputs/quick
```

Run the full benchmark with python run.py all --output outputs/paper, then generate figures with python plot.py outputs/paper. Outputs include simulated data, trained models, forecast tables, and diagnostics.

