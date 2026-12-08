# Risk-neutral distribution forecasting

Code accompanying [*Reduced-Order Forecasting of Risk-Neutral Distributions via Atomic Measures and Martingale Couplings*](paper.pdf).

Finite atomic measures represent risk-neutral distributions across maturities. The experiments compare joint temporal evolution followed by calendar-arbitrage repair with shortest-maturity evolution and learned martingale kernels that reconstruct longer maturities.

- **Benchmark:** Heston dynamics with 20 atoms per maturity, maturities of 30, 60, and 90 trading days, and forecast horizons of 1–15 days.
- **Evaluation:** call-price RMSE, log-price Wasserstein distance, persistence-relative skill, and static no-arbitrage diagnostics.
- **Implementation:** NumPy simulation and neural training, forecast evaluation, and figure generation. [analysis.ipynb](analysis.ipynb) provides a runnable example.

## Run

Python 3.10+.

```bash
python -m pip install numpy cvxpy osqp matplotlib
python run.py check
python run.py all --quick --output outputs/quick
python plot.py outputs/quick
```

The quick run exercises the workflow on a small dataset. Run the full benchmark with `python run.py all --output outputs/paper`, then generate figures with `python plot.py outputs/paper`. Outputs include simulated data, trained models, forecast tables, and diagnostics. Install Jupyter to use the notebook; `python run.py --help` lists command options.

Pretrained checkpoints are not included. Exact reproduction of the paper's numerical tables remains unverified.
