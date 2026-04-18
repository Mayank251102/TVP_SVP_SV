# TVP-SVAR-SV Replication
**Oil Price Shocks and Financial Stress in India**

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Paper](https://img.shields.io/badge/Paper-Energy%20Economics%202023-orange)](https://doi.org/10.1016/j.eneco.2023.106703)

Replication of [Anand, Paul & Nair (2023)](https://doi.org/10.1016/j.eneco.2023.106703)
in Python. Estimates a **Time-Varying Parameter SVAR with Stochastic Volatility**
on monthly Indian data (2001–2022) to study how oil supply, demand, and risk
shocks affect India's Financial Stress Index over time.

---

## Key Results

| Shock | Effect on FSI |
|---|---|
| Supply-specific | ≈ 0, insignificant |
| Expected demand | ↓ Reduces stress |
| Risk / VIX | ↑ Raises stress (intensifies post-2015) |
| FSI → Oil | ≈ 0 (India is a price-taker) |

---

## Structure
```bash
├── data/ # FSI sub-indices, oil prices, VIX, USD/INR
├── src/ # Gibbs sampler, IRF computation, plotting
├── notebooks/ # Step-by-step walkthrough (01→04)
└── outputs/ # Figures and saved posteriors
```bash

## Quickstart

```bash
pip install -r requirements.txt
python src/tvp_svar_sv.py --draws 40000 --burnin 10000
python src/irf_computation.py
python src/plotting.py
```

---

## MCMC Settings
40,000 draws · 10,000 burn-in · Lag order p=2 · Cholesky identification ·
KSC stochastic volatility · Priors from first 40 observations

---

## Authors
**Shreya Singla & Mayank Rathi** — ECO613M, Department of Economic Sciences, IIT Kanpur, 
April 2026

## Citation
> Anand, B., Paul, S., & Nair, A.R. (2023). Time-varying effects of oil price
> shocks on financial stress: Evidence from India. *Energy Economics*, 122, 106703.
> [doi:10.1016/j.eneco.2023.106703](https://doi.org/10.1016/j.eneco.2023.106703)
