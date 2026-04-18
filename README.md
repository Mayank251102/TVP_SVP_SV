# TVP-SVAR-SV Replication
### Oil Price Shocks and Financial Stress in India

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](https://www.python.org/)
[![Paper](https://img.shields.io/badge/Paper-Energy%20Economics%202023-orange)](https://doi.org/10.1016/j.eneco.2023.106703)

---

## About

This repository contains a full Python replication of:

> **Anand, B., Paul, S., & Nair, A.R. (2023).**
> *Time-varying effects of oil price shocks on financial stress: Evidence from India.*
> Energy Economics, 122, 106703.
> [doi:10.1016/j.eneco.2023.106703](https://doi.org/10.1016/j.eneco.2023.106703)

We estimate a **Time-Varying Parameter Structural VAR with Stochastic Volatility
(TVP-SVAR-SV)** on monthly Indian macro-financial data (January 2001 – February 2022)
and reproduce the paper's main impulse response function (IRF) results.

The model decomposes oil price movements into three structurally identified shocks —
**supply-specific**, **expected demand**, and **risk (VIX)** — and traces their
time-varying effects on India's **Financial Stress Index (FSI)**.

---

## Repository Contents
> [doi:10.1016/j.eneco.2023.106703](https://doi.org/10.1016/j.eneco.2023.106703)

```bash
tvp-svar-replication/
│
├── code.py # Full replication: data loading, FSI PCA,
│ # TVP-SVAR-SV Gibbs sampler, IRF computation,
│ # and all figures
│
├── FSI_data.csv # India Financial Stress Index
│ # Columns: Date, FSI_MM, FSI_DM, FSI_EM,
│ # FSI_B, FSI_FX, FSI_VEW, FSI_PCA
│
├── data.csv # Main macro-financial dataset
│ # Columns: Date, OilReturn, OilEquityIndex,
│ # VIX, ExchangeRate
│
└── README.md
```


---

## Data Description

### `data.csv` — Macro-Financial Variables

| Column | Description | Source |
|---|---|---|
| `Date` | Monthly date (YYYY-MM-DD) | — |
| `OilReturn` | Brent crude oil price returns (INR-adjusted, Δlog) | IMF Primary Commodity Prices + RBI |
| `OilEquityIndex` | NYSE Arca Oil Index returns | Bloomberg / Yahoo Finance |
| `VIX` | CBOE Volatility Index (monthly average) | FRED |
| `ExchangeRate` | USD/INR monthly average | RBI / FRED |

**Sample:** January 2001 – February 2022 &nbsp;·&nbsp; 255 monthly observations

---

### `FSI_data.csv` — India Financial Stress Index

| Column | Description |
|---|---|
| `Date` | Monthly date (YYYY-MM-DD) |
| `FSI_MM` | Money market sub-index (MIBOR volatility, TED spread) |
| `FSI_DM` | Debt market sub-index (G-sec yield spread) |
| `FSI_EM` | Equity market sub-index (Nifty 500 volatility, drawdown) |
| `FSI_B` | Banking sector sub-index (bank beta, bank stock volatility) |
| `FSI_FX` | Foreign exchange sub-index (USD/INR volatility, depreciation) |
| `FSI_VEW` | Variance equal-weighted aggregate FSI |
| `FSI_PCA` | PCA-based aggregate FSI ← **used in estimation** |

The first principal component of the five sub-indices explains ≈ 48% of total
variation. The FSI spikes sharply at the 2008 GFC, 2013 Taper Tantrum,
and 2020 COVID-19 — validating the construction.

---

## Model: TVP-SVAR-SV

The core observation equation is:

$$\mathbf{y}_t = X_t\,\boldsymbol{\beta}_t + \boldsymbol{u}_t, \qquad
\boldsymbol{u}_t = A_t^{-1}\,\Lambda_t\,\boldsymbol{\varepsilon}_t$$

with three random-walk state equations for time-varying VAR coefficients
($\boldsymbol{\beta}_t$), contemporaneous relations ($\boldsymbol{\alpha}_t$),
and log-volatilities ($\log\sigma_{it}$).

**Variable ordering (Cholesky identification):**
`OilReturn` → `OilEquityIndex` → `VIX` → `FSI_PCA`

This recovers three structural shocks:
1. **Supply shock** — identified via oil price returns
2. **Expected demand shock** — identified via oil equity index
3. **Risk shock** — identified via VIX

### MCMC Settings

| Setting | Value |
|---|---|
| Total draws | 40,000 |
| Burn-in discarded | 10,000 |
| Retained draws | 30,000 |
| Lag order *p* | 2 |
| SV step | Kim-Shephard-Chib (1998) mixture |
| Priors | Calibrated on first 40 observations |
| IRF horizon | 20 months |
| IRF credible bands | 16th–84th percentile |

---

## Installation

```bash
git clone https://github.com/YOUR_USERNAME/tvp-svar-replication.git
cd tvp-svar-replication
pip install -r requirements.txt
```

**Required packages:**
```bash
numpy>=1.24
scipy>=1.10
pandas>=2.0
matplotlib>=3.7
plotly>=5.14
statsmodels>=0.14
scikit-learn>=1.3
tqdm>=4.65
```


---

## Usage

Everything runs from a single script:

```bash
python code.py
```

`code.py` executes the following steps in order:

| Step | What it does |
|---|---|
| 1. Data loading | Reads `data.csv` and `FSI_data.csv`, aligns dates, handles missing values |
| 2. FSI | Loads `FSI_PCA` column directly; PCA already computed in `FSI_data.csv` |
| 3. Estimation | Runs Gibbs sampler (FFBS + KSC stochastic volatility) — allow 20–45 min |
| 4. IRFs | Computes time-varying accumulated IRFs at each posterior draw |
| 5. Figures | Saves all plots to `outputs/figures/` |

### Expected Outputs
```bash
outputs/figures/
├── irf_supply_FSI_panel.png # Supply shock → FSI (4, 8, 12 months)
├── irf_demand_FSI_panel.png # Demand shock → FSI (panel)
├── irf_demand_FSI_periods.png # Demand shock → FSI (selected dates)
├── irf_vix_FSI_panel.png # VIX shock → FSI (panel)
├── irf_FSI_oil_panel.png # FSI → Oil price (panel)
├── irf_supply_FSI_3d.png # 3D surface: supply shock → FSI
├── irf_demand_FSI_3d.png # 3D surface: demand shock → FSI
├── irf_vix_FSI_3d.png # 3D surface: VIX shock → FSI
└── fsi_timeseries.png # FSI over time with event markers
```


---

## Key Results

| Shock | Effect on FSI | Mechanism |
|---|---|---|
| Supply-specific | ≈ 0, insignificant | India buffers supply shocks via administered prices |
| Expected demand | **↓ Reduces stress** | Financialisation: rising demand → rising earnings expectations |
| Risk / VIX | **↑ Raises stress** | Global risk transmission into Indian equity and FX markets |
| FSI → Oil | ≈ 0, insignificant | India is a price-taker in global oil markets |

The risk shock channel has **strengthened after 2015**, consistent with India's
deepening financial market integration.

---

## Replication Accuracy

| Figure | Result |
|---|---|
| Supply shock → FSI | ✅ Matched |
| Demand shock → FSI (panel) | ✅ Matched |
| Demand shock → FSI (periods) | ⚠️ GFC period minor slope deviation |
| VIX shock → FSI | ⚠️ Peak ≈ 2.8 vs 2.5 in paper |
| FSI → Oil | ✅ Matched |
| 3D IRF surfaces | ✅ Qualitatively matched |

Minor deviations stem from MCMC randomness (random seed), FSI PCA scaling,
and data vintage differences. All qualitative conclusions are fully reproduced.

---

## Authors

**Mayank Rathi & Shreya Singla** \
Department of Economic Sciences, IIT Kanpur \
*ECO613M — April 2026*

---

## Citation

If you use this code, please cite the original paper:

```bibtex
@article{anand2023tvp,
  title   = {Time-varying effects of oil price shocks on
             financial stress: {E}vidence from {I}ndia},
  author  = {Anand, Bhavesh and Paul, Sunil and Nair, Arjun R.},
  journal = {Energy Economics},
  volume  = {122},
  pages   = {106703},
  year    = {2023},
  doi     = {10.1016/j.eneco.2023.106703}
}
```

---
