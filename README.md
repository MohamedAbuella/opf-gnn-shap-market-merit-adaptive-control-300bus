# Market-Merit-Preserving Adaptive OPF Control Selection (AC Sensitivity vs. GNN-Grad vs. GNN-SHAP vs. Global GNN-SHAP) — IEEE 300-Bus System

[![Live Dashboard Preview](https://img.shields.io/badge/📊_Explore_Interactive_Dashboard-Click_Here-blue?style=for-the-badge)](https://MohamedAbuella.github.io/opf-gnn-shap-market-merit-adaptive-control-300bus/)

Solving the AC Optimal Power Flow (AC-OPF) problem in large transmission networks while respecting wholesale market dispatch and thermal/voltage limits is computationally demanding due to high control dimensionality and nonlinear power-flow couplings. Instead of optimizing all controls simultaneously or altering active dispatch arbitrarily, this repository implements a **two-stage, market-merit-preserving adaptive control-selection pipeline** on the MATPOWER IEEE 300-bus transmission system (`case300`) via `pandapower`. Starting from a load-ramped base operating point and wholesale merit-order schedule (`pandapower.rundcopp`), candidate voltage and reactive controls ($V_g$, $T$, $Q_{\text{sh}}$) are selected adaptively in **Stage 1** (with $P_g$ frozen), escalating to top-ranked generator active powers ($P_g$) in **Stage 2** only if violations remain. A unified load-aware physics-informed Graph Neural Network (GNN) surrogate—trained across multi-load Sobol samples (with continuous `Delta-Load` perturbations and convergence-robust shrink-and-retry) and supervised with dense bus-voltage and node-level auxiliary violation targets (`voltage`, `genQ`, `thermal`)—is evaluated across **AC Sensitivity**, **GNN-Grad**, **GNN-SHAP**, and **Global GNN-SHAP**, alongside an equal-PF-budget **All controls** baseline.

## What is in this repository

| File | Purpose |
|---|---|
| `index.html` | Interactive dashboard (results embedded, opens in any browser) |
| `opf_study.py` | Full study pipeline: `pandapower.networks.case300()` setup, thermal rating computation/loading (`ratings_300bus.json`), load-ramped base calibration and DC-OPF merit-order scheduling, shrink-and-retry Sobol sampling with `Delta-Load` perturbations, unified load-aware physics-informed GNN surrogate training/checkpointing (`.pt`) and optional active fine-tuning, global and per-violation GNN-SHAP analysis, two-stage adaptive OPF (`AC Sensitivity`, `GNN-Grad`, `GNN-SHAP`, `Global GNN-SHAP`) plus `All controls` baseline, dashboard generation, and publication figures/tables/LaTeX export |
| `results.json` | Raw benchmark results from the latest study run (and console log if archived) |

## Dashboard

A load-level selector — corresponding to `1.0×`, `1.1×`, and `1.2×` nominal loading — sits in the top toolbar alongside the sidebar navigation and interactive views:

- **Overview:** scenario summary KPIs and an interactive / compiled methodology workflow diagram.
- **Selection comparison:** cross-load summary table, starting vs. final violation/cost KPI cards, adaptive violation relief trajectories and generation cost bars across equal rounds (with an `All controls` toggle and reference IPOPF context), cumulative power flows and runtime, surrogate and node-auxiliary $R^2$ metrics, and round-by-round selection details (including overlap and Spearman correlation against AC Sensitivity).
- **SHAP importance:** global importance bar charts and beeswarm summary plots across Combined, Violation index, and Generation cost targets (with top-$k$ and control-type filters for $P_g$, $V_g$, $T$, and $Q_{\text{sh}}$), plus a **Local ranking** view for per-violation GNN-SHAP sensitivities.
- **Voltage profile:** bus voltage magnitude ($\vert{}V\vert{}$ in pu) profiles across monitored buses with toggles for the starting point, best run, method runs, and full-space run.
- **Violations & variations:** interactive inspection of signed violations by type (`V`, `Branch`, `Q`, `P`), control variations ($\Delta$ in % span or physical units vs. start or previous round), and bus voltage deviations ($\Delta V$).
- **Method description & GitHub repo:** concise overview of the selection modes, two-stage market-merit workflow, and direct link to the repository.

## Quick start

View the dashboard: open `index.html` locally in any browser, or explore the [live dashboard](https://MohamedAbuella.github.io/opf-gnn-shap-market-merit-adaptive-control-300bus/).

Re-run the simulation pipeline locally:

```bash
git clone [https://github.com/MohamedAbuella/opf-gnn-shap-market-merit-adaptive-control-300bus.git](https://github.com/MohamedAbuella/opf-gnn-shap-market-merit-adaptive-control-300bus.git)
cd opf-gnn-shap-market-merit-adaptive-control-300bus
pip install pandapower numpy pandas scipy scikit-learn shap torch matplotlib
python opf_study.py