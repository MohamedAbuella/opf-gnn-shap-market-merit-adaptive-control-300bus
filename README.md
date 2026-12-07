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
```
Useful CLI options:
- `python opf_study.py --quick` (or `--ns=256`): fast smoke test writing `results_test.json`, `dashboard_test.html`, and `Output_test/`.
- `python opf_study.py --scales=1.1,1.2`: run on a custom comma-separated list of load scales.
- `python opf_study.py --s1-rounds=40,80,106 --s2-rounds=15,15`: customize Stage 1 and Stage 2 round control increments.
- `python opf_study.py --retrain`: force retraining of the unified load-aware GNN surrogate checkpoint.
- `python opf_study.py --dashboard-only`: rebuild `dashboard.html`, `Output/` figures/tables, and `Output/paper_draft.tex` from `results.json`.
- Additional flags: `--no-ratings`, `--ratings=<path>`, `--ckpt=<path>`, `--no-market-init`, `--no-accept-guard`, `--no-soft`, `--maxit=<n>`.

Copy or rename `dashboard.html` to `index.html` to update the GitHub Pages deployment. Fixed random seeds ensure reproducibility, though minor numerical variations may occur across different PyTorch and library versions.

## Methodology

- **Network & Thermal Ratings:** MATPOWER IEEE 300-bus system modeled via `pandapower.networks.case300()` across `1.0×`, `1.1×`, and `1.2×` demand scaling (`SCALES = [1.0, 1.1, 1.2]`), with load-ramped base-point calibration (`calibrate_base`), wholesale merit-order DC-OPF scheduling (`market_schedule` via `pandapower.rundcopp`), and branch thermal ratings (`ratings_300bus.json`, `RATING_MARGIN = 1.3`, `RATING_FLOOR_MVA = 50.0`).
- **Two-Stage Control Protocol:** **Stage 1** (`STAGE1_ROUNDS = [40, 80, 106]`) selects candidate voltage/reactive controls ($V_g$, $T$, $Q_{\text{sh}}$) while keeping generator active powers ($P_g$) frozen to preserve market merit order; **Stage 2** (`STAGE2_ROUNDS = [15, 15]`) activates top-ranked $P_g$ controls only if violations remain after voltage/reactive controls are exhausted, with optional thermal-aware acceptance guarding and soft rescue.
- **Sampling & Unified Physics-Informed GNN Surrogate:** Sobol quasi-Monte Carlo samples per load level (`NS = 768` by default) combining global and local perturbations around the calibrated operating point (with sparse capped shunt moves, shrink-and-retry on non-convergence, optional stage regimes, and continuous `Delta-Load` perturbations) are evaluated via AC power flow. A unified, load-aware physics-informed GNN surrogate pair (`6` layers, hidden dimension `64`) with impedance-weighted graph propagation, random-walk and global context pooling, asymmetric HV/LV transformer edge updates, dense bus-voltage supervision, analytical physics residuals, and node-level auxiliary violation heads (`voltage`, `genQ`, `thermal`) predicts violation index and generation cost.
- **Compared Selection Modes:**
  1. **AC Sensitivity (Baseline):** Finite-difference AC power-flow sensitivities of active node-level violations (or cost once feasible).
  2. **GNN-Grad:** Autograd sensitivities of the GNN's de-standardised node-level violation outputs (or cost surrogate once feasible) averaged over local perturbations near the current operating point.
  3. **GNN-SHAP:** Balanced local `GradientExplainer` (Expected Gradients) attributions on top candidate controls at the current operating point with local fill.
  4. **Global GNN-SHAP:** Global `GradientExplainer` attributions computed once with zero per-round scoring overhead.
  5. **All controls:** Equal-PF-budget `SLSQP` optimization over all available controls (toggleable in the dashboard).

## Notes and limitations

- GNN-Grad, GNN-SHAP, and Global GNN-SHAP score controls using the physics-informed GNN surrogate rather than evaluating finite-difference AC power flows for every candidate control at every round; hold-out and node-auxiliary $R^2$ metrics are reported in the dashboard.
- `SLSQP` iterations are capped per round (`MAXIT = 22` by default) and treat transformer tap positions as continuous relaxations, so warm-started rounds may terminate before strict optimality tolerances when constraints are tight.
- Thermal ratings in `ratings_300bus.json` are derived from a margin/floor rule on nominal-snapshot loading when explicit branch ratings are absent in `case300`.

## Relation to Previous Work

This repository extends prior GNN-SHAP and adaptive IEEE 300-bus control-selection work by incorporating **wholesale market merit-order dispatch initialization**, **two-stage control selection** (voltage/reactive controls first with $P_g$ frozen, followed by selective $P_g$ activation only when needed), **thermal rating management with acceptance/soft guards**, and comparison across **AC Sensitivity, GNN-Grad, GNN-SHAP, Global GNN-SHAP, and All controls**.

## Citation

If you use or build upon the **adaptive GNN-SHAP control-selection framework, simulation code, or benchmark results** presented in this repository, please cite this work:

> M. Abuella, *"Market-Merit-Preserving Adaptive Control Selection for AC Optimal Power Flow in the IEEE 300-Bus Transmission System Using Physics-Informed GNNs and SHAP,"* GitHub Repository, https://github.com/MohamedAbuella/opf-gnn-shap-market-merit-adaptive-control-300bus, 2026.

If you reference the **original core methodology** for effective control selection in OPF, please cite the base preprint:

> M. Abuella and C. J. Hatziadoniu, "Selection of Most Effective Control Variables for Solving Optimal Power Flow Using Sensitivity Analysis in Particle Swarm Algorithm," [arXiv:1601.04150](https://arxiv.org/abs/1601.04150), 2016.

## License

Released under the MIT License.

---
### XAI & Graph Learning for Optimal Power Flow (Research Suite)
Explore the companion repositories in this research series:
- [1. Classical Sensitivity + PSO (IEEE 30-Bus)](https://github.com/MohamedAbuella/opf-control-variable-selection)
- [2. Tree-SHAP Control Selection (IEEE 30-Bus)](https://github.com/MohamedAbuella/opf-shap-control-selection)
- [3. Tree-SHAP Control Selection (GB System)](https://github.com/MohamedAbuella/opf-shap-control-selection-gb)
- [4. Tree-SHAP Control Selection (IEEE 118-Bus)](https://github.com/MohamedAbuella/opf-tree-shap-control-selection-118bus/blob/main/README.md)
- [5. GNN-SHAP Control Selection (IEEE 118-Bus)](https://github.com/MohamedAbuella/opf-gnn-shap-control-selection-118bus)
- [6. Adaptive GNN-SHAP Control Selection (IEEE 118-Bus)](https://github.com/MohamedAbuella/opf-gnn-shap-adaptive-control-selection-118bus)
- [7. Adaptive GNN-SHAP Control Selection (IEEE 300-Bus)](https://github.com/MohamedAbuella/opf-gnn-shap-adaptive-control-selection-300bus)
- [8. Market-Merit-Preserving Adaptive Control Selection (IEEE 300-Bus)](https://github.com/MohamedAbuella/opf-gnn-shap-market-merit-adaptive-control-300bus/blob/main/README.md)
---
