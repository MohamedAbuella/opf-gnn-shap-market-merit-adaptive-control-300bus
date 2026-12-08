#!/usr/bin/env python
"""Adaptive OPF control selection (MATPOWER IEEE 300-bus via pandapower)
preserving the wholesale market merit-order dispatch (Stage 1: V/T/Qsh with Pg frozen ->
Stage 2: top-ranked Pg only if violations remain after all V/T/Qsh are used).

Compares four non-redundant selection methods + toggleable All controls baseline:
    1) AC Sensitivity   (exact AC finite-difference baseline)
    2) GNN-Grad         (unified load-aware GNN autograd node-violation sensitivities)
    3) GNN-SHAP         (fast balanced local GradientSHAP + GNN-Grad fill)
    4) Global GNN-SHAP  (global GradientSHAP class-partitioned ranking, 0 per-round scoring cost)
    5) All controls     (equal-PF-budget full-space baseline, toggleable in dashboard)

Run:
    python opf_study.py
    python opf_study.py --scales=1.1,1.2
    python opf_study.py --quick
    python opf_study.py --dashboard-only

Outputs:
    - results.json / results_test.json
    - dashboard.html / dashboard_test.html
    - Output/ (or Output_test/):
        - fig_*.pdf  (300 DPI journal-style figures, non-bold typography)
        - table_*.txt (tab-separated result tables)
        - paper_draft.tex (full elsarticle manuscript draft)
"""
import base64
import contextlib
import copy
import io
import json
import pathlib
import subprocess
import sys
import time
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd
import pandapower as pp
import pandapower.networks as pn
import shap
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import minimize
from scipy.stats import qmc, spearmanr
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore")

# ----------------------------------------------------------------------------
# Run mode & CLI options
# ----------------------------------------------------------------------------
QUICK_TEST = "--quick" in sys.argv
RETRAIN = "--retrain" in sys.argv
OUT_SUFFIX = "_test" if QUICK_TEST else ""

PHYSICS_AWARE = True
AB_COMPARE = True

GNN_HIDDEN, GNN_LAYERS = 64, 6
GNN_EXTRA_STATIC = True
GNN_AUX_NODE = True
GNN_AUX_WEIGHT = 1.0
GNN_VM_WEIGHT = 0.5
GNN_TAP_END_FEATURES = True
GNN_ENSEMBLE = 1
GNN_SEED = 0
LOCAL_RADIUS = 0.15
GLOBAL_RADIUS = dict(P=0.4, V=1.0, T=1.0, Q=0.3)
Q_ACTIVE_MAX = 5
Q_AMP_CAP_GLOBAL = 30.0
Q_AMP_CAP_LOCAL = 10.0
N_AUX = 3
AUX_NAMES = ("voltage", "genQ", "thermal")
AUX_SD_FLOOR = (1e-6, 1e-6, 1e-3)

# Active fine-tuning (only once right after Stage 1 exhausts V/T/Qsh before Stage 2 Pg scoring, if enabled)
FT_AFTER = () if QUICK_TEST else (3,)
FT_NEW = 64
FT_EPOCHS = 25 if QUICK_TEST else 40
FT_LR = 5e-4
FT_REPLAY = 256
FT_NEW_REPEAT = 3
DISPATCH_BAND = 0.012
SHRINK = (1.0, 0.6, 0.35, 0.2, 0.1)
GNN_SKIP = True

# Wholesale market anchoring & rated branches
USE_RATINGS = "--no-ratings" not in sys.argv
RATINGS_PATH = pathlib.Path("ratings_300bus.json")
RATING_MARGIN = 1.3
RATING_FLOOR_MVA = 50.0
RATING_SCALE = 1.0
MARKET_INIT = "--no-market-init" not in sys.argv

# Fast balanced local GNN-SHAP parameters
SHAP_TOP_K = 24 if QUICK_TEST else 36
SHAP_N_EVAL = 12 if QUICK_TEST else 16
SHAP_NSAMPLES = 32 if QUICK_TEST else 36
SHAP_RADIUS = 0.15
SHAP_FILL = "grad"
N_GLOBAL_SHAP_SAMPLES = 128 if QUICK_TEST else 256

# Soft refinement & thermal-aware guard
ACCEPT_GUARD = "--no-accept-guard" not in sys.argv
SOFT_RESCUE = "--no-soft" not in sys.argv
GUARD_MAX_NOVER_FRAC = 0.05
GUARD_MAX_OVSUM_FRAC = 0.05
SOFT_EPS = 2e-4

if QUICK_TEST:
    SCALES = [1.1]
    NS, MAXIT = 256, 12
    STAGE1_ROUNDS = [60, 166]       # Stage 1: 60 -> 226 (all V/T/Qsh, Pg frozen)
    STAGE2_ROUNDS = [15]            # Stage 2: +15 top Pg only if violations remain
    ADAPTIVE_ROUNDS = [60, 60]
    STEP_EXTRA = 60
    GNN_EPOCHS = 70
else:
    SCALES = [1.0, 1.1, 1.2]
    NS, MAXIT = 768, 22
    STAGE1_ROUNDS = [40, 80, 106]   # Stage 1: 40 -> 120 -> 226 (all V/T/Qsh, Pg frozen)
    STAGE2_ROUNDS = [15, 15]        # Stage 2: +15 -> +30 top Pg only if violations remain (53 -> 38 Pg frozen)
    ADAPTIVE_ROUNDS = [25, 25, 25, 25]
    STEP_EXTRA = 25
    GNN_EPOCHS = 280

CKPT_OVERRIDE = None
for _a in sys.argv[1:]:
    if _a.startswith("--ns="):
        NS = int(_a.split("=", 1)[1])
    elif _a.startswith("--maxit="):
        MAXIT = int(_a.split("=", 1)[1])
    elif _a.startswith("--scales="):
        SCALES = [float(x) for x in _a.split("=", 1)[1].split(",") if x.strip()]
    elif _a.startswith("--s1-rounds="):
        STAGE1_ROUNDS = [int(x) for x in _a.split("=", 1)[1].split(",") if x.strip()]
    elif _a.startswith("--s2-rounds="):
        STAGE2_ROUNDS = [int(x) for x in _a.split("=", 1)[1].split(",") if x.strip()]
    elif _a.startswith("--ckpt="):
        CKPT_OVERRIDE = pathlib.Path(_a.split("=", 1)[1])
    elif _a.startswith("--ratings="):
        RATINGS_PATH = pathlib.Path(_a.split("=", 1)[1])

DLOAD_PERT = 0.02
DLOAD_FRAC = 0.5
DELTA_LOAD_NORM = 0.2

if CKPT_OVERRIDE is not None:
    CKPT_PATH = CKPT_OVERRIDE
else:
    _market_rated_ckpt = pathlib.Path("gnn_surrogate_300bus_market_rated.pt")
    if USE_RATINGS and _market_rated_ckpt.exists():
        CKPT_PATH = _market_rated_ckpt
    elif USE_RATINGS:
        CKPT_PATH = pathlib.Path(f"gnn_surrogate_300bus_market_rated{OUT_SUFFIX}.pt")
    else:
        CKPT_PATH = pathlib.Path(f"gnn_surrogate_300bus{OUT_SUFFIX}.pt")

PAPER_TOP_RANK = 16
PAPER_TOP_BEES = 12
GITHUB_REPO_URL = "https://github.com/MohamedAbuella/opf-gnn-shap-market-merit-adaptive-control-300bus"

COL = {
    "exact": "#1f2937",
    "grad": "#2563eb",
    "p_shap": "#0f7b8a",
    "shap": "#0f7b8a",
    "gshap": "#7c3aed",
    "all": "#6b7280",
    "bad": "#b3382c",
}

METHODS = ("exact", "grad", "shap", "gshap")

MODE_META = {
    "exact": ("AC Sensitivity", "exact"),
    "grad": ("GNN-Grad", "grad"),
    "shap": ("GNN-SHAP", "p_shap"),
    "gshap": ("Global GNN-SHAP", "gshap"),
}


def set_journal_style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 9.0,
        "font.weight": "normal",
        "axes.titlesize": 9.8,
        "axes.titleweight": "normal",
        "axes.labelsize": 9.0,
        "axes.labelweight": "normal",
        "figure.titleweight": "normal",
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "legend.fontsize": 7.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "grid.linestyle": "--",
        "grid.linewidth": 0.6,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def _safe_num(val, default):
    try:
        v = float(val)
        return v if np.isfinite(v) else default
    except Exception:
        return default


def _smooth_pos(t):
    """C-infinity smooth non-negative approximation of ReLU(t) = 0.5*(t + sqrt(t^2 + 1e-8))."""
    return 0.5 * (t + torch.sqrt(t * t + 1e-8))


# ============================================================================
# Network Builder & Thermal Ratings
# ============================================================================
def build(scale):
    net = pn.case300()
    if not np.array_equal(net.bus.index.to_numpy(), np.arange(len(net.bus))):
        pp.create_continuous_bus_index(net, start=0)

    net._load_nom = (net.load["p_mw"].to_numpy(float).copy(), net.load["q_mvar"].to_numpy(float).copy())
    net._scale = float(scale)
    net.load[["p_mw", "q_mvar"]] *= scale

    # Bus voltage limits
    n_bus = len(net.bus)
    vmin = np.full(n_bus, 0.94, dtype=float)
    vmax = np.full(n_bus, 1.06, dtype=float)
    if "min_vm_pu" in net.bus.columns:
        v_lo = pd.to_numeric(net.bus["min_vm_pu"], errors="coerce").to_numpy()
        ok = np.isfinite(v_lo) & (v_lo > 0.5) & (v_lo < 1.05)
        vmin[ok] = v_lo[ok]
    if "max_vm_pu" in net.bus.columns:
        v_hi = pd.to_numeric(net.bus["max_vm_pu"], errors="coerce").to_numpy()
        ok = np.isfinite(v_hi) & (v_hi > 0.95) & (v_hi < 1.3)
        vmax[ok] = v_hi[ok]
    bad_v = vmax <= vmin
    vmin[bad_v], vmax[bad_v] = 0.94, 1.06
    net._vmin = vmin
    net._vmax = vmax

    # In-service generators and ext_grid
    in_gen = net.gen.index[net.gen["in_service"].astype(bool)].tolist()
    in_ext = net.ext_grid.index[net.ext_grid["in_service"].astype(bool)].tolist()
    ext_buses = {int(net.ext_grid.at[e, "bus"]): e for e in in_ext}

    bus_gens = {}
    for g in in_gen:
        b = int(net.gen.at[g, "bus"])
        bus_gens.setdefault(b, []).append(g)

    C = []  # (name, kind, target_ref, lo, hi, x0)
    net._v_orig = {}

    # 1. Active power controls (Pg)
    for b in sorted(bus_gens):
        g_list = bus_gens[b]
        multi = len(g_list) > 1
        for seq, g in enumerate(g_list, start=1):
            lo = _safe_num(net.gen.at[g, "min_p_mw"], 0.0)
            hi = _safe_num(net.gen.at[g, "max_p_mw"], _safe_num(net.gen.at[g, "p_mw"], 0.0))
            if hi - lo > 1e-6:
                p0 = float(np.clip(_safe_num(net.gen.at[g, "p_mw"], 0.5 * (lo + hi)), lo, hi))
                nm = f"Pg{b+1}_{seq}" if multi else f"Pg{b+1}"
                C.append((nm, "P", int(g), float(lo), float(hi), p0))

    # 2. Slack bus voltage control (Vs)
    for e in in_ext:
        b = int(net.ext_grid.at[e, "bus"])
        lo, hi = float(vmin[b]), float(vmax[b])
        v_orig = float(np.clip(_safe_num(net.ext_grid.at[e, "vm_pu"], 1.0), lo, hi))
        v0 = float(np.clip(1.0, lo, hi))
        co_gens = bus_gens.get(b, [])
        nm = f"Vg{b+1}"
        net._v_orig[nm] = v_orig
        C.append((nm, "Vs", (int(e), co_gens), lo, hi, v0))

    # 3. PV bus voltage controls (Vg)
    for b in sorted(bus_gens):
        if b in ext_buses:
            continue
        lo, hi = float(vmin[b]), float(vmax[b])
        v_orig = float(np.clip(_safe_num(net.gen.at[bus_gens[b][0], "vm_pu"], 1.0), lo, hi))
        v0 = float(np.clip(1.0, lo, hi))
        nm = f"Vg{b+1}"
        net._v_orig[nm] = v_orig
        C.append((nm, "V", list(bus_gens[b]), lo, hi, v0))

    # 4. Transformer tap controls (T)
    used_names = {c[0] for c in C}
    if len(net.trafo) > 0:
        net.trafo["tap_pos"] = pd.to_numeric(net.trafo["tap_pos"], errors="coerce")
        for t in net.trafo.index[net.trafo["in_service"].astype(bool)]:
            if pd.isna(net.trafo.at[t, "tap_pos"]):
                net.trafo.at[t, "tap_pos"] = 0.0
            if "tap_neutral" not in net.trafo.columns or pd.isna(net.trafo.at[t, "tap_neutral"]):
                net.trafo.at[t, "tap_neutral"] = 0.0
            if "tap_side" not in net.trafo.columns or pd.isna(net.trafo.at[t, "tap_side"]):
                net.trafo.at[t, "tap_side"] = "hv"
            if (
                "tap_step_percent" not in net.trafo.columns
                or pd.isna(net.trafo.at[t, "tap_step_percent"])
                or abs(float(net.trafo.at[t, "tap_step_percent"])) < 1e-6
            ):
                net.trafo.at[t, "tap_step_percent"] = 1.25
            if "tap_changer_type" in net.trafo.columns and pd.isna(net.trafo.at[t, "tap_changer_type"]):
                net.trafo.at[t, "tap_changer_type"] = "Ratio"

            t0 = float(net.trafo.at[t, "tap_pos"])
            step_pct = abs(float(net.trafo.at[t, "tap_step_percent"]))
            max_span_steps = max(2.0, min(8.0, 10.0 / max(step_pct, 0.5)))
            has_tmin = "tap_min" in net.trafo.columns and pd.notna(net.trafo.at[t, "tap_min"])
            has_tmax = "tap_max" in net.trafo.columns and pd.notna(net.trafo.at[t, "tap_max"])
            tmin = _safe_num(net.trafo.at[t, "tap_min"], -max_span_steps) if has_tmin else -max_span_steps
            tmax = _safe_num(net.trafo.at[t, "tap_max"], max_span_steps) if has_tmax else max_span_steps
            if tmax <= tmin:
                tmin, tmax = -max_span_steps, max_span_steps
            tmin = min(tmin, t0 - 2.0)
            tmax = max(tmax, t0 + 2.0)

            hv = int(net.trafo.at[t, "hv_bus"]) + 1
            lv = int(net.trafo.at[t, "lv_bus"]) + 1
            base_nm = f"T{hv}-{lv}"
            nm = base_nm if base_nm not in used_names else f"{base_nm}_{t}"
            used_names.add(nm)
            C.append((nm, "T", int(t), float(tmin), float(tmax), t0))

    # 5. Shunt reactive controls (Qsh)
    in_shunt = net.shunt.index[net.shunt["in_service"].astype(bool)].tolist() if len(net.shunt) > 0 else []
    if len(in_shunt) > 0:
        has_step = "step" in net.shunt.columns
        for s in in_shunt:
            b = int(net.shunt.at[s, "bus"])
            step = _safe_num(net.shunt.at[s, "step"], 1.0) if has_step else 1.0
            q0 = -_safe_num(net.shunt.at[s, "q_mvar"], 0.0) * step
            if has_step:
                net.shunt.at[s, "step"] = 1
            span = max(100.0, 2.0 * abs(q0))
            lo, hi = (0.0, span) if q0 >= 0 else (-span, span)
            base_nm = f"Qsh{b+1}"
            nm = base_nm if base_nm not in used_names else f"{base_nm}_{s}"
            used_names.add(nm)
            C.append((nm, "Q", int(s), float(lo), float(hi), float(np.clip(q0, lo, hi))))
    else:
        gen_bus_set = set(bus_gens.keys()) | set(ext_buses.keys())
        bus_load = net.load.groupby("bus")["p_mw"].sum().to_dict() if len(net.load) > 0 else {}
        cand = [b for b in net.bus.index if b not in gen_bus_set]
        if len(cand) < 4:
            cand = sorted(net.bus.index.tolist(), key=lambda b: -bus_load.get(b, 0.0))[:6]
        else:
            cand = sorted(cand, key=lambda b: -bus_load.get(b, 0.0))[:6]
        for b in cand:
            q_max = float(np.clip(round(max(100.0, 0.15 * bus_load.get(b, 500.0)), -1), 100.0, 300.0))
            s = pp.create_shunt(net, int(b), q_mvar=0.0, p_mw=0.0)
            base_nm = f"Qsh{b+1}"
            nm = base_nm if base_nm not in used_names else f"{base_nm}_{s}"
            used_names.add(nm)
            C.append((nm, "Q", int(s), 0.0, q_max, 0.0))

    net._C = C

    # Cost coefficients
    gen_pos = {idx: pos for pos, idx in enumerate(net.gen.index)}
    ext_pos = {idx: pos for pos, idx in enumerate(net.ext_grid.index)}
    pc = []
    if len(net.poly_cost) > 0:
        for r in net.poly_cost.itertuples():
            et = r.et
            el = int(r.element)
            c2 = _safe_num(r.cp2_eur_per_mw2, 0.0)
            c1 = _safe_num(r.cp1_eur_per_mw, 0.0)
            c0 = _safe_num(r.cp0_eur, 0.0)
            if et == "gen" and el in gen_pos:
                pc.append(("gen", gen_pos[el], c2, c1, c0))
            elif et == "ext_grid" and el in ext_pos:
                pc.append(("ext_grid", ext_pos[el], c2, c1, c0))
    if not pc:
        for pos in range(len(net.gen)):
            pc.append(("gen", pos, 0.01, 20.0, 0.0))
        for pos in range(len(net.ext_grid)):
            pc.append(("ext_grid", pos, 0.01, 20.0, 0.0))
    net._pc = pc

    # Cache generator & ext_grid limits
    net._in_gen_pos = [gen_pos[g] for g in in_gen]
    net._gen_qmin = np.array([_safe_num(net.gen.at[g, "min_q_mvar"], -1e4) for g in in_gen], float)
    net._gen_qmax = np.array([_safe_num(net.gen.at[g, "max_q_mvar"], 1e4) for g in in_gen], float)
    net._in_ext_pos = [ext_pos[e] for e in in_ext]
    net._ext_pmin = np.array([_safe_num(net.ext_grid.at[e, "min_p_mw"], -1e5) for e in in_ext], float)
    net._ext_pmax = np.array([_safe_num(net.ext_grid.at[e, "max_p_mw"], 1e5) for e in in_ext], float)

    # Line & trafo thermal masks
    if len(net.line) > 0 and "max_i_ka" in net.line.columns:
        max_i = pd.to_numeric(net.line["max_i_ka"], errors="coerce").to_numpy()
        fin_l = net.line["in_service"].astype(bool).to_numpy() & np.isfinite(max_i) & (max_i > 0) & (max_i < 1e5)
        if "max_loading_percent" in net.line.columns:
            mlp_l = pd.to_numeric(net.line["max_loading_percent"], errors="coerce").to_numpy()
            if np.isfinite(mlp_l).any():
                fin_l = fin_l & np.isfinite(mlp_l) & (mlp_l > 0)
                net._line_max_ld = np.where(fin_l, mlp_l / 100.0, 1.0)
            else:
                net._line_max_ld = np.ones(len(net.line), dtype=float)
        else:
            net._line_max_ld = np.ones(len(net.line), dtype=float)
        net._fin_line = fin_l
    else:
        net._fin_line = np.zeros(len(net.line), dtype=bool)
        net._line_max_ld = np.zeros(len(net.line), dtype=float)

    if len(net.trafo) > 0 and "sn_mva" in net.trafo.columns and "max_loading_percent" in net.trafo.columns:
        sn = pd.to_numeric(net.trafo["sn_mva"], errors="coerce").to_numpy()
        mlp_t = pd.to_numeric(net.trafo["max_loading_percent"], errors="coerce").to_numpy()
        fin_t = (
            net.trafo["in_service"].astype(bool).to_numpy()
            & np.isfinite(sn)
            & (sn > 0)
            & (sn < 1e6)
            & np.isfinite(mlp_t)
            & (mlp_t > 0)
        )
        net._fin_trafo = fin_t
        net._trafo_max_ld = np.where(fin_t, mlp_t / 100.0, 1.0)
    else:
        net._fin_trafo = np.zeros(len(net.trafo), dtype=bool)
        net._trafo_max_ld = np.zeros(len(net.trafo), dtype=float)

    br_f, br_t = [], []
    if net._fin_line.any():
        br_f.append(net.line["from_bus"].to_numpy(dtype=int)[net._fin_line])
        br_t.append(net.line["to_bus"].to_numpy(dtype=int)[net._fin_line])
    if net._fin_trafo.any():
        br_f.append(net.trafo["hv_bus"].to_numpy(dtype=int)[net._fin_trafo])
        br_t.append(net.trafo["lv_bus"].to_numpy(dtype=int)[net._fin_trafo])
    net._br_from = np.concatenate(br_f) if br_f else np.zeros(0, dtype=int)
    net._br_to = np.concatenate(br_t) if br_t else np.zeros(0, dtype=int)

    all_gen_buses = set(bus_gens.keys()) | set(ext_buses.keys())
    non_gen = np.array([b for b in net.bus.index if b not in all_gen_buses], dtype=int)
    net._lb = non_gen if len(non_gen) >= 4 else net.bus.index.to_numpy(dtype=int)
    net._vb = non_gen if len(non_gen) >= 10 else net.bus.index.to_numpy(dtype=int)
    net._mon_b = net.bus.index.to_numpy(dtype=int)

    return net


def _capacity_mva(net):
    col = lambda t, c, d: t[c].to_numpy(float) if c in t.columns else np.full(len(t), d)
    vn = net.bus.vn_kv.to_numpy(float)[net.line.from_bus.to_numpy(int)]
    cap_l = np.sqrt(3.0) * vn * net.line.max_i_ka.to_numpy(float) * col(net.line, "df", 1.0) * col(net.line, "parallel", 1.0)
    cap_t = net.trafo.sn_mva.to_numpy(float) * col(net.trafo, "df", 1.0) * col(net.trafo, "parallel", 1.0) if len(net.trafo) else np.zeros(0)
    return cap_l, cap_t


def compute_ratings(orig_build, margin=RATING_MARGIN, floor_mva=RATING_FLOOR_MVA, from_scale=RATING_SCALE):
    net = orig_build(from_scale)
    x_init = np.array([c[5] for c in net._C], float)
    x0, _ok, _T0 = calibrate_base(net, x_init)
    _, b = evaluate(net, x0)
    if b["vm"] is None:
        x0 = x_init.copy()
        evaluate(net, x0)
    cap_l, cap_t = _capacity_mva(net)
    ld_l = np.nan_to_num(net.res_line.loading_percent.to_numpy(float)) / 100.0
    ld_t = np.nan_to_num(net.res_trafo.loading_percent.to_numpy(float)) / 100.0 if len(net.trafo) else np.zeros(0)
    lim_l = np.maximum(margin * ld_l, floor_mva / np.maximum(cap_l, 1e-9))
    lim_t = np.maximum(margin * ld_t, floor_mva / np.maximum(cap_t, 1e-9)) if len(net.trafo) else np.zeros(0)
    return dict(
        assumption="assigned ratings = max(margin x nominal-snapshot flow, floor); NOT MATPOWER data (case300 has no ratings)",
        margin=margin, floor_mva=floor_mva, from_scale=from_scale,
        n_lines=len(net.line), n_trafos=len(net.trafo),
        line_limit_frac=[float(v) for v in lim_l],
        trafo_limit_frac=[float(v) for v in lim_t],
        line_rating_mva=[round(float(v), 1) for v in lim_l * cap_l],
        trafo_rating_mva=[round(float(v), 1) for v in lim_t * cap_t],
    )


def make_rated_build(orig_build, ratings):
    ll = np.array(ratings["line_limit_frac"], float)
    lt = np.array(ratings["trafo_limit_frac"], float)

    def rated_build(scale):
        net = orig_build(scale)
        if len(net.line) != len(ll) or len(net.trafo) != len(lt):
            raise RuntimeError("ratings file does not match this network (line/trafo count differs) - delete it to regenerate")
        net._line_max_ld = ll.copy()
        if len(net.trafo):
            net._trafo_max_ld = lt.copy()
        return net

    return rated_build


def load_or_make_ratings(orig_build, path=RATINGS_PATH):
    path = pathlib.Path(path)
    if path.exists():
        r = json.loads(path.read_text(encoding="utf-8"))
        print(f"[ratings] loaded {path} (margin {r['margin']}, floor {r['floor_mva']} MVA, from scale {r['from_scale']})", flush=True)
        return r
    r = compute_ratings(orig_build, RATING_MARGIN, RATING_FLOOR_MVA, RATING_SCALE)
    path.write_text(json.dumps(r, separators=(",", ":")), encoding="utf-8")
    print(f"[ratings] computed margin {r['margin']} x nominal flow (floor {r['floor_mva']} MVA) -> {path}", flush=True)
    return r


def branch_limits_vec(net):
    nl = len(net.line)
    lim = np.full(nl + len(net.trafo), np.inf)
    il = np.where(net._fin_line)[0]
    lim[il] = net._line_max_ld[il]
    if len(net.trafo):
        it = np.where(net._fin_trafo)[0]
        lim[nl + it] = net._trafo_max_ld[it]
    return lim


def thermal_state(net, lim=None):
    if lim is None:
        lim = branch_limits_vec(net)
    ld = np.nan_to_num(np.r_[
        net.res_line.loading_percent.to_numpy(float),
        net.res_trafo.loading_percent.to_numpy(float) if len(net.trafo) else np.zeros(0, float),
    ]) / 100.0
    fin = np.isfinite(lim)
    ov = np.maximum(0.0, ld[fin] - lim[fin])
    ratio = ld[fin] / np.maximum(lim[fin], 1e-9)
    return dict(
        n_over=int((ov > 1e-3).sum()),
        ov_sum=float(ov.sum()),
        worst_pct_over=float(max(0.0, (ratio.max() - 1.0) if ratio.size else 0.0) * 100.0),
    )


def apply(net, x):
    for (nm, k, ref, lo, hi, _), v in zip(net._C, x):
        if k == "P":
            net.gen.at[ref, "p_mw"] = float(v)
        elif k == "Vs":
            e, co_gens = ref
            net.ext_grid.at[e, "vm_pu"] = float(v)
            for g in co_gens:
                net.gen.at[g, "vm_pu"] = float(v)
        elif k == "V":
            for g in ref:
                net.gen.at[g, "vm_pu"] = float(v)
        elif k == "T":
            net.trafo.at[ref, "tap_pos"] = float(v)
        else:
            net.shunt.at[ref, "q_mvar"] = -float(v)


# ----------------------------------------------------------------------------
# Convergence-robust power flow, load-ramp base point, market schedule & sampling
# ----------------------------------------------------------------------------
PF_FALLBACKS = (
    dict(),
    dict(init="results", max_iteration=40),
    dict(init="flat", max_iteration=60),
    dict(algorithm="iwamoto_nr", init="flat", max_iteration=80),
)


def run_pf(net, fast=False):
    for kw in (PF_FALLBACKS[:2] if fast else PF_FALLBACKS):
        if kw.get("init") == "results":
            ref = getattr(net, "_ref_res", None)
            if ref is None:
                continue
            net.res_bus = pd.DataFrame({"vm_pu": ref[0], "va_degree": ref[1]}, index=net.bus.index)
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                pp.runpp(net, numba=False, **kw)
            return True
        except Exception:
            continue
    return False


def balance_pg(u, lo, hi, total):
    span = hi - lo
    f = lambda s: float((lo + np.clip(u + s, 0.0, 1.0) * span).sum()) - total
    a, b = -1.0, 1.0
    if f(a) >= 0:
        return lo + np.clip(u + a, 0.0, 1.0) * span
    if f(b) <= 0:
        return lo + np.clip(u + b, 0.0, 1.0) * span
    for _ in range(50):
        m = 0.5 * (a + b)
        if f(m) > 0:
            b = m
        else:
            a = m
    return lo + np.clip(u + 0.5 * (a + b), 0.0, 1.0) * span


def calibrate_base(net, x_init, ramp_step=0.02, slack_frac=0.21):
    C = net._C
    kind = np.array([c[1] for c in C])
    pg = np.where(kind == "P")[0]
    lo = np.array([c[3] for c in C], float)
    hi = np.array([c[4] for c in C], float)
    P_nom, Q_nom = net._load_nom
    target_scale = float(net._scale)
    slack_pmax = float(np.sum(np.clip(net._ext_pmax, 0.0, 1e5)))
    slack_tgt = slack_frac * slack_pmax
    x = x_init.copy()
    u_ref = (x[pg] - lo[pg]) / np.maximum(hi[pg] - lo[pg], 1e-9)
    T = float(x[pg].sum())
    n_steps = max(int(np.ceil((target_scale - 1.0) / ramp_step)), 0)
    scales = list(np.linspace(1.0, target_scale, n_steps + 1)) if n_steps > 0 else [target_scale]
    net._ref_res = None
    ok = False
    for s in scales:
        net.load["p_mw"] = P_nom * s
        net.load["q_mvar"] = Q_nom * s
        ok = False
        T_try = T
        for _ in range(12):
            x[pg] = balance_pg(u_ref, lo[pg], hi[pg], T_try)
            apply(net, x)
            if not run_pf(net):
                T_try -= 0.01 * float(P_nom.sum()) * 0.5
                continue
            sl = float(net.res_ext_grid.p_mw.to_numpy(dtype=float)[net._in_ext_pos].sum())
            net._ref_res = (net.res_bus.vm_pu.to_numpy(float).copy(), net.res_bus.va_degree.to_numpy(float).copy())
            if abs(sl - slack_tgt) < 0.03 * slack_pmax:
                ok = True
                break
            T_try += (sl - slack_tgt)
        if not ok:
            return x, False, T
        T = T_try
    return x, ok, T


def market_schedule(net, C, Pi, lo, hi):
    """Wholesale-market schedule: merit-order DC-OPF solved with pandapower.rundcopp on a deep copy."""
    info = dict(solver="pandapower.rundcopp (DC-OPF, merit order)", ok=False, reason="")
    t0 = time.time()
    try:
        nd = copy.deepcopy(net)
        pp.rundcopp(nd, verbose=False)
        if not bool(getattr(nd, "OPF_converged", True)):
            info["reason"] = "rundcopp did not converge"
            return None, info
        idx = nd.gen.index
        pg = np.array([float(nd.res_gen.p_mw.iat[idx.get_loc(C[j][2])]) for j in Pi], float)
    except Exception as exc:
        info["reason"] = f"rundcopp failed: {type(exc).__name__}: {str(exc)[:160]}"
        return None, info
    if not np.all(np.isfinite(pg)):
        info["reason"] = "rundcopp returned non-finite dispatch"
        return None, info
    info.update(ok=True, sec=round(time.time() - t0, 2))
    return np.clip(pg, lo[Pi], hi[Pi]), info


def _perturb_target(x_c, u, radius_vec, span, lo, hi, q_idx, q_cap, rng):
    x_t = np.clip(x_c + (2.0 * u - 1.0) * radius_vec * span, lo, hi)
    if len(q_idx):
        x_t[q_idx] = x_c[q_idx]
        k = int(rng.integers(1, Q_ACTIVE_MAX + 1))
        act = rng.choice(q_idx, size=min(k, len(q_idx)), replace=False)
        amp = np.minimum(radius_vec[act] * span[act], q_cap)
        x_t[act] = np.clip(x_c[act] + (2.0 * u[act] - 1.0) * amp, lo[act], hi[act])
    return x_t


def _sample_around(net, x_c, lo, hi, T_c, U, radius_vec, q_cap, rng, is_local, row_scales=None, free_mask=None):
    kind = np.array([c[1] for c in net._C])
    pg = np.where(kind == "P")[0]
    q_idx = np.where(kind == "Q")[0] if free_mask is None else np.where((kind == "Q") & free_mask)[0]
    span = hi - lo
    dT = DISPATCH_BAND * float(net.load.p_mw.sum())
    rows, n_shrunk, n_fail, n_pf = [], 0, 0, 0
    P_nom_l, Q_nom_l = net._load_nom
    base_scale = float(net._scale)
    for ui, u in enumerate(U):
        x_t = _perturb_target(x_c, u, radius_vec, span, lo, hi, q_idx, q_cap, rng)
        if free_mask is not None:
            x_t[~free_mask] = x_c[~free_mask]
        T_i = T_c + rng.uniform(-dT, dT)
        s_i = base_scale if row_scales is None else float(row_scales[ui])
        if row_scales is not None:
            net.load["p_mw"] = P_nom_l * s_i
            net.load["q_mvar"] = Q_nom_l * s_i
            T_i += (s_i - base_scale) * float(P_nom_l.sum())
        got = None
        for f in SHRINK:
            x = x_c + f * (x_t - x_c)
            if free_mask is None:
                x[pg] = balance_pg((x[pg] - lo[pg]) / np.maximum(span[pg], 1e-9), lo[pg], hi[pg], T_i)
            else:
                x[~free_mask] = x_c[~free_mask]
            _, b = evaluate(net, x, fast=True)
            n_pf += 1
            if b["vm"] is not None:
                b["scale"] = s_i
                got = (x, b, is_local)
                n_shrunk += int(f < 1.0)
                break
        if got is None:
            n_fail += 1
        else:
            rows.append(got)
    if row_scales is not None:
        net.load["p_mw"] = P_nom_l * base_scale
        net.load["q_mvar"] = Q_nom_l * base_scale
    return rows, dict(n_shrunk=n_shrunk, n_failed=n_fail, n_pf=n_pf)


def generate_samples(net, x0, lo, hi, T0, n_total, local_radius, rng_seed=0, dscale=0.0, include_stage_regimes=False):
    """Hybrid global + local Sobol samples around x0 (plus optional Stage-1 frozen-Pg / Stage-2 subset-Pg regimes)."""
    kind = np.array([c[1] for c in net._C])
    n = len(kind)
    R_glob = np.array([GLOBAL_RADIUS[{"Vs": "V"}.get(k, k)] for k in kind], float)
    rng = np.random.default_rng(rng_seed)

    if include_stage_regimes:
        n_full = max(16, int(round(0.45 * n_total)))
        n_frz = max(16, int(round(0.30 * n_total)))
        n_sub = max(16, n_total - n_full - n_frz)
    else:
        n_full, n_frz, n_sub = n_total, 0, 0

    n_global = n_full // 2
    n_local = n_full - n_global
    sc0 = float(net._scale)
    mk_scales = (lambda cnt, sd: sc0 + np.random.default_rng(sd).uniform(-dscale, dscale, cnt) * (np.random.default_rng(sd + 1).random(cnt) < DLOAD_FRAC)) if dscale > 0.0 else (lambda cnt, sd: None)

    rows_g, st_g = _sample_around(
        net, x0, lo, hi, T0, qmc.Sobol(n, seed=1 + int(rng_seed)).random(n_global),
        R_glob, Q_AMP_CAP_GLOBAL, rng, False, row_scales=mk_scales(n_global, int(rng_seed) + 7),
    )
    rows_l, st_l = _sample_around(
        net, x0, lo, hi, T0, qmc.Sobol(n, seed=2 + int(rng_seed)).random(n_local),
        np.full(n, float(local_radius)), Q_AMP_CAP_LOCAL, rng, True, row_scales=mk_scales(n_local, int(rng_seed) + 17),
    )
    rows = rows_g + rows_l
    n_shrunk = st_g["n_shrunk"] + st_l["n_shrunk"]
    n_failed = st_g["n_failed"] + st_l["n_failed"]

    if include_stage_regimes and n_frz > 0:
        vtq_mask = (kind != "P")
        pg_idx = np.where(kind == "P")[0]
        vtq_idx = np.where(vtq_mask)[0]
        n_fl = n_frz // 2
        n_fw = n_frz - n_fl
        rf1, sf1 = _sample_around(
            net, x0, lo, hi, T0, qmc.Sobol(n, seed=301 + int(rng_seed)).random(n_fl),
            np.full(n, float(local_radius)), Q_AMP_CAP_LOCAL, rng, True,
            row_scales=mk_scales(n_fl, int(rng_seed) + 27), free_mask=vtq_mask,
        )
        rf2, sf2 = _sample_around(
            net, x0, lo, hi, T0, qmc.Sobol(n, seed=302 + int(rng_seed)).random(n_fw),
            np.full(n, 0.50), Q_AMP_CAP_GLOBAL, rng, False,
            row_scales=mk_scales(n_fw, int(rng_seed) + 37), free_mask=vtq_mask,
        )
        rows.extend(rf1 + rf2)
        n_shrunk += sf1["n_shrunk"] + sf2["n_shrunk"]
        n_failed += sf1["n_failed"] + sf2["n_failed"]

        # Stage-2 subset-Pg samples (55%-85% Pg frozen)
        U_sub = qmc.Sobol(n, seed=501 + int(rng_seed)).random(n_sub)
        sc_sub = mk_scales(n_sub, int(rng_seed) + 47)
        q_idx_all = np.where(kind == "Q")[0]
        span = hi - lo
        P_nom_l, Q_nom_l = net._load_nom
        for ui, u in enumerate(U_sub):
            freeze_frac = float(rng.uniform(0.55, 0.85))
            n_free_pg = max(5, int(round((1.0 - freeze_frac) * len(pg_idx))))
            free_pg = rng.choice(pg_idx, size=min(n_free_pg, len(pg_idx)), replace=False)
            fmask = np.zeros(n, dtype=bool)
            fmask[vtq_idx] = True
            fmask[free_pg] = True
            x_t = _perturb_target(x0, u, np.full(n, 0.22), span, lo, hi, q_idx_all, Q_AMP_CAP_LOCAL, rng)
            x_t[~fmask] = x0[~fmask]
            s_i = sc0 if sc_sub is None else float(sc_sub[ui])
            if sc_sub is not None:
                net.load["p_mw"] = P_nom_l * s_i
                net.load["q_mvar"] = Q_nom_l * s_i
            got = None
            for f in SHRINK:
                x = x0 + f * (x_t - x0)
                x[~fmask] = x0[~fmask]
                _, b = evaluate(net, x, fast=True)
                if b["vm"] is not None:
                    b["scale"] = s_i
                    got = (x, b, True)
                    n_shrunk += int(f < 1.0)
                    break
            if got is None:
                n_failed += 1
            else:
                rows.append(got)
        if sc_sub is not None:
            net.load["p_mw"] = P_nom_l * sc0
            net.load["q_mvar"] = Q_nom_l * sc0

    n_th = sum(1 for r in rows if r[1].get("vio_th", 0) > 0)
    stats = dict(
        n_requested=int(n_total), n_converged=len(rows),
        n_shrunk=n_shrunk, n_failed=n_failed,
        n_global=n_global + (n_frz - n_frz // 2 if include_stage_regimes else 0),
        n_local=n_local + (n_frz // 2 + n_sub if include_stage_regimes else 0),
        n_thermal=n_th,
    )
    return rows, stats


def generate_local_samples(net, x_c, lo, hi, n_new, radius=None, seed=0):
    kind = np.array([c[1] for c in net._C])
    n = len(kind)
    pg = np.where(kind == "P")[0]
    T_c = float(x_c[pg].sum())
    rng = np.random.default_rng(seed)
    U = qmc.Sobol(n, seed=int(seed) + 11).random(int(n_new))
    rad = np.full(n, float(LOCAL_RADIUS if radius is None else radius))
    rows, st = _sample_around(net, x_c, lo, hi, T_c, U, rad, Q_AMP_CAP_LOCAL, rng, True)
    return rows, st


def evaluate(net, x, fast=False):
    apply(net, x)
    if not run_pf(net, fast=fast):
        return 1e12, dict(cost=1e12, vio=999, vm=None)

    vm = net.res_bus.vm_pu.to_numpy(dtype=float)
    mb = net._mon_b
    dv = np.maximum(0.0, net._vmin[mb] - vm[mb]) + np.maximum(0.0, vm[mb] - net._vmax[mb])

    ov_parts, g_branch = [], []
    if net._fin_line.any():
        ld_l = net.res_line.loading_percent.to_numpy(dtype=float)[net._fin_line] / 100.0
        ld_l = np.nan_to_num(ld_l, nan=2.0)
        lim_l = net._line_max_ld[net._fin_line]
        ov_parts.append(np.maximum(0.0, ld_l - lim_l))
        g_branch.append(lim_l - ld_l)
    if net._fin_trafo.any():
        ld_t = net.res_trafo.loading_percent.to_numpy(dtype=float)[net._fin_trafo] / 100.0
        ld_t = np.nan_to_num(ld_t, nan=2.0)
        lim_t = net._trafo_max_ld[net._fin_trafo]
        ov_parts.append(np.maximum(0.0, ld_t - lim_t))
        g_branch.append(lim_t - ld_t)

    ov = np.concatenate(ov_parts) if ov_parts else np.zeros(0, dtype=float)
    g_br = np.concatenate(g_branch) if g_branch else np.zeros(0, dtype=float)

    q_all = net.res_gen.q_mvar.to_numpy(dtype=float)[net._in_gen_pos]
    dq = np.maximum(0.0, net._gen_qmin - q_all) + np.maximum(0.0, q_all - net._gen_qmax)
    q_scale = np.maximum(100.0, net._gen_qmax - net._gen_qmin)

    ps_all = net.res_ext_grid.p_mw.to_numpy(dtype=float)[net._in_ext_pos]
    dp = np.maximum(0.0, net._ext_pmin - ps_all) + np.maximum(0.0, ps_all - net._ext_pmax)
    p_scale = np.maximum(100.0, net._ext_pmax - net._ext_pmin)

    pg_res = net.res_gen.p_mw.to_numpy(dtype=float)
    ps_res = net.res_ext_grid.p_mw.to_numpy(dtype=float)
    cost = 0.0
    for et, pos, a, b_c, c0 in net._pc:
        p = pg_res[pos] if et == "gen" else ps_res[pos]
        cost += a * p * p + b_c * p + c0

    vio = int((dv > 1e-4).sum() + (ov > 1e-3).sum() + (dq > 1e-2).sum() + (dp > 1e-2).sum())
    g = np.r_[
        vm[mb] - net._vmin[mb],
        net._vmax[mb] - vm[mb],
        g_br,
        (q_all - net._gen_qmin) / q_scale,
        (net._gen_qmax - q_all) / q_scale,
        (ps_all - net._ext_pmin) / p_scale,
        (net._ext_pmax - ps_all) / p_scale,
    ]
    vidx = float(dv.sum() + ov.sum() + 0.01 * (dq / q_scale).sum() + 0.01 * (dp / p_scale).sum())
    pen = 1e6 * (dv ** 2).sum() + 2e4 * dv.sum() + 1e3 * (ov ** 2).sum() + 2e3 * ov.sum()
    aux = np.zeros((N_AUX, len(vm)), dtype=np.float32)
    aux[0, mb] = dv
    np.add.at(aux[1], net.gen["bus"].to_numpy(dtype=int)[net._in_gen_pos], dq / q_scale)
    if ov.size and len(net._br_from) == ov.size:
        np.add.at(aux[2], net._br_from, (0.5 * ov).astype(np.float32))
        np.add.at(aux[2], net._br_to, (0.5 * ov).astype(np.float32))
    if dp.size and (dp > 1e-2).any():
        np.add.at(aux[2], net.ext_grid["bus"].to_numpy(dtype=int)[net._in_ext_pos], (dp / p_scale).astype(np.float32))
    vio_th = int((ov > 1e-3).sum() + (dp > 1e-2).sum())
    return float(cost + pen), dict(cost=float(cost), vio=vio, vm=vm, g=g, vidx=vidx, aux=aux, vio_th=vio_th)


def inspect_violations(net, x):
    _, b = evaluate(net, x)
    counts = {"V": 0, "Q": 0, "Branch": 0, "P": 0}
    if b["vm"] is None:
        return [], counts

    items = []
    vm = b["vm"]
    for i in net._mon_b:
        v = float(vm[i])
        vlo, vhi = float(net._vmin[i]), float(net._vmax[i])
        if v - vhi > 1e-4:
            items.append(["V", f"V{int(i)+1}", round(v - vhi, 5), round(v, 4), round(vhi, 4), "pu"])
            counts["V"] += 1
        elif vlo - v > 1e-4:
            items.append(["V", f"V{int(i)+1}", round(v - vlo, 5), round(v, 4), round(vlo, 4), "pu"])
            counts["V"] += 1

    if net._fin_line.any():
        ld_l = net.res_line.loading_percent.to_numpy(dtype=float) / 100.0
        for idx in np.where(net._fin_line)[0]:
            ld = float(np.nan_to_num(ld_l[idx], nan=2.0))
            lim = float(net._line_max_ld[idx])
            if ld - lim > 1e-3:
                fb = int(net.line.iloc[idx]["from_bus"]) + 1
                tb = int(net.line.iloc[idx]["to_bus"]) + 1
                items.append(["Branch", f"L{fb}-{tb}", round((ld - lim) * 100.0, 2), round(ld * 100.0, 2), round(lim * 100.0, 2), "%"])
                counts["Branch"] += 1

    if net._fin_trafo.any():
        ld_t = net.res_trafo.loading_percent.to_numpy(dtype=float) / 100.0
        for idx in np.where(net._fin_trafo)[0]:
            ld = float(np.nan_to_num(ld_t[idx], nan=2.0))
            lim = float(net._trafo_max_ld[idx])
            if ld - lim > 1e-3:
                hv = int(net.trafo.iloc[idx]["hv_bus"]) + 1
                lv = int(net.trafo.iloc[idx]["lv_bus"]) + 1
                items.append(["Branch", f"T{hv}-{lv}", round((ld - lim) * 100.0, 2), round(ld * 100.0, 2), round(lim * 100.0, 2), "%"])
                counts["Branch"] += 1

    q_all = net.res_gen.q_mvar.to_numpy(dtype=float)[net._in_gen_pos]
    gen_buses_in = net.gen["bus"].to_numpy(dtype=int)[net._in_gen_pos]
    bus_q_count = {}
    for b_idx in gen_buses_in:
        bus_q_count[int(b_idx)] = bus_q_count.get(int(b_idx), 0) + 1
    bus_q_seen = {}
    for k_pos, q_val in enumerate(q_all):
        b_idx = int(gen_buses_in[k_pos])
        bus_q_seen[b_idx] = bus_q_seen.get(b_idx, 0) + 1
        q_nm = f"Q{b_idx+1}_{bus_q_seen[b_idx]}" if bus_q_count[b_idx] > 1 else f"Q{b_idx+1}"
        qmin, qmax = float(net._gen_qmin[k_pos]), float(net._gen_qmax[k_pos])
        qv = float(q_val)
        if qv - qmax > 1e-2:
            items.append(["Q", q_nm, round(qv - qmax, 3), round(qv, 2), round(qmax, 2), "Mvar"])
            counts["Q"] += 1
        elif qmin - qv > 1e-2:
            items.append(["Q", q_nm, round(qv - qmin, 3), round(qv, 2), round(qmin, 2), "Mvar"])
            counts["Q"] += 1

    ps_all = net.res_ext_grid.p_mw.to_numpy(dtype=float)[net._in_ext_pos]
    ext_buses_in = net.ext_grid["bus"].to_numpy(dtype=int)[net._in_ext_pos]
    for k_pos, p_val in enumerate(ps_all):
        b_idx = int(ext_buses_in[k_pos])
        pmin, pmax = float(net._ext_pmin[k_pos]), float(net._ext_pmax[k_pos])
        pv = float(p_val)
        if pv - pmax > 1e-2:
            items.append(["P", f"Pext{b_idx+1}", round(pv - pmax, 3), round(pv, 2), round(pmax, 2), "MW"])
            counts["P"] += 1
        elif pmin - pv > 1e-2:
            items.append(["P", f"Pext{b_idx+1}", round(pv - pmin, 3), round(pv, 2), round(pmin, 2), "MW"])
            counts["P"] += 1

    items.sort(key=lambda it: -abs(it[2]))
    return items, counts


def sensitivity(net, x0):
    _, b = evaluate(net, x0)
    vm0 = b["vm"][net._lb]
    low = np.argsort(vm0)[:min(6, len(vm0))]
    viol = np.where((vm0 < net._vmin[net._lb]) | (vm0 > net._vmax[net._lb]))[0]
    tg = viol if len(viol) else low

    M = np.zeros((len(tg), len(x0)), dtype=float)
    cs = np.zeros(len(x0), dtype=float)
    for j, c in enumerate(net._C):
        x = x0.copy()
        step = 0.02 * (c[4] - c[3])
        x[j] = x[j] + step if x[j] + step <= c[4] else x[j] - step
        d = x[j] - x0[j]
        _, r = evaluate(net, x)
        if r["vm"] is not None and d != 0:
            M[:, j] = (r["vm"][net._lb][tg] - vm0[tg]) / d * (c[4] - c[3])
            cs[j] = abs(r["cost"] - b["cost"]) / abs(d) * (c[4] - c[3])
    evaluate(net, x0)
    return [int(net._lb[t]) + 1 for t in tg], M, b, cs


# ============================================================================
# Graph Neural Network Surrogate
# ============================================================================
def _edge_impedances(net):
    base = max(float(net.sn_mva), 1e-9)
    ed = []
    if len(net.line) > 0:
        for r in net.line[net.line["in_service"].astype(bool)].itertuples():
            vn = max(_safe_num(net.bus.at[int(r.from_bus), "vn_kv"], 110.0), 1e-3)
            zb = max(vn ** 2 / base, 1e-9)
            par = max(_safe_num(getattr(r, "parallel", 1), 1.0), 1.0)
            z = np.hypot(_safe_num(r.r_ohm_per_km, 0.0), _safe_num(r.x_ohm_per_km, 0.0)) * _safe_num(r.length_km, 1.0) / par / zb
            ed.append((int(r.from_bus), int(r.to_bus), max(float(z), 1e-6)))
    if len(net.trafo) > 0:
        for r in net.trafo[net.trafo["in_service"].astype(bool)].itertuples():
            sn = max(_safe_num(r.sn_mva, base), 1e-6)
            z = abs(_safe_num(r.vk_percent, 10.0)) / 100.0 * base / sn
            ed.append((int(r.hv_bus), int(r.lv_bus), max(float(z), 1e-6)))
    return ed


def _build_grid_graph(net, physics=True):
    n_bus = len(net.bus)
    n_ctrl = len(net._C)

    edges = _edge_impedances(net)
    A = np.eye(n_bus, dtype=np.float64)
    deg_z = np.zeros(n_bus, dtype=np.float64)
    if physics:
        w_raw = np.array([1.0 / e[2] for e in edges], dtype=np.float64)
        w_med = max(float(np.median(w_raw)), 1e-12) if len(w_raw) else 1.0
        for (u, v, z) in edges:
            w = min((1.0 / z) / w_med, 10.0)
            A[u, v] += w
            A[v, u] += w
            deg_z[u] += 1.0 / z
            deg_z[v] += 1.0 / z
    else:
        for (u, v, _z) in edges:
            A[u, v] = 1.0
            A[v, u] = 1.0

    deg = np.sum(A, axis=1)
    d_inv_sqrt = np.where(deg > 0, np.power(deg, -0.5), 0.0)
    A_hat = ((d_inv_sqrt[:, None] * A) * d_inv_sqrt[None, :]).astype(np.float32)
    d_inv = np.where(deg > 0, 1.0 / deg, 0.0)
    A_rw = (d_inv[:, None] * A).astype(np.float32)

    s_net = max(float(getattr(net, "_scale", 1.0)), 1e-9)
    p_bus = np.zeros(n_bus, dtype=np.float32)
    q_bus = np.zeros(n_bus, dtype=np.float32)
    total_load_mw = 0.0
    if len(net.load) > 0:
        for r in net.load[net.load["in_service"].astype(bool)].itertuples():
            b = int(r.bus)
            p_bus[b] += float(r.p_mw) / s_net
            q_bus[b] += float(r.q_mvar) / s_net
            total_load_mw += float(r.p_mw) / s_net
    p_bus /= max(float(np.max(np.abs(p_bus))), 1.0)
    q_bus /= max(float(np.max(np.abs(q_bus))), 1.0)
    p_bus_nom = p_bus.copy()
    q_bus_nom = q_bus.copy()
    total_load_mw_nom = float(total_load_mw)

    shunt_p_mw = 0.0
    if len(net.shunt) > 0:
        shunt_p_mw = float(net.shunt.loc[net.shunt["in_service"].astype(bool), "p_mw"].sum())

    is_gen = np.zeros(n_bus, dtype=np.float32)
    q_min_b = np.zeros(n_bus, dtype=np.float64)
    q_max_b = np.zeros(n_bus, dtype=np.float64)
    p_min_b = np.zeros(n_bus, dtype=np.float64)
    p_max_b = np.zeros(n_bus, dtype=np.float64)
    if len(net.gen) > 0:
        for r in net.gen[net.gen["in_service"].astype(bool)].itertuples():
            b = int(r.bus)
            is_gen[b] = 1.0
            q_min_b[b] += _safe_num(r.min_q_mvar, 0.0)
            q_max_b[b] += _safe_num(r.max_q_mvar, 0.0)
            p_min_b[b] += _safe_num(r.min_p_mw, 0.0)
            p_max_b[b] += _safe_num(r.max_p_mw, 0.0)
    is_slack = np.zeros(n_bus, dtype=np.float32)
    if len(net.ext_grid) > 0:
        for r in net.ext_grid[net.ext_grid["in_service"].astype(bool)].itertuples():
            b = int(r.bus)
            is_slack[b] = 1.0
            q_min_b[b] += _safe_num(r.min_q_mvar, 0.0)
            q_max_b[b] += _safe_num(r.max_q_mvar, 0.0)
            p_max_b[b] += min(_safe_num(r.max_p_mw, 0.0), 1000.0)

    gen_idx_to_ctrl = {int(ref): j for j, (_, kind, ref, _, _, _) in enumerate(net._C) if kind == "P"}
    pg_c2_arr = np.zeros(n_ctrl, dtype=np.float64)
    pg_c1_arr = np.zeros(n_ctrl, dtype=np.float64)
    pg_c0_sum = 0.0
    fixed_gen_cost = 0.0
    slack_c2, slack_c1, slack_c0 = 0.0, 0.0, 0.0
    c1_b = np.zeros(n_bus, dtype=np.float64)
    c2_b = np.zeros(n_bus, dtype=np.float64)
    for et, pos, c2, c1, c0 in net._pc:
        if et == "gen":
            g_id = net.gen.index[pos]
            b = int(net.gen.at[g_id, "bus"])
            c1_b[b] += c1
            c2_b[b] += c2
            if int(g_id) in gen_idx_to_ctrl:
                j = gen_idx_to_ctrl[int(g_id)]
                pg_c2_arr[j] += c2
                pg_c1_arr[j] += c1
                pg_c0_sum += c0
            else:
                p_fix = float(net.gen.at[g_id, "p_mw"]) if bool(net.gen.at[g_id, "in_service"]) else 0.0
                fixed_gen_cost += c2 * p_fix * p_fix + c1 * p_fix + c0
        elif et == "ext_grid":
            e_id = net.ext_grid.index[pos]
            b = int(net.ext_grid.at[e_id, "bus"])
            c1_b[b] += c1
            c2_b[b] += c2
            if bool(net.ext_grid.at[e_id, "in_service"]):
                slack_c2 += c2
                slack_c1 += c1
                slack_c0 += c0

    fixed_pg_sum = sum(
        float(net.gen.iloc[pos]["p_mw"])
        for pos in net._in_gen_pos
        if int(net.gen.index[pos]) not in gen_idx_to_ctrl
    )
    pg_ctrl_idx = np.array([j for j, c in enumerate(net._C) if c[1] == "P"], dtype=np.int64)

    is_shunt_b = np.zeros(n_bus, dtype=np.float32)
    for _, kind, ref, _, _, _ in net._C:
        if kind == "Q":
            is_shunt_b[int(net.shunt.at[ref, "bus"])] = 1.0

    cols = [
        p_bus, q_bus, is_gen, is_slack,
        ((net._vmin - 1.0) / 0.1).astype(np.float32),
        ((net._vmax - 1.0) / 0.1).astype(np.float32),
    ]
    if physics:
        q_scale_b = max(float(np.max(np.abs(np.r_[q_min_b, q_max_b]))) / 3.0, 300.0)
        p_scale_b = max(float(np.max(p_max_b)) / 3.0, 300.0)
        cols += [
            np.clip(q_min_b / q_scale_b, -3.5, 3.5).astype(np.float32),
            np.clip(q_max_b / q_scale_b, -3.5, 3.5).astype(np.float32),
            np.clip(p_max_b / p_scale_b, 0.0, 3.5).astype(np.float32),
            np.clip(p_min_b / p_scale_b, -1.0, 3.5).astype(np.float32),
        ]
        if GNN_EXTRA_STATIC:
            vn = np.maximum(net.bus["vn_kv"].to_numpy(dtype=float), 1e-3)
            qc = np.zeros(n_bus, dtype=np.float64)
            omega = 2.0 * np.pi * _safe_num(getattr(net, "f_hz", 50.0), 50.0)
            if len(net.line) > 0:
                for r in net.line[net.line["in_service"].astype(bool)].itertuples():
                    cap = _safe_num(r.c_nf_per_km, 0.0) * 1e-9 * _safe_num(r.length_km, 1.0) * max(_safe_num(getattr(r, "parallel", 1), 1.0), 1.0)
                    q_line = omega * cap * (vn[int(r.from_bus)] * 1e3) ** 2 / 1e6
                    qc[int(r.from_bus)] += 0.5 * q_line
                    qc[int(r.to_bus)] += 0.5 * q_line
            qc_scale_b = max(float(np.max(qc)) / 3.0, 100.0) if len(qc) else 100.0
            log_vn = (np.log1p(vn) / max(float(np.log1p(vn.max())), 1e-6)).astype(np.float32)
            log_deg_z = (np.log1p(deg_z) / max(float(np.log1p(deg_z).max()), 1.0)).astype(np.float32)

            therm_stress = np.zeros(n_bus, dtype=np.float64)
            if net._fin_line.any():
                for idx in np.where(net._fin_line)[0]:
                    fb = int(net.line.iloc[idx]["from_bus"])
                    tb = int(net.line.iloc[idx]["to_bus"])
                    s_max = max(np.sqrt(3.0) * vn[fb] * float(net.line.iloc[idx]["max_i_ka"]) * float(net._line_max_ld[idx]), 1.0)
                    therm_stress[fb] += 100.0 / s_max
                    therm_stress[tb] += 100.0 / s_max
            if net._fin_trafo.any():
                for idx in np.where(net._fin_trafo)[0]:
                    hv = int(net.trafo.iloc[idx]["hv_bus"])
                    lv = int(net.trafo.iloc[idx]["lv_bus"])
                    s_max = max(float(net.trafo.iloc[idx]["sn_mva"]) * float(net._trafo_max_ld[idx]), 1.0)
                    therm_stress[hv] += 100.0 / s_max
                    therm_stress[lv] += 100.0 / s_max
            th_scale = max(float(np.median(therm_stress[therm_stress > 0])) if (therm_stress > 0).any() else 1.0, 1e-3)
            therm_stress_f = np.clip(therm_stress / th_scale, 0.0, 5.0).astype(np.float32)

            c1_scale = max(float(np.max(np.abs(c1_b))), 1.0)
            c2_scale = max(float(np.max(np.abs(c2_b))), 1e-3)
            cols += [
                log_vn,
                np.clip(qc / qc_scale_b, 0.0, 3.5).astype(np.float32),
                log_deg_z,
                is_shunt_b,
                therm_stress_f,
                np.clip(c1_b / c1_scale, -3.5, 3.5).astype(np.float32),
                np.clip(c2_b / c2_scale, -3.5, 3.5).astype(np.float32),
            ]
    bus_static = np.stack(cols, axis=1)

    M_P = np.zeros((n_ctrl, n_bus), dtype=np.float32)
    M_V = np.zeros((n_ctrl, n_bus), dtype=np.float32)
    M_Q = np.zeros((n_ctrl, n_bus), dtype=np.float32)
    pg_mask = np.zeros(n_ctrl, dtype=np.float32)
    v_mask = np.zeros(n_ctrl, dtype=np.float32)
    q_mask = np.zeros(n_ctrl, dtype=np.float32)
    T_idx, T_hv, T_lv, T_step, T_neu, T_z = [], [], [], [], [], []

    for j, (_, kind, ref, _, _, _) in enumerate(net._C):
        if kind == "P":
            M_P[j, int(net.gen.at[ref, "bus"])] = 1.0
            pg_mask[j] = 1.0
        elif kind == "Vs":
            M_V[j, int(net.ext_grid.at[ref[0], "bus"])] = 1.0
            v_mask[j] = 1.0
        elif kind == "V":
            M_V[j, int(net.gen.at[ref[0], "bus"])] = 1.0
            v_mask[j] = 1.0
        elif kind == "Q":
            M_Q[j, int(net.shunt.at[ref, "bus"])] = 1.0
            q_mask[j] = 1.0
        elif kind == "T":
            T_idx.append(j)
            T_hv.append(int(net.trafo.at[ref, "hv_bus"]))
            T_lv.append(int(net.trafo.at[ref, "lv_bus"]))
            T_step.append(_safe_num(net.trafo.at[ref, "tap_step_percent"], 1.25))
            T_neu.append(_safe_num(net.trafo.at[ref, "tap_neutral"], 0.0))
            sn = max(_safe_num(net.trafo.at[ref, "sn_mva"], float(net.sn_mva)), 1e-6)
            T_z.append(max(abs(_safe_num(net.trafo.at[ref, "vk_percent"], 10.0)) / 100.0 * float(net.sn_mva) / sn, 1e-6))

    M_T_hv = np.zeros((len(T_idx), n_bus), dtype=np.float32)
    M_T_lv = np.zeros((len(T_idx), n_bus), dtype=np.float32)
    for t_pos, (hv, lv) in enumerate(zip(T_hv, T_lv)):
        M_T_hv[t_pos, hv] = 1.0
        M_T_lv[t_pos, lv] = 1.0

    lo = np.array([c[3] for c in net._C], dtype=np.float32)
    hi = np.array([c[4] for c in net._C], dtype=np.float32)
    if T_idx:
        tz_arr = np.array(T_z, dtype=np.float64)
        tz_scale = max(float(np.median(tz_arr)), 0.03)
        t_static = np.clip(
            np.stack([np.array(T_step, dtype=np.float64) / 6.5, tz_arr / tz_scale], axis=1),
            -5.0, 5.0,
        ).astype(np.float32)
    else:
        t_static = np.zeros((0, 2), np.float32)

    p_scale_mw = max(float(np.max(p_max_b)) if len(p_max_b) else 500.0, total_load_mw / 10.0, 300.0)
    n_in_ext = max(len(net._in_ext_pos), 1)
    return dict(
        physics=bool(physics), A_hat=A_hat, A_rw=A_rw, bus_static=bus_static,
        M_P=M_P, M_V=M_V, M_Q=M_Q, pg_mask=pg_mask, v_mask=v_mask, q_mask=q_mask,
        T_idx=np.array(T_idx, dtype=np.int64), M_T_hv=M_T_hv, M_T_lv=M_T_lv,
        T_step=np.array(T_step, dtype=np.float32), T_neu=np.array(T_neu, dtype=np.float32),
        t_static=t_static, lo=lo, hi=hi,
        vmin=net._vmin.astype(np.float32), vmax=net._vmax.astype(np.float32),
        p_scale_mw=float(p_scale_mw), total_load_mw=float(total_load_mw),
        p_bus_nom=p_bus_nom, q_bus_nom=q_bus_nom, total_load_mw_nom=float(total_load_mw_nom),
        shunt_p_mw=float(shunt_p_mw), fixed_pg_sum=float(fixed_pg_sum),
        pg_ctrl_idx=pg_ctrl_idx,
        pg_c2=pg_c2_arr[pg_ctrl_idx].astype(np.float32) if len(pg_ctrl_idx) else np.zeros(0, np.float32),
        pg_c1=pg_c1_arr[pg_ctrl_idx].astype(np.float32) if len(pg_ctrl_idx) else np.zeros(0, np.float32),
        pg_c0_sum=float(pg_c0_sum), fixed_gen_cost=float(fixed_gen_cost),
        slack_c2=float(slack_c2 / (n_in_ext ** 2)),
        slack_c1=float(slack_c1 / n_in_ext),
        slack_c0=float(slack_c0),
    )


class OPFGraphSurrogate(nn.Module):
    """Topology- and physics-aware Graph Neural Network surrogate over the IEEE 300-bus power grid."""

    def __init__(self, gdata, hidden_dim=64, n_layers=6, y_mu=0.0, y_sd=1.0, target_kind="viol"):
        super().__init__()
        self.physics = bool(gdata.get("physics", False))
        self.target_kind = str(target_kind)
        self.has_aux_stats = False
        self.register_buffer("A_hat", torch.tensor(gdata["A_hat"], dtype=torch.float32))
        self.register_buffer("A_rw", torch.tensor(gdata["A_rw"], dtype=torch.float32))
        self.register_buffer("bus_static", torch.tensor(gdata["bus_static"], dtype=torch.float32))
        self.register_buffer("M_P", torch.tensor(gdata["M_P"], dtype=torch.float32))
        self.register_buffer("M_V", torch.tensor(gdata["M_V"], dtype=torch.float32))
        self.register_buffer("M_Q", torch.tensor(gdata["M_Q"], dtype=torch.float32))
        self.register_buffer("pg_mask", torch.tensor(gdata["pg_mask"], dtype=torch.float32))
        self.register_buffer("v_mask", torch.tensor(gdata["v_mask"], dtype=torch.float32))
        self.register_buffer("q_mask", torch.tensor(gdata["q_mask"], dtype=torch.float32))
        self.register_buffer("T_idx", torch.tensor(gdata["T_idx"], dtype=torch.long))
        self.register_buffer("M_T_hv", torch.tensor(gdata["M_T_hv"], dtype=torch.float32))
        self.register_buffer("M_T_lv", torch.tensor(gdata["M_T_lv"], dtype=torch.float32))
        self.register_buffer("lo", torch.tensor(gdata["lo"], dtype=torch.float32))
        self.register_buffer("span", torch.tensor(np.maximum(gdata["hi"] - gdata["lo"], 1e-6), dtype=torch.float32))
        self.register_buffer("y_mu", torch.tensor(float(y_mu), dtype=torch.float32))
        self.register_buffer("y_sd", torch.tensor(float(y_sd), dtype=torch.float32))
        self.register_buffer("vmin", torch.tensor(gdata["vmin"], dtype=torch.float32))
        self.register_buffer("vmax", torch.tensor(gdata["vmax"], dtype=torch.float32))
        self.register_buffer("p_scale_mw", torch.tensor(float(gdata["p_scale_mw"]), dtype=torch.float32))
        self.register_buffer("p_bus_nom", torch.tensor(gdata["p_bus_nom"], dtype=torch.float32))
        self.register_buffer("q_bus_nom", torch.tensor(gdata["q_bus_nom"], dtype=torch.float32))
        self.register_buffer("total_load_mw_nom", torch.tensor(float(gdata["total_load_mw_nom"]), dtype=torch.float32))
        self.register_buffer("shunt_p_mw", torch.tensor(float(gdata["shunt_p_mw"]), dtype=torch.float32))
        self.register_buffer("fixed_pg_sum", torch.tensor(float(gdata["fixed_pg_sum"]), dtype=torch.float32))
        self.register_buffer("z_mu", torch.zeros((1, N_AUX, 1), dtype=torch.float32))
        self.register_buffer("z_sd", torch.ones((1, N_AUX, 1), dtype=torch.float32))

        if self.physics:
            self.register_buffer("T_step", torch.tensor(gdata["T_step"], dtype=torch.float32))
            self.register_buffer("T_neu", torch.tensor(gdata["T_neu"], dtype=torch.float32))
            self.register_buffer("t_static", torch.tensor(gdata["t_static"], dtype=torch.float32))
            self.register_buffer("pg_ctrl_idx", torch.tensor(gdata["pg_ctrl_idx"], dtype=torch.long))
            self.register_buffer("pg_c2", torch.tensor(gdata["pg_c2"], dtype=torch.float32))
            self.register_buffer("pg_c1", torch.tensor(gdata["pg_c1"], dtype=torch.float32))
            self.register_buffer("pg_c0_sum", torch.tensor(float(gdata["pg_c0_sum"]), dtype=torch.float32))
            self.register_buffer("fixed_gen_cost", torch.tensor(float(gdata["fixed_gen_cost"]), dtype=torch.float32))
            self.register_buffer("slack_c2", torch.tensor(float(gdata["slack_c2"]), dtype=torch.float32))
            self.register_buffer("slack_c1", torch.tensor(float(gdata["slack_c1"]), dtype=torch.float32))
            self.register_buffer("slack_c0", torch.tensor(float(gdata["slack_c0"]), dtype=torch.float32))
        n_tap_feat = 1 + ((1 + gdata["t_static"].shape[1]) if self.physics else 0)

        self.tap_end = bool(self.physics and GNN_TAP_END_FEATURES and len(gdata["T_idx"]) > 0)
        in_dim = gdata["bus_static"].shape[1] + 4 + (4 if self.physics else 0) + (2 if self.tap_end else 0) + 1
        self.node_in = nn.Linear(in_dim, hidden_dim)
        self.in_norm = nn.LayerNorm(hidden_dim)

        self.self_lins = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim) for _ in range(n_layers)])
        self.prop_lins = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim) for _ in range(n_layers)])
        self.layer_norms = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(n_layers)])
        if self.physics:
            self.rw_lins = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim) for _ in range(n_layers)])
            self.glob_lins = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim) for _ in range(n_layers)])

        self.has_trafo = len(gdata["T_idx"]) > 0
        if self.has_trafo:
            edge_out_dim = 2 * hidden_dim if self.physics else hidden_dim
            self.edge_mlps = nn.ModuleList([
                nn.Sequential(
                    nn.Linear(2 * hidden_dim + n_tap_feat, hidden_dim),
                    nn.SiLU(),
                    nn.Linear(hidden_dim, edge_out_dim),
                )
                for _ in range(n_layers)
            ])
            self.edge_lins = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim) for _ in range(n_layers)])

        self.node_out = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, hidden_dim // 2))
        self.head = nn.Sequential(nn.Linear(hidden_dim + hidden_dim // 2, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, 1))
        self.aux_head = nn.Sequential(nn.Linear(hidden_dim, hidden_dim // 2), nn.SiLU(), nn.Linear(hidden_dim // 2, N_AUX))
        self.vm_head = nn.Sequential(nn.Linear(hidden_dim, hidden_dim // 2), nn.SiLU(), nn.Linear(hidden_dim // 2, 1))
        self.use_skip = bool(GNN_SKIP and not self.physics)
        if self.use_skip:
            n_ctrl = int(gdata["lo"].shape[0])
            self.skip = nn.Sequential(nn.Linear(2 * n_ctrl, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, 1))

    def set_aux_stats(self, z_mu, z_sd):
        self.z_mu.copy_(torch.tensor(z_mu, dtype=torch.float32))
        self.z_sd.copy_(torch.tensor(z_sd, dtype=torch.float32))
        self.has_aux_stats = True

    def _split(self, x_in):
        n_ctrl = self.lo.shape[0]
        if x_in.shape[1] > n_ctrl:
            return x_in[:, :n_ctrl], x_in[:, n_ctrl:n_ctrl + 1]
        return x_in, torch.ones(x_in.shape[0], 1, dtype=x_in.dtype, device=x_in.device)

    def _known_cost(self, x_in):
        x, scale = self._split(x_in)
        total_load_mw = (self.total_load_mw_nom * scale).squeeze(-1)
        if self.pg_ctrl_idx.numel() > 0:
            p_ctrl = x[:, self.pg_ctrl_idx]
            c_pg = (self.pg_c2 * p_ctrl * p_ctrl + self.pg_c1 * p_ctrl).sum(dim=1) + self.pg_c0_sum
            p_sum = p_ctrl.sum(dim=1)
        else:
            c_pg = torch.zeros(x.shape[0], dtype=x.dtype, device=x.device)
            p_sum = torch.zeros(x.shape[0], dtype=x.dtype, device=x.device)
        p_slack_dc = total_load_mw + self.shunt_p_mw - p_sum - self.fixed_pg_sum
        c_slack_dc = self.slack_c2 * p_slack_dc * p_slack_dc + self.slack_c1 * p_slack_dc + self.slack_c0
        return (c_pg + self.fixed_gen_cost + c_slack_dc).unsqueeze(-1)

    def _encode(self, x_in):
        x, scale = self._split(x_in)
        u = (x - self.lo) / self.span
        p_b = torch.matmul(u, self.M_P)
        v_b = torch.matmul(u, self.M_V)
        q_b = torch.matmul(u, self.M_Q)
        p_load_b = (self.p_bus_nom.unsqueeze(0) * scale).unsqueeze(-1)
        q_load_b = (self.q_bus_nom.unsqueeze(0) * scale).unsqueeze(-1)
        static_b = torch.cat([p_load_b, q_load_b, self.bus_static[:, 2:].unsqueeze(0).expand(x.shape[0], -1, -1)], dim=-1)
        delta_load = scale - 1.0
        total_load_mw = self.total_load_mw_nom * scale
        dl_b = (delta_load / DELTA_LOAD_NORM).unsqueeze(-1).expand(-1, self.A_hat.shape[0], 1)
        feats = [static_b, p_b.unsqueeze(-1), (p_b * p_b).unsqueeze(-1), v_b.unsqueeze(-1), q_b.unsqueeze(-1), dl_b]
        if self.physics:
            p_mw_b = torch.matmul(x * self.pg_mask, self.M_P) / self.p_scale_mw
            v_dev_b = torch.matmul(((x - 1.0) / 0.06) * self.v_mask, self.M_V)
            q_mvar_b = torch.matmul(x * self.q_mask, self.M_Q) / 100.0
            p_imb = (
                (total_load_mw + self.shunt_p_mw - (x * self.pg_mask).sum(dim=1, keepdim=True) - self.fixed_pg_sum)
                / self.p_scale_mw
            ).unsqueeze(-1).expand(-1, self.A_hat.shape[0], 1)
            feats += [p_mw_b.unsqueeze(-1), v_dev_b.unsqueeze(-1), q_mvar_b.unsqueeze(-1), p_imb]
        if self.tap_end:
            dev_t = (x[:, self.T_idx] - self.T_neu) * self.T_step / 100.0 / 0.25
            feats += [torch.matmul(dev_t, self.M_T_hv).unsqueeze(-1), torch.matmul(dev_t, self.M_T_lv).unsqueeze(-1)]
        H0 = torch.cat(feats, dim=-1)
        H = F.silu(self.in_norm(self.node_in(H0)))

        t_u = u[:, self.T_idx].unsqueeze(-1) if self.has_trafo else None
        if self.has_trafo and self.physics:
            dev = ((x[:, self.T_idx] - self.T_neu) * self.T_step / 100.0 / 0.25).unsqueeze(-1)
            t_u = torch.cat([t_u, dev, self.t_static.unsqueeze(0).expand(x.shape[0], -1, -1)], dim=-1)

        for ell in range(len(self.self_lins)):
            Hn = self.layer_norms[ell](H)
            H_prop = torch.einsum("ij,bjd->bid", self.A_hat, Hn)
            upd = self.self_lins[ell](Hn) + self.prop_lins[ell](H_prop)
            if self.physics:
                H_rw = torch.einsum("ij,bjd->bid", self.A_rw, Hn)
                H_glob = Hn.mean(dim=1, keepdim=True)
                upd = upd + self.rw_lins[ell](H_rw) + self.glob_lins[ell](H_glob)
            if self.has_trafo:
                h_hv = torch.einsum("tn,bnd->btd", self.M_T_hv, Hn)
                h_lv = torch.einsum("tn,bnd->btd", self.M_T_lv, Hn)
                e_msg = self.edge_mlps[ell](torch.cat([h_hv, h_lv, t_u], dim=-1))
                if self.physics:
                    e_hv, e_lv = e_msg.chunk(2, dim=-1)
                    H_edge = torch.einsum("tn,btd->bnd", self.M_T_hv, e_hv) + torch.einsum("tn,btd->bnd", self.M_T_lv, e_lv)
                else:
                    H_edge = torch.einsum("tn,btd->bnd", self.M_T_hv + self.M_T_lv, e_msg)
                upd = upd + self.edge_lins[ell](H_edge)
            H = H + F.silu(upd)

        return H

    def _readout(self, H):
        node_sum = self.node_out(H).sum(dim=1)
        node_mean = H.mean(dim=1)
        return self.head(torch.cat([node_sum, node_mean], dim=-1))

    def _skip_out(self, x_in):
        x, _ = self._split(x_in)
        u = (x - self.lo) / self.span
        return self.skip(torch.cat([u, u * u], dim=-1))

    def _forward_core(self, x):
        H = self._encode(x)
        vm_pred = self.vm_head(H).squeeze(-1)
        aux_raw = self.aux_head(H).transpose(1, 2)

        if self.physics and self.target_kind == "viol" and self.has_aux_stats:
            vm_pu = 1.0 + 0.05 * vm_pred
            dv_phys = _smooth_pos(self.vmin.unsqueeze(0) - vm_pu) + _smooth_pos(vm_pu - self.vmax.unsqueeze(0))
            aux_ch0 = ((dv_phys - self.z_mu[0, 0, 0]) / self.z_sd[0, 0, 0]) + aux_raw[:, 0, :]
            aux_pred = torch.cat([aux_ch0.unsqueeze(1), aux_raw[:, 1:, :]], dim=1)
            aux_phys = _smooth_pos(aux_pred * self.z_sd + self.z_mu)
            vidx_est = aux_phys[:, 0, :].sum(dim=1) + aux_phys[:, 2, :].sum(dim=1) + 0.01 * aux_phys[:, 1, :].sum(dim=1)
            log_vidx_norm = (torch.log1p(100.0 * vidx_est).unsqueeze(-1) - self.y_mu) / self.y_sd
            out = log_vidx_norm + self._readout(H)
        elif self.physics and self.target_kind == "cost":
            aux_pred = aux_raw
            c_known = self._known_cost(x)
            out = (c_known - self.y_mu) / self.y_sd + self._readout(H)
        else:
            aux_pred = aux_raw
            out = self._readout(H)
            if self.use_skip:
                out = out + self._skip_out(x)
        return out, aux_pred, vm_pred

    def forward_all(self, x):
        return self._forward_core(x)

    def forward_norm(self, x):
        return self._forward_core(x)[0]

    def forward_both(self, x):
        out, aux_pred, _ = self._forward_core(x)
        return out, aux_pred

    def forward(self, x):
        return self.forward_norm(x) * self.y_sd + self.y_mu


def _aux_stats(Z):
    z_mu = Z.mean(axis=(0, 2), keepdims=True)
    floor = np.array(AUX_SD_FLOOR[:Z.shape[1]], dtype=np.float64).reshape(1, -1, 1)
    z_sd = np.maximum(Z.std(axis=(0, 2), keepdims=True), floor)
    return z_mu, z_sd


def _train_gnn(gdata, Xa, ya, seed=0, epochs=None, batch_size=48, Za=None, Vma=None, target_kind="viol"):
    epochs = GNN_EPOCHS if epochs is None else epochs
    torch.manual_seed(seed)
    np.random.seed(seed)
    y_mu = float(np.mean(ya))
    y_sd = max(float(np.std(ya)), 1e-6)
    ya_norm = ((ya - y_mu) / y_sd).astype(np.float32)

    model = OPFGraphSurrogate(
        gdata, hidden_dim=GNN_HIDDEN, n_layers=GNN_LAYERS, y_mu=y_mu, y_sd=y_sd, target_kind=target_kind
    )
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

    Xa_t = torch.tensor(Xa, dtype=torch.float32)
    ya_t = torch.tensor(ya_norm[:, None], dtype=torch.float32)
    n_train = len(Xa)
    rng = np.random.default_rng(seed)
    use_aux = bool(GNN_AUX_NODE and gdata.get("physics", False) and Za is not None)
    if use_aux:
        z_mu, z_sd = _aux_stats(Za)
        model.set_aux_stats(z_mu, z_sd)
        Za_t = torch.tensor(((Za - z_mu) / z_sd).astype(np.float32))
    use_vm = bool(gdata.get("physics", False) and Vma is not None)
    if use_vm:
        Vma_t = torch.tensor(((Vma - 1.0) / 0.05).astype(np.float32))
    vm_w = GNN_VM_WEIGHT if target_kind == "viol" else 0.05

    model.train()
    for _ in range(epochs):
        perm = rng.permutation(n_train)
        for i in range(0, n_train, batch_size):
            b_idx = perm[i:i + batch_size]
            opt.zero_grad()
            pred_norm, aux_pred, vm_pred = model.forward_all(Xa_t[b_idx])
            loss = F.mse_loss(pred_norm, ya_t[b_idx])
            if use_aux:
                loss = loss + GNN_AUX_WEIGHT * F.mse_loss(aux_pred, Za_t[b_idx])
            if use_vm:
                loss = loss + vm_w * F.mse_loss(vm_pred, Vma_t[b_idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        sched.step()

    model.eval()
    return model


def _finetune_gnn(model, X, y, Z, zs, n_new, seed=0, Vm=None):
    """Continue training `model` (in place) emphasising the last n_new local samples while replaying older samples."""
    model.train()
    y_norm = ((y - float(model.y_mu)) / float(model.y_sd)).astype(np.float32)
    use_aux = bool(GNN_AUX_NODE and Z is not None and zs is not None and getattr(model, "physics", False))
    use_vm = bool(Vm is not None and getattr(model, "physics", False))
    vm_w = GNN_VM_WEIGHT if getattr(model, "target_kind", "viol") == "viol" else 0.05
    Xt = torch.tensor(X, dtype=torch.float32)
    yt = torch.tensor(y_norm[:, None], dtype=torch.float32)
    if use_aux:
        Zt = torch.tensor(((Z - zs[0]) / zs[1]).astype(np.float32))
    if use_vm:
        Vmt = torch.tensor(((Vm - 1.0) / 0.05).astype(np.float32))
    n = len(X)
    new_idx = np.arange(n - n_new, n)
    old_idx = np.arange(n - n_new)
    rng = np.random.default_rng(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=FT_LR, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=FT_EPOCHS, eta_min=1e-5)
    for _ in range(FT_EPOCHS):
        old_pick = rng.choice(old_idx, size=min(FT_REPLAY, len(old_idx)), replace=False) if len(old_idx) else np.zeros(0, dtype=int)
        idx = np.concatenate([np.repeat(new_idx, FT_NEW_REPEAT), old_pick])
        rng.shuffle(idx)
        for i in range(0, len(idx), 48):
            bi = idx[i:i + 48]
            opt.zero_grad()
            pred, aux_pred, vm_pred = model.forward_all(Xt[bi])
            loss = F.mse_loss(pred, yt[bi])
            if use_aux:
                loss = loss + GNN_AUX_WEIGHT * F.mse_loss(aux_pred, Zt[bi])
            if use_vm:
                loss = loss + vm_w * F.mse_loss(vm_pred, Vmt[bi])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        sched.step()
    model.eval()
    return model


class NodeOut(nn.Module):
    """De-standardised node-level violation predictions for a fixed list of (channel, bus) constraints."""

    def __init__(self, model, zs, cons):
        super().__init__()
        self.model = model
        self.register_buffer("mu", torch.tensor(zs[0].reshape(-1), dtype=torch.float32))
        self.register_buffer("sd", torch.tensor(zs[1].reshape(-1), dtype=torch.float32))
        self.ch = torch.tensor([c[0] for c in cons], dtype=torch.long)
        self.bus = torch.tensor([c[1] for c in cons], dtype=torch.long)

    def forward(self, x):
        _, aux = self.model.forward_both(x)
        aux = aux * self.sd.view(1, -1, 1) + self.mu.view(1, -1, 1)
        return aux[:, self.ch, self.bus]


# ============================================================================
# Constraint Scoring, Balanced Fast GNN-SHAP & Submodular Control Selection
# ============================================================================
def violated_constraints(net, x):
    _, b = evaluate(net, x)
    if b["vm"] is None:
        return [], np.zeros(0, dtype=float), int(b["vio"])
    aux = b["aux"]
    cons = [(ch, i) for ch in range(aux.shape[0]) for i in range(aux.shape[1]) if aux[ch, i] > 1e-6]
    return cons, np.array([aux[ch, i] for ch, i in cons], dtype=float), int(b["vio"])


def price_exact(net, lo, hi, x, cons, cand, hn=0.02):
    """Finite-difference sensitivities of node-level violations from the real AC power flow."""
    A = np.zeros((len(cons), len(x)))
    if not cons:
        return A
    aux0 = evaluate(net, x)[1].get("aux")
    for j in cand:
        vals = []
        for sg in (1, -1):
            z = x.copy()
            z[j] = np.clip(x[j] + sg * hn * (hi[j] - lo[j]), lo[j], hi[j])
            r = evaluate(net, z)[1]
            if r.get("aux") is not None:
                vals.append((z[j], r["aux"]))
        if len(vals) == 2 and hi[j] > lo[j]:
            span_u = abs(vals[0][0] - vals[1][0]) / (hi[j] - lo[j])
            if span_u > 1e-12:
                for ci, (ch, i) in enumerate(cons):
                    A[ci, j] = abs(vals[0][1][ch, i] - vals[1][1][ch, i]) / span_u
        elif len(vals) == 1 and aux0 is not None and hi[j] > lo[j]:
            span_u = abs(vals[0][0] - x[j]) / (hi[j] - lo[j])
            if span_u > 1e-12:
                for ci, (ch, i) in enumerate(cons):
                    A[ci, j] = abs(vals[0][1][ch, i] - aux0[ch, i]) / span_u
    evaluate(net, x)
    return A


def _local_points(lo, hi, x, n_pts, radius, rng):
    return np.clip(x + rng.uniform(-radius, radius, size=(n_pts, len(x))) * (hi - lo), lo, hi)


def _add_scale_col(P, scale):
    if scale is None:
        return P
    return np.hstack([P, np.full((P.shape[0], 1), float(scale))])


def price_grad(lo, hi, x, cons, cand, model=None, zs=None, n_local=16, radius=0.05, scale=None):
    """|d node-violation_c / d u_j| from autograd, averaged over points near x (GNN-Grad)."""
    A = np.zeros((len(cons), len(x)))
    if not cons:
        return A
    rng = np.random.default_rng(0)
    pts = np.vstack([x[None, :], _local_points(lo, hi, x, n_local, radius, rng)])
    Xt = torch.tensor(_add_scale_col(pts, scale), dtype=torch.float32, requires_grad=True)
    out = NodeOut(model, zs, cons)(Xt)
    span = torch.tensor(hi - lo, dtype=torch.float32)
    for c in range(len(cons)):
        g = torch.autograd.grad(out[:, c].sum(), Xt, retain_graph=True)[0][:, :len(x)]
        A[c] = (g * span).abs().mean(0).detach().numpy()
    return A


def _shap_values_to_array(sv, n_out):
    if isinstance(sv, (list, tuple)):
        sv = np.stack([np.asarray(s, dtype=float) for s in sv], axis=-1)
    else:
        sv = np.asarray(sv, dtype=float)
    if sv.ndim == 2:
        sv = sv[:, :, None]
    if sv.shape[-1] != n_out and sv.shape[0] == n_out:
        sv = np.transpose(sv, (1, 2, 0))
    return sv


def price_shap(lo, hi, x, cons, cand, model=None, zs=None, n_eval=48, radius=0.15, nsamples=48, scale=None):
    """Full-row local GradientSHAP of the node-level violation outputs (baseline at x)."""
    A = np.zeros((len(cons), len(x)))
    if not cons:
        return A
    rng = np.random.default_rng(0)
    Xe = _local_points(lo, hi, x, n_eval, radius, rng)
    wrap = NodeOut(model, zs, cons)
    bg = _add_scale_col(np.repeat(x[None, :], 8, axis=0), scale)
    expl = shap.GradientExplainer(wrap, torch.tensor(bg, dtype=torch.float32), batch_size=48, local_smoothing=0)
    sv = expl.shap_values(torch.tensor(_add_scale_col(Xe, scale), dtype=torch.float32), nsamples=nsamples, rseed=0)
    sv = _shap_values_to_array(sv, len(cons))[:, :len(x), :]
    disp = np.abs((Xe - x[None, :]) / np.maximum(hi - lo, 1e-9)).mean(0)
    return np.abs(sv).mean(0).T / np.maximum(disp, 1e-6)[None, :]


def balanced_rows(cons, v, k):
    """Select up to k rows balanced evenly across the active constraint channels (voltage, genQ, thermal)."""
    n = len(cons)
    if k is None or k <= 0 or k >= n:
        return np.arange(n)
    ch = np.array([c[0] for c in cons])
    chans = sorted(set(ch.tolist()))
    quota = {c: k // len(chans) for c in chans}
    for c in chans[:k % len(chans)]:
        quota[c] += 1
    chosen = []
    for c in chans:
        idx = np.where(ch == c)[0]
        chosen += list(idx[np.argsort(-v[idx], kind="stable")][:quota[c]])
    if len(chosen) < k:
        rest = np.setdiff1d(np.arange(n), np.array(chosen, dtype=int))
        chosen += list(rest[np.argsort(-v[rest], kind="stable")][:k - len(chosen)])
    return np.array(sorted(int(i) for i in chosen))


def price_shap_fast(lo, hi, x, cons, v, cand, model=None, zs=None, scale=None,
                    top_k=SHAP_TOP_K, n_eval=SHAP_N_EVAL, nsamples=SHAP_NSAMPLES,
                    radius=SHAP_RADIUS, fill=SHAP_FILL):
    """Fast balanced local GradientSHAP across (voltage, genQ, thermal) rows + GNN-Grad fill for remaining rows."""
    t0 = time.time()
    n_ctrl = len(x)
    A = np.zeros((len(cons), n_ctrl))
    v = np.asarray(v, dtype=float)
    sel = balanced_rows(cons, v, top_k)
    scored = np.zeros(len(cons), dtype=bool)
    scored[sel] = True
    if len(cons) > 0 and len(sel) > 0:
        cons_sel = [cons[i] for i in sel]
        rng = np.random.default_rng(0)
        Xe = _local_points(lo, hi, x, n_eval, radius, rng)
        wrap = NodeOut(model, zs, cons_sel)
        bg = _add_scale_col(np.repeat(x[None, :], 8, axis=0), scale)
        expl = shap.GradientExplainer(wrap, torch.tensor(bg, dtype=torch.float32), batch_size=48, local_smoothing=0)
        sv = expl.shap_values(torch.tensor(_add_scale_col(Xe, scale), dtype=torch.float32), nsamples=nsamples, rseed=0)
        sv = _shap_values_to_array(sv, len(cons_sel))[:, :n_ctrl, :]
        disp = np.abs((Xe - x[None, :]) / np.maximum(hi - lo, 1e-9)).mean(0)
        A[sel, :] = np.abs(sv).mean(0).T / np.maximum(disp, 1e-6)[None, :]
    if fill == "grad" and not scored.all():
        rest = np.where(~scored)[0]
        A[rest, :] = price_grad(lo, hi, x, [cons[i] for i in rest], cand, model=model, zs=zs, scale=scale)
    chs = np.array([c[0] for c in cons]) if cons else np.zeros(0, dtype=int)
    info = dict(
        rows_by_channel={AUX_NAMES[c]: int((chs[sel] == c).sum()) for c in range(N_AUX)},
        n_cons_by_channel={AUX_NAMES[c]: int((chs == c).sum()) for c in range(N_AUX)},
        n_cons=int(len(cons)),
        n_scored=int(len(sel)),
        visible_volume_pct=round(100.0 * float(v[sel].sum()) / max(float(v.sum()), 1e-12), 1) if len(v) else 0.0,
        fill=str(fill),
        n_eval=int(n_eval),
        nsamples=int(nsamples),
        top_k=int(top_k),
        sec=round(time.time() - t0, 2),
    )
    return A, info


def score_cost_exact(net, lo, hi, x, cand, hn=0.02):
    s = np.zeros(len(x), dtype=float)
    r0 = evaluate(net, x)[1]
    c0 = r0.get("cost")
    for j in cand:
        vals = []
        for sg in (1, -1):
            z = x.copy()
            z[j] = np.clip(x[j] + sg * hn * (hi[j] - lo[j]), lo[j], hi[j])
            r = evaluate(net, z)[1]
            if r.get("vm") is not None:
                vals.append((z[j], r["cost"]))
        if len(vals) == 2 and hi[j] > lo[j]:
            span_u = abs(vals[0][0] - vals[1][0]) / (hi[j] - lo[j])
            if span_u > 1e-12:
                s[j] = abs(vals[0][1] - vals[1][1]) / span_u
        elif len(vals) == 1 and c0 is not None and hi[j] > lo[j]:
            span_u = abs(vals[0][0] - x[j]) / (hi[j] - lo[j])
            if span_u > 1e-12:
                s[j] = abs(vals[0][1] - c0) / span_u
    evaluate(net, x)
    return s


def score_cost_grad(lo, hi, x, cost_model, n_local=16, radius=0.05, scale=None):
    rng = np.random.default_rng(0)
    pts = np.vstack([x[None, :], _local_points(lo, hi, x, n_local, radius, rng)])
    Xt = torch.tensor(_add_scale_col(pts, scale), dtype=torch.float32, requires_grad=True)
    out = cost_model(Xt).squeeze(-1)
    g = torch.autograd.grad(out.sum(), Xt)[0][:, :len(x)]
    span = torch.tensor(hi - lo, dtype=torch.float32)
    return (g * span).abs().mean(0).detach().numpy()


def score_cost_shap(lo, hi, x, cost_model, n_eval=24, radius=0.15, nsamples=32, scale=None):
    rng = np.random.default_rng(0)
    Xe = _local_points(lo, hi, x, n_eval, radius, rng)
    bg = _add_scale_col(np.repeat(x[None, :], 8, axis=0), scale)
    expl = shap.GradientExplainer(cost_model, torch.tensor(bg, dtype=torch.float32), batch_size=48, local_smoothing=0)
    sv = expl.shap_values(torch.tensor(_add_scale_col(Xe, scale), dtype=torch.float32), nsamples=nsamples, rseed=0)
    sv_arr = np.asarray(sv[0] if isinstance(sv, list) else sv, dtype=float)
    if sv_arr.ndim == 3 and sv_arr.shape[-1] == 1:
        sv_arr = sv_arr[:, :, 0]
    sv_arr = sv_arr[:, :len(x)]
    disp = np.abs((Xe - x[None, :]) / np.maximum(hi - lo, 1e-9)).mean(0)
    return np.abs(sv_arr).mean(0) / np.maximum(disp, 1e-6)


def greedy_cover(A, v, cand, m):
    pick, cur = [], np.zeros(len(v))
    for _ in range(min(m, len(cand))):
        best, best_gain = None, -1.0
        base = np.minimum(v, cur).sum()
        for j in cand:
            if j in pick:
                continue
            g = np.minimum(v, cur + A[:, j]).sum() - base
            if g > best_gain:
                best, best_gain = j, g
        pick.append(best)
        cur = cur + A[:, best]
    return pick


def greedy_cover_stop(A, v, cand, m, eps=1e-9):
    pick, gains, cur = [], [], np.zeros(len(v))
    for _ in range(min(m, len(cand))):
        best, best_gain = None, -1.0
        base = np.minimum(v, cur).sum()
        for j in cand:
            if j in pick:
                continue
            g = np.minimum(v, cur + A[:, j]).sum() - base
            if g > best_gain:
                best, best_gain = j, g
        if best is None or best_gain <= eps:
            break
        pick.append(best)
        gains.append(float(best_gain))
        cur = cur + A[:, best]
    return pick, gains


def select_controls(A, v, cand, m, fill="score", eps=1e-9):
    """Pick up to m controls using greedy submodular coverage, filling remaining slots by standalone score."""
    cand = list(cand)
    target_n = len(cand) if (m is None or int(m) <= 0) else min(int(m), len(cand))
    if fill == "list":
        picks = greedy_cover(A, v, cand, target_n)
        return picks, dict(requested=int(target_n), n_greedy=len(picks), n_filled=0)
    picks, gains = greedy_cover_stop(A, v, cand, target_n, eps)
    n_greedy = len(picks)
    if fill == "score" and len(picks) < target_n:
        rest = [j for j in cand if j not in picks]
        stand = {j: float(np.minimum(v, A[:, j]).sum()) for j in rest}
        for j in sorted(rest, key=lambda j: -stand[j])[:target_n - len(picks)]:
            picks.append(j)
    return picks, dict(requested=int(target_n), n_greedy=n_greedy, n_filled=len(picks) - n_greedy)


# ============================================================================
# Thermal-Aware Step Guard, Bounded Soft Refinement & Two-Stage Adaptive OPF
# ============================================================================
def merit(net, x):
    b = evaluate(net, x)[1]
    if b["vm"] is None:
        return None
    return dict(vio=int(b["vio"]), vidx=float(b["vidx"]))


def accept_step(new, old, th_new=None, th_old=None, eps=1e-9,
                max_nover_frac=GUARD_MAX_NOVER_FRAC, max_ovsum_frac=GUARD_MAX_OVSUM_FRAC):
    if new is None or new["vio"] > old["vio"] or new["vidx"] > old["vidx"] + eps:
        return False
    if th_new is not None and th_old is not None:
        if th_old["n_over"] == 0 and th_new["n_over"] > 0:
            return False
        strict_overall = (new["vio"] < old["vio"]) and (new["vidx"] < old["vidx"] - eps)
        allowed_nover = th_old["n_over"] + (max(1, int(max_nover_frac * th_old["n_over"])) if strict_overall else 0)
        if th_new["n_over"] > allowed_nover:
            return False
        if th_new["ov_sum"] > th_old["ov_sum"] + eps:
            if th_new["n_over"] < th_old["n_over"] and new["vidx"] < old["vidx"] - eps:
                allowed_bump = max(1e-3, 0.20 * float(th_old["ov_sum"]))
            elif strict_overall:
                allowed_bump = max(1e-3, float(max_ovsum_frac) * float(th_old["ov_sum"]))
            else:
                allowed_bump = 0.0
            if th_new["ov_sum"] > th_old["ov_sum"] + allowed_bump:
                return False
    return True


class _SoftBudget(Exception):
    pass


def soft_vtq_solve(net, x_start, idx, cost_scale, maxiter=40,
                   th_old=None, merit_old=None, accept_guard=True, maxfun=0):
    """Bounded L-BFGS-B violation-relief refinement over `idx` (unpicked controls stay frozen at x_start)."""
    idx = np.array(idx, dtype=int)
    if len(idx) == 0:
        return x_start.copy(), 0, 0.0
    lo = np.array([net._C[i][3] for i in idx], float)
    hi = np.array([net._C[i][4] for i in idx], float)
    span = np.maximum(hi - lo, 1e-9)
    eff_maxfun = int(maxfun) if maxfun > 0 else min(1500, max(300, 12 * len(idx)))
    cache, eval_records = {}, []

    def ev(z):
        zc = np.clip(z, 0.0, 1.0)
        key = np.round(zc, 10).tobytes()
        if key not in cache:
            if len(cache) >= eff_maxfun:
                raise _SoftBudget()
            x = x_start.copy()
            x[idx] = lo + zc * span
            b = evaluate(net, x)[1]
            cache[key] = b
            if b["vm"] is not None:
                eval_records.append((zc.copy(), b))
        return cache[key]

    z0 = np.clip((x_start[idx] - lo) / span, 0.0, 1.0)
    b0 = ev(z0)
    if b0["vm"] is None:
        return x_start.copy(), len(cache), 0.0

    vio_ref = int(merit_old["vio"]) if merit_old is not None else int(b0["vio"])
    vidx_ref = float(merit_old["vidx"]) if merit_old is not None else float(b0["vidx"])
    th_n_ref = int(th_old["n_over"]) if th_old is not None else int(b0.get("vio_th", 0))
    th_ov_ref = float(th_old["ov_sum"]) if th_old is not None else float(b0["aux"][2].sum())

    def score_b(b):
        if b["vm"] is None:
            return 1e6
        th_ov = float(b["aux"][2].sum())
        th_excess = max(0.0, th_ov - th_ov_ref)
        quad = float(np.sum(b["aux"][0] ** 2) + np.sum(b["aux"][2] ** 2))
        return float(b["vidx"]) + 4.0 * th_excess + 0.5 * quad + 1e-4 * float(b["cost"]) / cost_scale

    score_seed = score_b(b0)
    obj = lambda z: score_b(ev(z))

    t0 = time.time()
    try:
        opts = dict(maxiter=max(30, int(maxiter)), maxfun=eff_maxfun, ftol=1e-9, gtol=1e-7, eps=SOFT_EPS)
        res = minimize(obj, z0, method="L-BFGS-B", bounds=[(0.0, 1.0)] * len(idx), options=opts)
        if len(cache) < eff_maxfun:
            ev(np.clip(res.x, 0.0, 1.0))
    except _SoftBudget:
        pass

    def _ok(b):
        if b["vm"] is None:
            return False
        vio_b, vidx_b = int(b["vio"]), float(b["vidx"])
        if vio_b > vio_ref or vidx_b > vidx_ref + 1e-9 or score_b(b) > score_seed + 1e-9:
            return False
        if not accept_guard:
            return True
        th_nb = int(b.get("vio_th", th_n_ref))
        th_ovb = float(b["aux"][2].sum())
        if th_n_ref == 0 and th_nb > 0:
            return False
        strict = (vio_b < vio_ref) and (vidx_b < vidx_ref - 1e-9)
        max_n = th_n_ref + (max(1, int(GUARD_MAX_NOVER_FRAC * th_n_ref)) if strict else 0)
        if th_nb > max_n:
            return False
        if th_ovb > th_ov_ref + 1e-9:
            if th_nb < th_n_ref and vidx_b < vidx_ref - 1e-9:
                bump = max(1e-3, 0.20 * th_ov_ref)
            elif strict:
                bump = max(1e-3, float(GUARD_MAX_OVSUM_FRAC) * th_ov_ref)
            else:
                bump = 0.0
            if th_ovb > th_ov_ref + bump:
                return False
        return True

    valid = [(zc, b) for (zc, b) in eval_records if _ok(b)]
    if valid:
        z_best, _ = min(valid, key=lambda item: (score_b(item[1]), float(item[1]["vidx"])))
    else:
        z_best = min(eval_records, key=lambda item: score_b(item[1]))[0] if eval_records else z0

    x_final = x_start.copy()
    x_final[idx] = lo + z_best * span
    return x_final, len(cache), round(time.time() - t0, 1)


def _soft_trigger_reason(r_res, x_cand, x_start, m_cand, m_start, step_ok):
    if int(r_res["vio"]) <= 0:
        return ""
    reasons = []
    if np.max(np.abs(x_cand - x_start)) < 1e-5:
        reasons.append("stalled (<1e-5)")
    if not step_ok:
        reasons.append("guard-blocked")
    if m_cand is None or (m_cand["vio"] >= m_start["vio"] and m_cand["vidx"] > 0.99 * m_start["vidx"]):
        reasons.append("low-progress (<1% vidx)")
    n_vars = max(int(r_res.get("dims", 1)), 1)
    if (int(r_res["status"]) not in (0, 9)) and (int(r_res["nit"]) < 8 or int(r_res["evals"]) < 10 * n_vars):
        if m_cand is None or m_cand["vidx"] > 0.85 * m_start["vidx"]:
            reasons.append(f"early-abort (status={r_res['status']}, nit={r_res['nit']})")
    return ", ".join(reasons)


def adaptive_pricing(
    net, x0, lo, hi, Pi, pool, names, cost_scale, mode,
    s1_rounds, s2_rounds, model=None, zs=None, cost_model=None,
    diagnose=True, state=None, target_rounds=None, x_base=None,
    ft_data=None, scale=1.0, global_viol_share=None, global_cost_share=None,
):
    """Two-Stage Wholesale Market-Preserving Adaptive OPF Selection.

    Stage 1 (V/T/Qsh ONLY, all Pg strictly frozen at market dispatch x0):
        Unlocks V/T/Qsh controls round by round according to `s1_rounds` until vio == 0
        or all V/T/Qsh controls in `pool` are used.
    Stage 2 (Most important Pg ONLY if violations remain after all V/T/Qsh are used):
        Unlocks top-ranked Pg controls according to `s2_rounds`, keeping remaining Pg frozen at x0.

    Phase 2 (when `target_rounds` is provided):
        If the method cleared violations in Stage 1, it refines cost up to Stage-1 round count
        using ONLY remaining V/T/Qsh controls (never unlocking Pg). If it entered Stage 2,
        it advances up to `target_rounds` using cost sensitivity over remaining Pg.
    """
    disp_name, kind_key = MODE_META[mode]
    x_ref = x0 if x_base is None else x_base
    lim_arr = branch_limits_vec(net)
    kinds = np.array([c[1] for c in net._C])

    if state is None:
        x = x0.copy()
        chosen_vtq, chosen_pg = [], []
        cum_sec, cum_pf, cum_sc_pf, cum_sc_sec = 0.0, 0, 0, 0.0
        log, rnd, s1_rnd, s2_rnd, stage = [], 0, 0, 0, 1
        ctx = None
    else:
        x, chosen_vtq, chosen_pg, cum_sec, cum_pf, cum_sc_pf, cum_sc_sec, log, rnd, s1_rnd, s2_rnd, stage, ctx = state

    if ctx is None:
        use_ft = bool(mode != "exact" and ft_data is not None and model is not None and FT_AFTER)
        ctx = dict(
            model=copy.deepcopy(model) if model is not None else None,
            cost_model=copy.deepcopy(cost_model) if cost_model is not None else None,
            use_ft=use_ft,
            X=np.array(ft_data["X"]) if use_ft else None,
            Y=np.array(ft_data["Y"]) if use_ft else None,
            Z=np.array(ft_data["Z"]) if use_ft else None,
            Vm=np.array(ft_data["Vm"]) if (use_ft and ft_data.get("Vm") is not None) else None,
            n_ft=0,
        )

    while True:
        if target_rounds is not None and rnd >= target_rounds:
            break
        cons, v, vio = violated_constraints(net, x)
        if target_rounds is None and vio == 0:
            break

        # Determine active stage and candidate pool
        cand_vtq = [j for j in pool if j not in chosen_vtq]
        if stage == 1 and not cand_vtq:
            # All V/T/Qsh controls exhausted
            if vio == 0:
                # Cleared using ONLY V/T/Qsh -> NEVER unlock Pg for cost refinement
                break
            stage = 2

        if stage == 1:
            cand = cand_vtq
            m = s1_rounds[s1_rnd] if s1_rnd < len(s1_rounds) else min(len(cand), STEP_EXTRA)
        else:
            if vio == 0 and target_rounds is None:
                break
            # In Phase 2, a method that cleared in Stage 1 never touches Pg
            if log and all(rec.get("stage", 1) == 1 for rec, _ in log) and vio == 0:
                break
            cand = [j for j in Pi if j not in chosen_pg]
            if not cand or s2_rnd >= len(s2_rounds):
                break
            m = s2_rounds[s2_rnd]

        m = min(int(m), len(cand))
        if m <= 0:
            break

        # ---- Score candidates (skip redundant scoring when all remaining candidates in stage are unlocked) ----
        t_sc = time.time()
        sp_this, rec_diag, shap_ex, A_log = 0, {}, None, None

        if len(cand) <= m and mode != "shap":
            pick = list(cand)
        elif len(cons) > 0:
            if mode == "exact":
                A_mat = price_exact(net, lo, hi, x, cons, cand)
                sp_this = 2 * len(cand) + 1
                pick, _ = select_controls(A_mat, v, cand, m, fill="score")
            elif mode == "grad":
                A_mat = price_grad(lo, hi, x, cons, cand, model=ctx["model"], zs=zs, scale=scale)
                pick, _ = select_controls(A_mat, v, cand, m, fill="score")
            elif mode == "shap":
                A_mat, shap_ex = price_shap_fast(lo, hi, x, cons, v, cand, model=ctx["model"], zs=zs, scale=scale)
                A_log = A_mat
                if len(cand) <= m:
                    pick = list(cand)
                else:
                    pick, _ = select_controls(A_mat, v, cand, m, fill="score")
            else:  # gshap
                gv = np.asarray(global_viol_share, dtype=float)
                pick = sorted(cand, key=lambda j: -gv[j])[:m]

            if diagnose and mode not in ("exact", "gshap") and len(cand) > m:
                pass
        else:
            # Feasible (vio == 0): cost-sensitivity refinement over remaining controls of the active stage
            if mode == "exact":
                sc_vec = score_cost_exact(net, lo, hi, x, cand)
                sp_this = 2 * len(cand) + 1
            elif mode == "grad":
                sc_vec = score_cost_grad(lo, hi, x, cost_model=ctx["cost_model"], scale=scale)
            elif mode == "shap":
                sc_vec = score_cost_shap(lo, hi, x, cost_model=ctx["cost_model"], scale=scale)
            else:
                sc_vec = np.asarray(global_cost_share if global_cost_share is not None else global_viol_share, dtype=float)
            pick = sorted(cand, key=lambda j: -sc_vec[j])[:m]

        ss_this = round(time.time() - t_sc, 2)
        cum_sc_pf += sp_this
        cum_sc_sec += ss_this
        evaluate(net, x)

        if stage == 1:
            chosen_vtq += pick
            s1_rnd += 1
        else:
            chosen_pg += pick
            s2_rnd += 1

        active_vars = chosen_vtq + chosen_pg
        round_num = rnd + 1
        x_prev = x.copy()
        m_prev = merit(net, x_prev)
        th_prev = thermal_state(net, lim_arr)

        r, vm = solve(
            net, x_prev, active_vars,
            f"{disp_name} r{round_num} (S{stage}: {len(chosen_vtq)} V/T/Q + {len(chosen_pg)} Pg)",
            kind_key, len(active_vars), cost_scale, return_x=True,
        )
        xf = np.array(r["x_final"])
        ev_solve = int(r["evals"])
        sec_solve = float(r["sec"])
        m_cand = merit(net, xf)
        th_cand = thermal_state(net, lim_arr) if m_cand is not None else None
        ev_solve += 1

        step_ok = (not ACCEPT_GUARD) or accept_step(m_cand, m_prev, th_cand, th_prev)
        used_soft, soft_reason = False, ""
        if SOFT_RESCUE and vio > 0:
            soft_reason = _soft_trigger_reason(r, xf, x_prev, m_cand, m_prev, step_ok)
            if soft_reason:
                x_seed = xf if (m_cand is not None and step_ok) else x_prev
                xf_s, ev_s, sec_s = soft_vtq_solve(
                    net, x_seed, active_vars, cost_scale, maxiter=40,
                    th_old=th_prev, merit_old=m_prev, accept_guard=ACCEPT_GUARD,
                )
                ev_solve += ev_s
                sec_solve += sec_s
                m_s = merit(net, xf_s)
                th_s = thermal_state(net, lim_arr) if m_s is not None else None
                ev_solve += 1
                if (not ACCEPT_GUARD) or accept_step(m_s, m_prev, th_s, th_prev):
                    xf, m_cand, th_cand, step_ok, used_soft = xf_s, m_s, th_s, True, True

        if ACCEPT_GUARD and vio > 0 and not step_ok:
            xf = x_prev.copy()

        # Verify unpicked Pg remain strictly frozen at market schedule x0
        unpicked_pg = np.setdiff1d(np.array(Pi, dtype=int), np.array(chosen_pg, dtype=int))
        frozen_ok = bool(np.allclose(xf[unpicked_pg], x0[unpicked_pg], atol=1e-9)) if len(unpicked_pg) else True

        x = xf
        _, b_fin = evaluate(net, x)
        vm = b_fin["vm"]
        vio_items, vio_counts = inspect_violations(net, x)
        th_fin = thermal_state(net, lim_arr)
        pg_arr = np.array(Pi, dtype=int)
        dpg = x[pg_arr] - x_ref[pg_arr]
        dn_all = np.abs(x - x_ref) / np.maximum(hi - lo, 1e-9)
        moved_pg = int((np.abs(dpg) > 0.5).sum())
        moved_vtq = int(((dn_all > 1e-3) & (kinds != "P")).sum())
        shift_mw = round(float(np.abs(dpg).sum()), 1)
        max_shift_mw = round(float(np.abs(dpg).max()) if len(dpg) else 0.0, 1)

        ctrl_deltas = [
            [int(j), round(float(x[j] - x_ref[j]), 5), round(float(x[j] - x_prev[j]), 5), round(float(x[j]), 5)]
            for j in range(len(x))
            if abs(x[j] - x_ref[j]) > 1e-5 or abs(x[j] - x_prev[j]) > 1e-5
        ]
        cum_sec += sec_solve + ss_this
        cum_pf += ev_solve

        rec = dict(
            mode=mode,
            label=r["label"],
            kind=kind_key,
            round=rnd,
            round_num=round_num,
            stage=int(stage),
            phase=("violation_relief" if vio > 0 else "cost_refinement"),
            k=len(active_vars),
            k_voltage_reactive=len(chosen_vtq),
            k_pg=len(chosen_pg),
            pg_frozen=len(Pi) - len(chosen_pg),
            n_pg_total=len(Pi),
            frozen_verified=frozen_ok,
            dims=len(active_vars),
            residual_violated_before=len(cons),
            vio=int(b_fin["vio"]),
            vio_items=vio_items,
            vio_counts=vio_counts,
            th=dict(n_over=th_fin["n_over"], ov_sum=round(th_fin["ov_sum"], 4), worst_pct_over=round(th_fin["worst_pct_over"], 1)),
            ctrl_deltas=ctrl_deltas,
            cost=round(float(b_fin["cost"]), 3),
            moved_pg=moved_pg,
            moved_vtq=moved_vtq,
            shift_mw=shift_mw,
            max_shift_mw=max_shift_mw,
            evals=ev_solve,
            sec=round(sec_solve, 1),
            cum_sec=round(cum_sec, 1),
            cum_power_flows=cum_pf,
            scoring_pfs=int(sp_this),
            scoring_sec=round(ss_this, 1),
            cum_scoring_pfs=int(cum_sc_pf),
            total_pfs=int(cum_pf + cum_sc_pf),
            soft_fallback=used_soft,
            soft_reason=soft_reason,
            trace=r["trace"],
            status=int(r["status"]),
            nit=int(r["nit"]),
            added=[names[j] for j in pick],
            vars=[names[j] for j in active_vars],
            **rec_diag,
        )
        if shap_ex is not None:
            rec["shap_diag"] = shap_ex
        if mode == "shap" and A_log is not None and len(cons) > 0:
            cons_labels = [
                f"V{bus_idx + 1}" if ch == 0 else (f"Q{bus_idx + 1}" if ch == 1 else f"Thermal_B{bus_idx + 1}")
                for ch, bus_idx in cons
            ]
            rec["per_violation_shap"] = dict(
                constraints=cons_labels,
                violation_magnitudes=[round(float(val), 5) for val in v],
                candidate_controls=[names[j] for j in cand],
                shap_matrix=np.round(A_log[:, cand], 5).tolist(),
            )
        log.append((rec, vm))
        soft_tag = " [soft]" if used_soft else ""
        print(
            f"   [{disp_name}] R{round_num} (S{stage}: {len(chosen_vtq)} V/T/Q + {len(chosen_pg)} Pg, {len(Pi)-len(chosen_pg)} Pg frozen){soft_tag} | "
            f"vio {rec['vio']:>3d} (th {th_fin['n_over']:>2d}, V {vio_counts['V']:>2d}, Q {vio_counts['Q']:>2d}) | "
            f"cost {rec['cost']:>9,.1f} | shift {shift_mw:>6.1f} MW | cum {cum_sec:>5.1f}s / {cum_pf} solver + {cum_sc_pf} score PFs",
            flush=True,
        )
        rnd += 1

        # Active fine-tuning once right after Stage 1 finishes if Stage 2 is needed
        will_continue = (rec["vio"] > 0) if target_rounds is None else (round_num < target_rounds)
        if ctx["use_ft"] and round_num in FT_AFTER and will_continue and not [j for j in pool if j not in chosen_vtq]:
            t_ft = time.time()
            rows_ft, st_ft = generate_local_samples(net, x, lo, hi, FT_NEW, seed=1000 + round_num)
            n_new = len(rows_ft)
            if n_new >= 8:
                X_new = np.hstack([np.array([rw[0] for rw in rows_ft]), np.full((n_new, 1), float(scale))])
                Y_new = np.array([[rw[1]["vidx"], rw[1]["cost"]] for rw in rows_ft])
                Z_new = np.array([rw[1]["aux"] for rw in rows_ft], dtype=np.float32)
                ctx["X"] = np.vstack([ctx["X"], X_new])
                ctx["Y"] = np.vstack([ctx["Y"], Y_new])
                ctx["Z"] = np.concatenate([ctx["Z"], Z_new], axis=0)
                if ctx["Vm"] is not None:
                    Vm_new = np.array([rw[1]["vm"] for rw in rows_ft], dtype=np.float32)
                    ctx["Vm"] = np.vstack([ctx["Vm"], Vm_new])
                _finetune_gnn(ctx["model"], ctx["X"], np.log1p(100.0 * ctx["Y"][:, 0]), ctx["Z"], zs, n_new, seed=round_num, Vm=ctx["Vm"])
                _finetune_gnn(ctx["cost_model"], ctx["X"], ctx["Y"][:, 1], None, None, n_new, seed=round_num, Vm=ctx["Vm"])
                ctx["n_ft"] += n_new
            sec_ft = time.time() - t_ft
            cum_sec += sec_ft
            cum_pf += st_ft["n_pf"]
            rec["finetune"] = dict(n_new=n_new, n_pf=st_ft["n_pf"], sec=round(sec_ft, 1), epochs=FT_EPOCHS)
            print(f"      [{disp_name}] fine-tuned after R{round_num}: +{n_new} local samples ({st_ft['n_pf']} PFs), {sec_ft:.1f}s", flush=True)

        if target_rounds is None and rec["vio"] == 0:
            break

    return log, (x, chosen_vtq, chosen_pg, cum_sec, cum_pf, cum_sc_pf, cum_sc_sec, log, rnd, s1_rnd, s2_rnd, stage, ctx)


# ============================================================================
# Unified Surrogate Training / Checkpointing / Global GNN-SHAP
# ============================================================================
def train_unified_surrogates(net, X, Y, Z=None, is_local=None, Vm=None, group=None):
    if len(X) < 10:
        raise RuntimeError(f"Too few converged AC power-flow samples ({len(X)}) to train GNN surrogate.")
    gdata = _build_grid_graph(net, physics=PHYSICS_AWARE)
    targets = {"viol": np.log1p(100.0 * Y[:, 0]), "cost": Y[:, 1]}
    r2, aux_r2, r2_by_scale = {}, {}, {}
    r2_baseline = None
    viol_model, viol_zs, cost_model = None, None, None

    for t, y in targets.items():
        ia, ib = train_test_split(np.arange(len(X)), test_size=0.2, random_state=GNN_SEED)
        Xa, Xb, ya, yb = X[ia], X[ib], y[ia], y[ib]
        Za = Z[ia] if (Z is not None and t == "viol") else None
        Vma = Vm[ia] if Vm is not None else None
        n_ens = max(int(GNN_ENSEMBLE), 1)
        preds_b = []
        for m_i in range(n_ens):
            model = _train_gnn(gdata, Xa, ya, seed=GNN_SEED + m_i, Za=Za, Vma=Vma, target_kind=t)
            if t == "viol" and m_i == 0:
                viol_model = model
                if Za is not None:
                    z_mu, z_sd = _aux_stats(Za)
                    viol_zs = (z_mu, z_sd)
                    with torch.no_grad():
                        _, pa = model.forward_both(torch.tensor(Xb, dtype=torch.float32))
                    aux_pred = pa.numpy() * z_sd + z_mu
                    Z_test = Z[ib]
                    loc_test = is_local[ib] if is_local is not None else np.zeros(len(ib), dtype=bool)
                    for tag_a, m_a in (("all", np.ones(len(ib), bool)), ("local", loc_test)):
                        if m_a.sum() >= 5:
                            for ch, nm in enumerate(AUX_NAMES[:Z.shape[1]]):
                                nodes = np.where(Z[:, ch, :].max(axis=0) > 1e-6)[0]
                                if len(nodes):
                                    aux_r2[f"{nm}_{tag_a}"] = round(
                                        float(r2_score(Z_test[m_a][:, ch, :][:, nodes].ravel(), aux_pred[m_a][:, ch, :][:, nodes].ravel())),
                                        3,
                                    )
            elif t == "cost" and m_i == 0:
                cost_model = model

            with torch.no_grad():
                preds_b.append(model(torch.tensor(Xb, dtype=torch.float32)).squeeze(-1).numpy())
            if QUICK_TEST and AB_COMPARE and PHYSICS_AWARE and t == "viol" and m_i == 0:
                g_base = _build_grid_graph(net, physics=False)
                m_base = _train_gnn(g_base, Xa, ya, seed=GNN_SEED, target_kind="viol")
                with torch.no_grad():
                    pb = m_base(torch.tensor(Xb, dtype=torch.float32)).squeeze(-1).numpy()
                r2_baseline = round(float(r2_score(yb, pb)), 3)
        p_mean = np.mean(preds_b, axis=0)
        r2[t] = round(float(r2_score(yb, p_mean)), 3)
        if group is not None:
            for g_val in np.unique(group):
                m_g = (np.asarray(group)[ib] == g_val)
                if m_g.sum() >= 5:
                    r2_by_scale.setdefault(f"{float(g_val):.4f}", {})[t] = round(float(r2_score(yb[m_g], p_mean[m_g])), 3)
        if r2_baseline is not None and t == "viol":
            print(f"   [A/B] violation R2: physics-aware = {r2[t]}  vs  physics-blind baseline = {r2_baseline}", flush=True)

    return dict(
        viol_model=viol_model, viol_zs=viol_zs, cost_model=cost_model, gdata=gdata,
        r2=r2, aux_r2=aux_r2, r2_baseline=r2_baseline, r2_by_scale=r2_by_scale, n_train=int(len(X)),
    )


def save_unified_surrogates(path, uni, names):
    meta = dict(
        version=1, n_ctrl=len(names), names=list(names), hidden=GNN_HIDDEN, layers=GNN_LAYERS,
        physics=bool(PHYSICS_AWARE), scales=[float(s) for s in SCALES], ns=int(NS), dload_pert=float(DLOAD_PERT),
        quick=bool(QUICK_TEST), n_train=int(uni.get("n_train", 0)),
        r2=uni.get("r2", {}), aux_r2=uni.get("aux_r2", {}), r2_baseline=uni.get("r2_baseline"),
        r2_by_scale=uni.get("r2_by_scale", {}),
        viol_has_aux_stats=bool(uni["viol_model"].has_aux_stats),
        saved_at=time.strftime("%Y-%m-%d %H:%M:%S"),
    )
    torch.save(dict(
        viol_state=uni["viol_model"].state_dict(), cost_state=uni["cost_model"].state_dict(),
        viol_zs=uni["viol_zs"], gdata=uni["gdata"], meta=meta,
    ), str(path))


def load_unified_surrogates(path, names):
    path = pathlib.Path(path)
    if not path.exists():
        return None
    try:
        ck = torch.load(str(path), map_location="cpu", weights_only=False)
        meta, gdata = ck["meta"], ck["gdata"]
        if (int(meta["n_ctrl"]) != len(names) or list(meta["names"]) != list(names)
                or int(meta["hidden"]) != GNN_HIDDEN or int(meta["layers"]) != GNN_LAYERS
                or bool(meta["physics"]) != bool(PHYSICS_AWARE) or "total_load_mw_nom" not in gdata):
            print(f"   [warn] checkpoint {path} does not match the current configuration -> retraining", flush=True)
            return None
        viol_model = OPFGraphSurrogate(gdata, hidden_dim=GNN_HIDDEN, n_layers=GNN_LAYERS, target_kind="viol")
        viol_model.load_state_dict(ck["viol_state"])
        viol_model.has_aux_stats = bool(meta.get("viol_has_aux_stats", ck["viol_zs"] is not None))
        viol_model.eval()
        cost_model = OPFGraphSurrogate(gdata, hidden_dim=GNN_HIDDEN, n_layers=GNN_LAYERS, target_kind="cost")
        cost_model.load_state_dict(ck["cost_state"])
        cost_model.eval()
        return dict(
            viol_model=viol_model, viol_zs=ck["viol_zs"], cost_model=cost_model, gdata=gdata,
            r2=meta.get("r2", {}), aux_r2=meta.get("aux_r2", {}), r2_baseline=meta.get("r2_baseline"),
            r2_by_scale=meta.get("r2_by_scale", {}), n_train=int(meta.get("n_train", 0)), meta=meta,
        )
    except Exception as exc:
        print(f"   [warn] could not load checkpoint {path} ({exc}) -> retraining", flush=True)
        return None


def _global_shap_probe_points(net, x0, lo, hi, n_samples=N_GLOBAL_SHAP_SAMPLES):
    """Generate 50% global + 50% local Sobol control points around x0 for Global GNN-SHAP (0 AC PFs)."""
    C = net._C
    n_ctrl = len(C)
    span = np.maximum(hi - lo, 1e-9)
    R_glob = np.array([GLOBAL_RADIUS[{"Vs": "V"}.get(c[1], c[1])] for c in C], float)
    n_g = max(16, int(n_samples) // 2)
    n_l = max(16, int(n_samples) - n_g)
    U_g = qmc.Sobol(n_ctrl, seed=101).random(n_g)
    U_l = qmc.Sobol(n_ctrl, seed=102).random(n_l)
    X_g = np.clip(x0 + (2.0 * U_g - 1.0) * R_glob * span, lo, hi)
    X_l = np.clip(x0 + (2.0 * U_l - 1.0) * float(LOCAL_RADIUS) * span, lo, hi)
    return np.vstack([X_g, X_l])


def shap_analysis(net, X, Y, names, Z=None, is_local=None, return_viol_model=False, return_models=False, Vm=None,
                  models=None, scale=1.0, train_info=None):
    """Global GNN-SHAP (GradientSHAP) of the unified surrogate pair at ONE load scenario."""
    if models is None:
        raise RuntimeError("shap_analysis needs models=(viol_model, viol_zs, cost_model).")
    viol_model, viol_zs, cost_model = models
    train_info = train_info or {}
    n_ctrl = len(names)
    lo = np.array([c[3] for c in net._C], float)
    hi = np.array([c[4] for c in net._C], float)
    X_in = np.hstack([X, np.full((len(X), 1), float(scale))])
    X_all_t = torch.tensor(X_in, dtype=torch.float32)
    sv, share = {}, {}
    for t, model in (("viol", viol_model), ("cost", cost_model)):
        bg_idx = np.random.default_rng(0).choice(len(X_in), min(64, len(X_in)), replace=False)
        X_bg_t = torch.tensor(X_in[bg_idx], dtype=torch.float32)
        explainer = shap.GradientExplainer(model, X_bg_t, batch_size=64, local_smoothing=0)
        sv_raw = explainer.shap_values(X_all_t, nsamples=64, rseed=GNN_SEED)
        sv_arr = np.asarray(sv_raw[0] if isinstance(sv_raw, list) else sv_raw, dtype=float)
        if sv_arr.ndim == 3 and sv_arr.shape[-1] == 1:
            sv_arr = sv_arr[:, :, 0]
        sv_arr = sv_arr[:, :n_ctrl]
        sv[t] = sv_arr
        a = np.abs(sv_arr).mean(0)
        share[t] = a / max(float(a.sum()), 1e-12) * 100.0

    r2 = dict(train_info.get("r2", {}))
    r2_sc = (train_info.get("r2_by_scale", {}) or {}).get(f"{float(scale):.4f}")
    if r2_sc:
        r2.update(r2_sc)
    r2_baseline = train_info.get("r2_baseline")
    aux_r2 = dict(train_info.get("aux_r2", {}))

    comb = (share["viol"] + share["cost"]) / 2.0
    order_all = np.argsort(-comb)
    pick = np.random.default_rng(0).choice(len(X), min(120, len(X)), replace=False)
    bees = {
        names[j]: np.round(
            np.c_[(X[pick, j] - lo[j]) / np.maximum(hi[j] - lo[j], 1e-9), sv["viol"][pick, j], sv["cost"][pick, j]], 3
        ).tolist()
        for j in order_all
    }
    res_dict = dict(
        imp={
            "viol": np.round(share["viol"], 2).tolist(),
            "cost": np.round(share["cost"], 2).tolist(),
            "comb": np.round(comb, 2).tolist(),
        },
        r2=r2, aux_r2=aux_r2,
        **({"r2_baseline": {"viol": r2_baseline}} if r2_baseline is not None else {}),
        bees=bees,
    )
    if return_models:
        return res_dict, comb, (viol_model, viol_zs, cost_model)
    if return_viol_model:
        return res_dict, comb, (viol_model, viol_zs)
    return res_dict, comb


# ============================================================================
# SLSQP Solvers
# ============================================================================
def solve(net, x0, idx, label, kind, k, cost_scale, return_x=False):
    idx = np.array(idx, dtype=int)
    lo = np.array([net._C[i][3] for i in idx], float)
    hi = np.array([net._C[i][4] for i in idx], float)
    span = np.maximum(hi - lo, 1e-9)
    cache, trace = {}, []

    def ev(z):
        key = np.round(z, 10).tobytes()
        if key not in cache:
            x = x0.copy()
            x[idx] = lo + np.clip(z, 0.0, 1.0) * span
            cache[key] = evaluate(net, x)[1]
        return cache[key]

    b0 = evaluate(net, x0)[1]
    ng = len(b0["g"]) if "g" in b0 else (
        2 * len(net._mon_b) + int(net._fin_line.sum()) + int(net._fin_trafo.sum())
        + 2 * len(net._in_gen_pos) + 2 * len(net._in_ext_pos)
    )
    f = lambda z: ev(z)["cost"] / cost_scale
    g = lambda z: ev(z).get("g", -np.ones(ng))
    cb = lambda z: trace.append(round(float(ev(z).get("vidx", 9.0)), 5))

    t0 = time.time()
    z0 = np.clip((x0[idx] - lo) / span, 0.0, 1.0)
    trace.append(round(float(ev(z0).get("vidx", 9.0)), 5))
    res = minimize(
        f, z0, method="SLSQP", bounds=[(0.0, 1.0)] * len(idx),
        constraints=[{"type": "ineq", "fun": g}],
        options=dict(maxiter=MAXIT, ftol=1e-7, eps=1e-3),
        callback=cb,
    )
    b = ev(np.clip(res.x, 0.0, 1.0))
    out_dict = dict(
        label=label, kind=kind, k=k, dims=len(idx),
        vars=[net._C[i][0] for i in idx],
        cost=round(float(b["cost"]), 3),
        vio=int(b["vio"]),
        evals=len(cache),
        sec=round(time.time() - t0, 1),
        trace=trace,
        status=int(res.status),
        nit=int(res.nit),
    )
    if return_x:
        x_final = x0.copy()
        x_final[idx] = lo + np.clip(res.x, 0.0, 1.0) * span
        out_dict["x_final"] = x_final.tolist()
    return out_dict, b["vm"]


class _BudgetReached(Exception):
    def __init__(self, z, b_res, it, pfs, sec):
        super().__init__("PF budget reached")
        self.z = z
        self.b_res = b_res
        self.it = it
        self.pfs = pfs
        self.sec = sec


def solve_equal_pf_budget(net, x0, idx, label, kind, k, cost_scale, maxiter, max_pfs):
    idx = np.array(idx, dtype=int)
    lo = np.array([net._C[i][3] for i in idx], float)
    hi = np.array([net._C[i][4] for i in idx], float)
    span = np.maximum(hi - lo, 1e-9)
    cache, trace = {}, []
    t0 = time.time()
    first_clear = None

    def ev(z):
        key = np.round(z, 10).tobytes()
        if key not in cache:
            x = x0.copy()
            x[idx] = lo + np.clip(z, 0.0, 1.0) * span
            cache[key] = evaluate(net, x)[1]
        return cache[key]

    b0 = evaluate(net, x0)[1]
    ng = len(b0["g"]) if "g" in b0 else (
        2 * len(net._mon_b) + int(net._fin_line.sum()) + int(net._fin_trafo.sum())
        + 2 * len(net._in_gen_pos) + 2 * len(net._in_ext_pos)
    )
    f = lambda z: ev(z)["cost"] / cost_scale
    g = lambda z: ev(z).get("g", -np.ones(ng))

    def cb(z):
        nonlocal first_clear
        b_cur = ev(z)
        trace.append(round(float(b_cur.get("vidx", 9.0)), 5))
        it = len(trace) - 1
        el = round(time.time() - t0, 1)
        if first_clear is None and b_cur["vio"] == 0:
            first_clear = dict(iter=it, pfs=len(cache), sec=el, cost=round(float(b_cur["cost"]), 3))
            print(f"      [first vio=0] iter={it} | PFs={len(cache)} | time={el}s | cost={b_cur['cost']:.1f}", flush=True)
        if len(cache) >= max_pfs:
            raise _BudgetReached(np.clip(z, 0.0, 1.0), b_cur, it, len(cache), el)

    z0 = np.clip((x0[idx] - lo) / span, 0.0, 1.0)
    try:
        cb(z0)
        res = minimize(
            f, z0, method="SLSQP", bounds=[(0.0, 1.0)] * len(idx),
            constraints=[{"type": "ineq", "fun": g}],
            options=dict(maxiter=maxiter, ftol=1e-7, eps=1e-3),
            callback=cb,
        )
        z_best = np.clip(res.x, 0.0, 1.0)
        b_final = ev(z_best)
        status, nit, evals, sec = int(res.status), int(res.nit), len(cache), round(time.time() - t0, 1)
    except _BudgetReached as br:
        z_best, b_final, nit, evals, sec = br.z, br.b_res, br.it, br.pfs, br.sec
        status = 0 if b_final["vio"] == 0 else 9

    x_final = x0.copy()
    x_final[idx] = lo + z_best * span
    out_dict = dict(
        label=label, kind=kind, k=k, dims=len(idx),
        vars=[net._C[i][0] for i in idx],
        cost=round(float(b_final["cost"]), 3),
        vio=int(b_final["vio"]),
        evals=evals, sec=sec, cum_sec=sec, cum_power_flows=evals,
        trace=trace, status=status, nit=nit, first_clear=first_clear,
        x_final=x_final.tolist(),
    )
    return out_dict, b_final["vm"]


def reference_opf(scale):
    try:
        net = build(scale)
        if USE_RATINGS and RATINGS_PATH.exists():
            r = json.loads(RATINGS_PATH.read_text(encoding="utf-8"))
            net._line_max_ld = np.array(r["line_limit_frac"], float)
            if len(net.trafo):
                net._trafo_max_ld = np.array(r["trafo_limit_frac"], float)
        net.line["max_loading_percent"] = net._line_max_ld * 100.0
        if len(net.trafo):
            net.trafo["max_loading_percent"] = net._trafo_max_ld * 100.0
        net.gen["controllable"] = True
        pp.runopp(net, numba=False)
        return round(float(net.res_cost), 3)
    except Exception:
        return None


# ============================================================================
# Figures, Tables, Methodology Diagram & Paper Draft
# ============================================================================
def _tag_load(s):
    return f"{int(round(s['load_mw']))}MW"


def _load_label(s):
    return f"Load level {s['scale']}× ({s['load_mw']:,.1f} MW)"


def _fmt_cost(x, _pos=None):
    if abs(x) >= 1e5:
        return f"{x/1e3:.0f}k"
    return f"{x:,.0f}"


def _first_clear_rec(logs):
    return next((r for r in logs if r["vio"] == 0), None)


def _join_and(items):
    items = [str(x) for x in items]
    if len(items) <= 1:
        return "".join(items)
    if len(items) == 2:
        return f"{items[0]} and {items[1]}"
    return ", ".join(items[:-1]) + f", and {items[-1]}"


def build_methodology_tex(scales, n_buses=300, n_controls=294, n_pg=68):
    scales_tex = _join_and(f"${sc}\\times$" for sc in scales)
    s1_str = ", ".join(str(x) for x in STAGE1_ROUNDS)
    s2_str = ", ".join(str(x) for x in STAGE2_ROUNDS)
    tex = r"""\documentclass[tikz,border=5mm]{standalone}
\usepackage{amsmath}
\usepackage{amssymb}
\usepackage{tikz}
\usetikzlibrary{positioning, shapes.geometric, shadows, arrows.meta, backgrounds, fit}

\begin{document}

\begin{tikzpicture}[
    base/.style={
        draw=gray!50, thick, rectangle, rounded corners=3pt, align=center, inner sep=7pt,
        font=\sffamily\footnotesize, drop shadow={opacity=0.08, shadow xshift=1.5pt, shadow yshift=-1.5pt}
    },
    headerNode/.style={
        base, draw=blue!70!black, fill=blue!15, text=blue!40!black, font=\sffamily\bfseries\small, inner sep=8pt
    },
    dataNode/.style={base, draw=teal!60!black, fill=teal!10, text=black},
    gnnNode/.style={base, draw=orange!70!black, fill=orange!10, text=black},
    methodBox/.style={minimum width=4.3cm},
    exactNode/.style={base, draw=gray!75!black, fill=gray!12, text=black},
    gradNode/.style={base, draw=blue!65!black, fill=blue!10, text=black},
    shapNode/.style={base, draw=cyan!65!black, fill=cyan!10, text=black},
    gshapNode/.style={base, draw=violet!70!black, fill=violet!10, text=black},
    solveNode/.style={base, draw=green!70!black, fill=green!18, text=black},
    protocolNode/.style={base, draw=purple!70!black, fill=purple!10, text=black},
    container/.style={draw=gray!30, dashed, thick, rounded corners=6pt, fill=gray!2},
    connector/.style={draw=black!60, -{Latex[scale=1.0]}, thick, rounded corners=4pt},
    feedback/.style={draw=green!55!black, -{Latex[scale=0.95]}, thick, dashed, rounded corners=4pt}
]

\node[headerNode] (h1) {Phase 1: Rated Grid, Wholesale Merit-Order Dispatch (\texttt{rundcopp}) \& Multi-Load Sampling};

\node[dataNode, below=0.8cm of h1] (sobol_samp) {
    \textbf{Market-Anchored Start \& Hybrid Sobol Sampling} \\
    Merit-order DC-OPF $x_0$ + Stage-1/Stage-2 frozen-$P_g$ \\
    $\Delta\text{Load} \in [-0.02, +0.02]$ (shrink \& retry)
};

\node[dataNode, left=0.7cm of sobol_samp.west, anchor=east] (grid_setup) {
    \textbf{Rated IEEE __N_BUSES__-Bus Grid} \\
    Base loads: __SCALES_TEX__ \\
    __N_CTRL__ controls: $__N_PG__\,P_g$ (market) + $226\,\{V_g, T, Q_{\text{sh}}\}$
};

\node[dataNode, right=0.7cm of sobol_samp.east, anchor=west] (ac_pf) {
    \textbf{Multi-Load AC-PF Dataset} \\
    Newton--Raphson (\texttt{pandapower}) \\
    Logs $[x, s]$, cost $C$, $v_{\text{idx}}$, $V_m$, \& $Z_{\text{aux}}$
};

\node[headerNode, below=0.85cm of sobol_samp] (h2) {Phase 2: Unified Load-Aware Physics-Informed GNN Surrogate (Trained Once)};

\node[gnnNode, below=0.8cm of h2] (gnn_arch) {
    \textbf{Unified Physics-Aware GNN Backbone} \\
    __GNN_LAYERS__ message-passing layers ($d = __GNN_HIDDEN__$) over \\
    $1/|z_{ij}|$-weighted graph, RW, \& trafo edges
};

\node[gnnNode, left=0.7cm of gnn_arch.west, anchor=east] (graph_feats) {
    \textbf{Dynamic Load \& Physical Encoding} \\
    Scaled bus loads $(P_d(s), Q_d(s))$, $\Delta\text{Load} = s - 1$, \\
    log-kV, $Q_c$, thermal stress, bounds, \& tap dev
};

\node[gnnNode, right=0.7cm of gnn_arch.east, anchor=west] (dual_heads) {
    \textbf{Dual Physics-Residual Heads \& Checkpoint} \\
    Cost $\hat{C}$ (known $P_g$/slack + loss) \& $\hat{v}_{\text{idx}}$ \\
    Node aux $\hat{V}_m, \Delta V, \Delta Q, \text{th}$ $\rightarrow$ \texttt{.pt} checkpoint
};

\node[headerNode, below=0.85cm of gnn_arch] (h3) {Phase 3: Two-Stage Market-Preserving Control Selection \& Equal-Budget OPF};

\node[gradNode, methodBox, below=0.85cm of h3.south, anchor=north east, xshift=-0.275cm] (m_grad) {
    \textbf{2. GNN-Grad} \\
    Autograd $|\partial \hat{v}_c / \partial u_j|$ \\
    (0 scoring AC-PFs)
};

\node[exactNode, methodBox, left=0.55cm of m_grad.west, anchor=east] (m_exact) {
    \textbf{1. AC Sensitivity} \\
    Finite-diff AC-PFs \\
    (exact baseline)
};

\node[shapNode, methodBox, right=0.55cm of m_grad.east, anchor=west] (m_shap) {
    \textbf{3. GNN-SHAP (Local)} \\
    Balanced GradientSHAP \\
    + Grad fill (0 AC-PFs)
};

\node[gshapNode, methodBox, right=0.55cm of m_shap.east, anchor=west] (m_gshap) {
    \textbf{4. Global GNN-SHAP} \\
    Global Sobol SHAP \\
    ranking (0 AC-PFs)
};

\coordinate (methods_mid) at (h3 |- m_grad.south);
\node[solveNode, below=0.85cm of methods_mid] (select_slsqp) {
    \textbf{Two-Stage Market-Preserving Selection + Warm-Started SLSQP / Soft Rescue} \\
    \textbf{Stage 1 ($P_g$ frozen at market $x_0$):} unlocks $\{V_g, T, Q_{\text{sh}}\}$ across rounds [__S1__] until $v=0$ or all $226$ used \\
    \textbf{Stage 2 (only if $v>0$ after Stage 1):} unlocks top-ranked $P_g$ across rounds [__S2__], freezing remaining $P_g$
};

\node[protocolNode, below=0.75cm of select_slsqp] (equal_proto) {
    \textbf{Equal-Round Comparison \& Toggleable Full-Space Baseline (\texttt{All controls})} \\
    Compares violation relief, thermal overload relief, $P_g$ frozen count, MW shift, cost (\$/h), \& PFs
};

\begin{scope}[on background layer]
    \node[container, fit=(h1) (grid_setup) (sobol_samp) (ac_pf)] (box1) {};
    \node[container, fit=(h2) (graph_feats) (gnn_arch) (dual_heads)] (box2) {};
    \node[container, fit=(h3) (m_exact) (m_grad) (m_shap) (m_gshap) (select_slsqp) (equal_proto)] (box3) {};
\end{scope}

\draw[connector] (h1.south) -- (sobol_samp.north);
\draw[connector] (h1.south) -- ++(0,-0.32) -| (grid_setup.north);
\draw[connector] (h1.south) -- ++(0,-0.32) -| (ac_pf.north);
\draw[connector] (grid_setup.east) -- (sobol_samp.west);
\draw[connector] (sobol_samp.east) -- (ac_pf.west);

\draw[connector] (ac_pf.south) -- ++(0,-0.42) -| (h2.north);
\draw[connector] (sobol_samp.south) -- (h2.north);

\draw[connector] (h2.south) -- (gnn_arch.north);
\draw[connector] (h2.south) -- ++(0,-0.32) -| (graph_feats.north);
\draw[connector] (h2.south) -- ++(0,-0.32) -| (dual_heads.north);
\draw[connector] (graph_feats.east) -- (gnn_arch.west);
\draw[connector] (gnn_arch.east) -- (dual_heads.west);

\draw[connector] (dual_heads.south) -- ++(0,-0.42) -| (h3.north);
\draw[connector] (gnn_arch.south) -- (h3.north);

\draw[connector] (h3.south) -- ++(0,-0.35) -| (m_exact.north);
\draw[connector] (h3.south) -- ++(0,-0.35) -| (m_grad.north);
\draw[connector] (h3.south) -- ++(0,-0.35) -| (m_shap.north);
\draw[connector] (h3.south) -- ++(0,-0.35) -| (m_gshap.north);

\draw[connector] (m_exact.south) -- ++(0,-0.42) -| (select_slsqp.north);
\draw[connector] (m_grad.south) -- ++(0,-0.42) -| (select_slsqp.north);
\draw[connector] (m_shap.south) -- ++(0,-0.42) -| (select_slsqp.north);
\draw[connector] (m_gshap.south) -- ++(0,-0.42) -| (select_slsqp.north);

\draw[feedback] (select_slsqp.west) -- ++(-0.40,0) |- ([yshift=-0.25cm,xshift=-1.2cm]m_exact.south) node[pos=0.25, left, font=\sffamily\scriptsize, align=center, text=green!45!black] {Warm-start $x$\\next round} -- ([xshift=-1.2cm]m_exact.south);
\draw[connector] (select_slsqp.south) -- (equal_proto.north);

\end{tikzpicture}
\end{document}
"""
    return (
        tex.replace("__SCALES_TEX__", scales_tex)
        .replace("__N_BUSES__", str(n_buses))
        .replace("__N_CTRL__", str(n_controls))
        .replace("__N_PG__", str(n_pg))
        .replace("__GNN_LAYERS__", str(GNN_LAYERS))
        .replace("__GNN_HIDDEN__", str(GNN_HIDDEN))
        .replace("__S1__", s1_str)
        .replace("__S2__", s2_str)
    )


def export_methodology_diagram(out_dir, scales, n_buses=300, n_controls=294, n_pg=68):
    tex_path = out_dir / "fig_methodology_diagram.tex"
    pdf_path = out_dir / "fig_methodology_diagram.pdf"
    tex_path.write_text(build_methodology_tex(scales, n_buses=n_buses, n_controls=n_controls, n_pg=n_pg), encoding="utf-8")
    pdf_b64 = ""
    try:
        res = subprocess.run(
            ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", tex_path.name],
            cwd=str(out_dir), stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=30, check=False,
        )
        if res.returncode == 0 and pdf_path.exists():
            pdf_b64 = base64.b64encode(pdf_path.read_bytes()).decode("ascii")
        for ext in (".aux", ".log"):
            aux_f = out_dir / f"fig_methodology_diagram{ext}"
            if aux_f.exists():
                aux_f.unlink()
    except Exception:
        pass
    return pdf_b64


def export_figures_and_tables(out, out_dir):
    set_journal_style()
    cmap_bees = LinearSegmentedColormap.from_list(
        "shap_bluered", [(43 / 255, 108 / 255, 176 / 255), (217 / 255, 72 / 255, 15 / 255)]
    )
    rng_jit = np.random.default_rng(42)
    short_mode = {"exact": "AC Sens", "grad": "Grad", "shap": "L-SHAP", "gshap": "G-SHAP"}

    for s in out["scenarios"]:
        tag = _tag_load(s)
        ld_lbl = _load_label(s)
        vis_all = s["runs"]
        n_vtq_total = int(s["n_vg"] + s["n_t"] + s["n_q"])

        # 1. Voltage profile
        fig, ax = plt.subplots(figsize=(7.0, 3.6))
        buses = s["volt"]["buses"]
        x_pos = np.arange(len(buses))
        ax.plot(x_pos, s["volt"]["start"], color=COL["bad"], lw=1.4, marker="o", ms=2.4, label="Start point (market x0)")
        ax.plot(x_pos, s["volt"]["best"], color=COL["p_shap"], lw=1.6, marker="s", ms=2.4, label=f"Best ({s['volt']['label']})")
        vmin_lim = s["volt"].get("vmin", 0.94)
        vmax_lim = s["volt"].get("vmax", 1.06)
        ax.axhline(vmin_lim, color="#6b7280", ls="--", lw=1.0, label=f"Limits ({vmin_lim:.2f} / {vmax_lim:.2f} pu)")
        ax.axhline(vmax_lim, color="#6b7280", ls="--", lw=1.0)
        step_tick = max(1, len(buses) // 16)
        tick_idx = np.arange(0, len(buses), step_tick)
        ax.set_xticks(tick_idx)
        ax.set_xticklabels([str(buses[i]) for i in tick_idx], fontsize=7.5)
        ax.set_xlabel("Bus index")
        ax.set_ylabel("Voltage magnitude |V| (pu)")
        ax.set_title(f"Bus voltage profile — {ld_lbl}")
        ax.legend(frameon=False, loc="best", ncol=3)
        fig.tight_layout()
        fig.savefig(out_dir / f"fig_voltage_profile_{tag}.pdf", dpi=300, bbox_inches="tight")
        plt.close(fig)

        # 2. GNN-SHAP importance bar charts
        tgn = {"comb": "Combined (security + cost)", "viol": "Violation index", "cost": "Generation cost"}
        for tg in ("comb", "viol", "cost"):
            vals = np.array(s["imp"][tg])
            n_show = min(PAPER_TOP_RANK, len(vals))
            order = np.argsort(-vals)[:n_show]
            labels_top = [s["names"][i] for i in order][::-1]
            vals_top = vals[order][::-1]
            cum_pct = float(vals[order].sum())
            colors_top = [COL["shap"] if (len(order) - 1 - r) < 8 else "#94a3b8" for r in range(len(order))]

            fig, ax = plt.subplots(figsize=(5.6, 4.3))
            bars = ax.barh(np.arange(len(labels_top)), vals_top, color=colors_top, edgecolor="none", height=0.72)
            ax.set_yticks(np.arange(len(labels_top)))
            ax.set_yticklabels(labels_top, fontsize=8.0)
            ax.set_xlabel("Share of total |GNN-SHAP| (%)")
            ax.set_title(
                f"Mean |GNN-SHAP| share — {tgn[tg]}\n"
                f"Top {n_show} of {len(s['names'])} controls ({cum_pct:.1f}% total) | {ld_lbl}\n"
                f"(GNN R²: viol={s['r2']['viol']}, cost={s['r2']['cost']})"
            )
            xmax = max(vals_top) * 1.18 if len(vals_top) else 1.0
            ax.set_xlim(0, xmax)
            for bar, v in zip(bars, vals_top):
                ax.text(v + xmax * 0.012, bar.get_y() + bar.get_height() / 2, f"{v:.1f}%", va="center", fontsize=7.2)
            fig.tight_layout()
            fig.savefig(out_dir / f"fig_gnn_shap_importance_{tg}_{tag}.pdf", dpi=300, bbox_inches="tight")
            plt.close(fig)

        # 3. GNN-SHAP beeswarm summary plots
        bk_all = list(s["bees"].keys())
        bk = bk_all[:min(PAPER_TOP_BEES, len(bk_all))]
        for t_idx, t_key, xlabel in (
            (1, "viol", "GNN-SHAP value (log violation index)"),
            (2, "cost", "GNN-SHAP value (generation cost, $/h)"),
        ):
            t_title = "Violation index" if t_key == "viol" else "Generation cost"
            fig, ax = plt.subplots(figsize=(6.2, 4.4))
            ax.axvline(0.0, color="#6b7280", ls="--", lw=0.9, zorder=1)
            sc_p = None
            for r, nm in enumerate(bk):
                pts = np.array(s["bees"][nm], dtype=float)
                y_base = len(bk) - 1 - r
                jitter = rng_jit.uniform(-0.26, 0.26, size=len(pts))
                sc_p = ax.scatter(
                    pts[:, t_idx], y_base + jitter, c=pts[:, 0], cmap=cmap_bees,
                    vmin=0.0, vmax=1.0, s=14, alpha=0.82, edgecolors="none", zorder=3,
                )
            ax.set_yticks(np.arange(len(bk)))
            ax.set_yticklabels(bk[::-1], fontsize=8.2)
            ax.set_xlabel(xlabel)
            if t_key == "cost":
                ax.xaxis.set_major_formatter(FuncFormatter(_fmt_cost))
            ax.set_title(f"GNN-SHAP summary (top {len(bk)}) — {t_title}\n{ld_lbl}")
            if sc_p is not None:
                cbar = fig.colorbar(sc_p, ax=ax, pad=0.02, aspect=28)
                cbar.set_ticks([0.0, 1.0])
                cbar.set_ticklabels(["Low", "High"])
                cbar.set_label("Normalized control setting", fontsize=8.2)
            fig.tight_layout()
            fig.savefig(out_dir / f"fig_gnn_shap_summary_{t_key}_{tag}.pdf", dpi=300, bbox_inches="tight")
            plt.close(fig)

        # 4. Cost by round across the 4 methods + All controls
        max_r = max((len(s["adaptive_pricing"].get(m, [])) for m in METHODS), default=0)
        ordered_bars = []
        for r_idx in range(max_r):
            for mode in METHODS:
                logs_m = s["adaptive_pricing"].get(mode, [])
                if r_idx < len(logs_m):
                    ordered_bars.append((f"{short_mode[mode]} r{r_idx+1}", logs_m[r_idx]))
        all_r = next((r for r in vis_all if r["kind"] == "all"), None)
        if all_r:
            ordered_bars.append(("All ctrl", all_r))

        fig, ax = plt.subplots(figsize=(7.6, 4.1))
        x_b = np.arange(len(ordered_bars))
        bar_cols = [COL["bad"] if rec["vio"] > 0 else COL.get(rec["kind"], COL["all"]) for _, rec in ordered_bars]
        costs = [rec["cost"] for _, rec in ordered_bars]
        bars = ax.bar(x_b, costs, color=bar_cols, width=0.68)
        for bar, (_, rec) in zip(bars, ordered_bars):
            if rec["vio"] > 0:
                bar.set_hatch("///")
                bar.set_edgecolor("#7f1d1d")
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{rec['vio']}v",
                        ha="center", va="bottom", fontsize=6.6, color=COL["bad"])
        if s.get("ref"):
            ax.axhline(s["ref"], color="#111827", ls="--", lw=1.1, label=f"Reference AC-OPF ({s['ref']:,.0f} $/h)")
            ax.legend(frameon=False, loc="best")
        ax.set_xticks(x_b)
        ax.set_xticklabels([lbl for lbl, _ in ordered_bars], rotation=40, ha="right", fontsize=7.0)
        ax.set_ylabel("Generation cost ($/h)")
        ax.yaxis.set_major_formatter(FuncFormatter(_fmt_cost))
        if costs:
            ymin_c, ymax_c = min(costs) * 0.96, max(costs) * 1.05
            if ymax_c > ymin_c:
                ax.set_ylim(ymin_c, ymax_c)
        ax.set_title(f"OPF generation cost across Two-Stage rounds — {ld_lbl}")
        fig.tight_layout()
        fig.savefig(out_dir / f"fig_cost_by_set_{tag}.pdf", dpi=300, bbox_inches="tight")
        plt.close(fig)

        # 5. Violation relief trajectory across Stage 1 (V/T/Qsh, Pg frozen) and Stage 2 (+Top Pg)
        fig, ax = plt.subplots(figsize=(7.0, 3.9))
        for mode in METHODS:
            logs = s["adaptive_pricing"].get(mode, [])
            if not logs:
                continue
            disp_name, kind_key = MODE_META[mode]
            xs_k = [0] + [rec["k_voltage_reactive"] + rec.get("k_pg", 0) for rec in logs]
            ys_v = [s["start"]["vio"]] + [rec["vio"] for rec in logs]
            ax.plot(xs_k, ys_v, marker="o", ms=5.0, lw=1.8, color=COL[kind_key], label=disp_name)
        ax.axvline(n_vtq_total, color="#64748b", ls="--", lw=1.1)
        ymax_v = max(s["start"]["vio"], 1) * 1.08
        ax.text(n_vtq_total * 0.98, ymax_v * 0.93, "Stage 1: V/T/Qsh\n(Pg frozen)", ha="right", va="top", fontsize=7.5, color="#475569")
        ax.text(n_vtq_total + 3, ymax_v * 0.93, "Stage 2:\n+Top Pg", ha="left", va="top", fontsize=7.5, color="#475569")
        ax.axhline(0, color="#16a34a", ls=":", lw=1.0)
        ax.set_ylim(-ymax_v * 0.04, ymax_v)
        ax.set_xlabel("Total selected controls k (V/T/Qsh first, then top Pg)")
        ax.set_ylabel("Remaining AC violations")
        ax.set_title(f"Two-Stage Market-Preserving violation relief — {ld_lbl}")
        ax.legend(frameon=False, loc="lower left")
        fig.tight_layout()
        fig.savefig(out_dir / f"fig_violation_relief_{tag}.pdf", dpi=300, bbox_inches="tight")
        plt.close(fig)

        # 6. Effort comparison
        fig, ax = plt.subplots(figsize=(7.0, 3.9))
        x_m = np.arange(len(METHODS))
        w_m = 0.34
        pfs_s1, pfs_fin, sec_s1, sec_fin = [], [], [], []
        for mode in METHODS:
            logs = s["adaptive_pricing"].get(mode, [])
            s1_last = next((r for r in reversed(logs) if r.get("stage", 1) == 1), logs[0] if logs else None)
            fin = logs[-1] if logs else None
            pfs_s1.append(s1_last["total_pfs"] if s1_last else 0)
            sec_s1.append(s1_last["cum_sec"] if s1_last else 0.0)
            pfs_fin.append(fin["total_pfs"] if fin else 0)
            sec_fin.append(fin["cum_sec"] if fin else 0.0)
        b1 = ax.bar(x_m - w_m / 2, pfs_s1, width=w_m, color="#94a3b8", label="End of Stage 1 (Pg frozen)")
        b2 = ax.bar(x_m + w_m / 2, pfs_fin, width=w_m, color=[COL[MODE_META[m][1]] for m in METHODS], label="Final round (incl. scoring)")
        for bar, sc_val in zip(b1, sec_s1):
            h_v = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h_v, f"{int(h_v):,}\n({sc_val}s)", ha="center", va="bottom", fontsize=7.0)
        for bar, sc_val in zip(b2, sec_fin):
            h_v = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h_v, f"{int(h_v):,}\n({sc_val}s)", ha="center", va="bottom", fontsize=7.0)
        ax.set_xticks(x_m)
        ax.set_xticklabels([MODE_META[m][0] for m in METHODS])
        ax.set_ylabel("Cumulative AC power flows (solver + scoring)")
        ymax_pf = max(pfs_s1 + pfs_fin + [100]) * 1.24
        ax.set_ylim(0, ymax_pf)
        ax.set_title(f"Cumulative AC-PF effort (Stage 1 vs Final) — {ld_lbl}")
        ax.legend(frameon=False, loc="best")
        fig.tight_layout()
        fig.savefig(out_dir / f"fig_effort_comparison_{tag}.pdf", dpi=300, bbox_inches="tight")
        plt.close(fig)

        # 7. Tabular logs
        lines_ad = [
            f"Two-Stage Market-Preserving control selection - {ld_lbl} ({s['n_pg']} Pg market-anchored)",
            f"Reference AC-OPF = {s['ref']} $/h" if s.get("ref") else "Reference AC-OPF = N/A",
            "",
            "Method\tRound\tStage\tk_VR\tk_Pg\tPgFrozen\tDims\tPhase\tViolations\tThermalOver\tCost $/h\tPgShiftMW\tCumSec\tSolverPFs\tScoringPFs\tTotalPFs\tAddedControls",
        ]
        for mode in METHODS:
            disp_name, _ = MODE_META[mode]
            for rec in s["adaptive_pricing"].get(mode, []):
                lines_ad.append(
                    f"{disp_name}\t{rec['round'] + 1}\tS{rec.get('stage', 1)}\t{rec['k_voltage_reactive']}\t"
                    f"{rec.get('k_pg', 0)}\t{rec.get('pg_frozen', s['n_pg'])}\t{rec['dims']}\t"
                    f"{rec.get('phase', 'relief')}\t{rec['vio']}\t{rec.get('th', {}).get('n_over', 0)}\t"
                    f"{rec['cost']:.2f}\t{rec.get('shift_mw', 0.0)}\t{rec['cum_sec']}\t"
                    f"{rec['cum_power_flows']}\t{rec.get('cum_scoring_pfs', 0)}\t{rec.get('total_pfs', rec['cum_power_flows'])}\t"
                    f"{', '.join(rec['added'])}"
                )
        (out_dir / f"table_adaptive_selection_{tag}.txt").write_text("\n".join(lines_ad) + "\n", encoding="utf-8")

        lines_sum = [
            f"Two-Stage summary - {ld_lbl} (start vio={s['start']['vio']}, thermal={s['start'].get('thermal', {}).get('n_over', 0)}, start cost={s['start']['cost']:.2f})",
            "",
            "Method\tClearedRound\tFinalStage\tFinal_k_VR\tFinal_k_Pg\tPgFrozen\tFinalViolations\tThermalOver\tFinalCost $/h\tPgShiftMW\tCumSec\tTotalPFs",
        ]
        for mode in METHODS:
            disp_name, _ = MODE_META[mode]
            logs = s["adaptive_pricing"].get(mode, [])
            if logs:
                clr = _first_clear_rec(logs)
                last = logs[-1]
                clr_rnd = f"R{clr['round'] + 1}" if clr else "Not cleared"
                lines_sum.append(
                    f"{disp_name}\t{clr_rnd}\tS{last.get('stage', 1)}\t{last['k_voltage_reactive']}\t"
                    f"{last.get('k_pg', 0)}\t{last.get('pg_frozen', s['n_pg'])}\t{last['vio']}\t"
                    f"{last.get('th', {}).get('n_over', 0)}\t{last['cost']:.2f}\t{last.get('shift_mw', 0.0)}\t"
                    f"{last['cum_sec']}\t{last.get('total_pfs', last['cum_power_flows'])}"
                )
        if all_r:
            lines_sum.append(
                f"All controls\t{'R1' if all_r['vio'] == 0 else 'Not cleared'}\tFull\t{n_vtq_total}\t{s['n_pg']}\t0\t"
                f"{all_r['vio']}\t{all_r.get('th', {}).get('n_over', 0)}\t{all_r['cost']:.2f}\t"
                f"{all_r.get('shift_mw', '-')}\t{all_r['sec']}\t{all_r['evals']}"
            )
        (out_dir / f"table_selection_summary_{tag}.txt").write_text("\n".join(lines_sum) + "\n", encoding="utf-8")


def _tex_esc(text):
    s = str(text)
    for old, new in (("\\", "\\textbackslash{}"), ("_", "\\_"), ("%", "\\%"), ("&", "\\&"), ("#", "\\#"), ("$", "\\$")):
        s = s.replace(old, new)
    return s


def _adaptive_finding_text(s):
    parts = []
    for mode in METHODS:
        disp_name, _ = MODE_META[mode]
        logs = s["adaptive_pricing"].get(mode, [])
        if not logs:
            continue
        last = logs[-1]
        th_n = last.get("th", {}).get("n_over", 0)
        parts.append(
            f"{disp_name} reached {last['vio']} violation(s) (thermal {th_n}) in Round~{last['round'] + 1} "
            f"(Stage~{last.get('stage', 1)}: $k_{{\\text{{VR}}}}={last['k_voltage_reactive']}$, $k_{{P_g}}={last.get('k_pg', 0)}$, "
            f"{last.get('pg_frozen', s['n_pg'])}/{s['n_pg']} $P_g$ frozen, {last.get('shift_mw', 0.0):.1f}~MW shift) "
            f"at {last['cost']:,.1f}~\\$/h ({last.get('total_pfs', last['cum_power_flows'])} PFs, {last['cum_sec']}~s)"
        )
    all_r = next((r for r in s["runs"] if r["kind"] == "all"), None)
    tail = (
        f" Full-space optimization over all {all_r['dims']} controls (0 $P_g$ frozen) yielded {all_r['vio']} violation(s) "
        f"(thermal {all_r.get('th', {}).get('n_over', 0)}) at {all_r['cost']:,.1f}~\\$/h "
        f"({all_r.get('shift_mw', 0.0):.1f}~MW shift, {all_r['evals']} PFs, {all_r['sec']}~s)."
        if all_r else ""
    )
    th0 = s["start"].get("thermal", {}).get("n_over", 0)
    return f"Starting from {s['start']['vio']} violations (thermal {th0}) at the market-anchored dispatch for {_tex_esc(_load_label(s))}: " + "; ".join(parts) + "." + tail


def write_paper_draft(out, out_dir):
    """Generate Output/paper_draft.tex (full manuscript structure, four selection methods)."""
    meta = out["meta"]
    scen = out["scenarios"]
    s0 = scen[0]
    n_sc = len(scen)
    n_sc_word = {1: "one", 2: "two", 3: "three", 4: "four"}.get(n_sc, str(n_sc))
    loads_str = _join_and(f"{s['scale']}$\\times$ ({s['load_mw']:,.1f}~MW)" for s in scen)
    top5_s0 = ", ".join(f"\\texttt{{{_tex_esc(n)}}}" for n in s0["rank_shap"][:5])
    r2_cost_str = _join_and(s["r2"]["cost"] for s in scen)
    r2_viol_str = _join_and(s["r2"]["viol"] for s in scen)
    aux = {k: _join_and(s.get("aux_r2", {}).get(k, "-") for s in scen)
           for k in ("voltage_all", "genQ_all", "thermal_all")}
    n_gens_total = meta.get("n_gens_total", s0["n_pg"] + 1)
    n_vtq = s0["n_vg"] + s0["n_t"] + s0["n_q"]
    s1 = meta.get("stage1_rounds", STAGE1_ROUNDS)
    s2 = meta.get("stage2_rounds", STAGE2_ROUNDS)
    s1_str = ", ".join(str(r) for r in s1)
    s2_str = ", ".join(str(r) for r in s2)
    s1_cum = ", ".join(str(int(v)) for v in np.minimum(np.cumsum(s1), n_vtq))
    ratings = meta.get("ratings") or {}
    uni = meta.get("unified_surrogate") or {}
    n_train = uni.get("n_train")
    train_str = f"{n_train:,} training samples" if n_train else "Sobol training samples"

    # ---- Data-driven findings (recomputed from results.json on every run) ----
    def final_logs(s):
        return {m: s["adaptive_pricing"][m][-1] for m in METHODS if s["adaptive_pricing"].get(m)}

    def pfs(rec):
        return rec.get("total_pfs", rec["cum_power_flows"])

    def names_of(modes):
        return _join_and(MODE_META[m][0] for m in modes)

    def finding(s):
        fin = final_logs(s)
        ld = f"{s['scale']}$\\times$"
        feas = [m for m in fin if fin[m]["vio"] == 0]
        if feas:
            best = min(feas, key=lambda m: fin[m]["cost"])
            if len(feas) == 1:
                return f"at {ld} only {MODE_META[best][0]} removed all violations ({fin[best]['cost']:,.1f}~\\$/h)"
            costs = [fin[m]["cost"] for m in feas]
            spread = 100.0 * (max(costs) - min(costs)) / max(min(costs), 1e-9)
            who = f"all {len(fin)} methods" if len(feas) == len(fin) else names_of(feas)
            spread_txt = f"{spread:.2f}" if spread >= 0.01 else "0.01"
            return (f"at {ld} {who} removed all violations with final costs within {spread_txt}\\% of each other "
                    f"(lowest: {MODE_META[best][0]}, {fin[best]['cost']:,.1f}~\\$/h)")
        best = min(fin, key=lambda m: (fin[m]["vio"], fin[m]["cost"]))
        others = ", ".join(f"{MODE_META[m][0]} {fin[m]['vio']}" for m in fin if m != best)
        return (f"at {ld} no selective method reached feasibility; {MODE_META[best][0]} left the fewest violations "
                f"({fin[best]['vio']}; {others})")

    findings = "; ".join(finding(s) for s in scen)

    def early_budget_text():
        parts = []
        for s in scen:
            rounds = []
            for i in range(min(2, len(s1))):
                recs = {m: s["adaptive_pricing"][m][i] for m in METHODS
                        if len(s["adaptive_pricing"].get(m, [])) > i}
                if not recs:
                    continue
                low = min(r["vio"] for r in recs.values())
                high = max(r["vio"] for r in recs.values())
                lead = [m for m in recs if recs[m]["vio"] == low]
                k = next(iter(recs.values()))["k_voltage_reactive"]
                if len(lead) == len(recs):
                    rounds.append(f"all methods tie at {low} violations with $k_{{\\text{{VR}}}}={k}$")
                else:
                    rounds.append(f"{names_of(lead)} lead{'s' if len(lead) == 1 else ''} with $k_{{\\text{{VR}}}}={k}$ "
                                  f"({low} violations; range {low}--{high})")
            if rounds:
                parts.append(f"at {s['scale']}$\\times$, " + " and ".join(rounds))
        return ("At restricted control budgets the ordering can differ from the final one: " + "; ".join(parts) + ".") if parts else ""

    def full_space_text():
        parts = []
        for s in scen:
            a = next((r for r in s["runs"] if r["kind"] == "all"), None)
            fin = final_logs(s)
            if not a or not fin:
                continue
            best = min(fin, key=lambda m: (fin[m]["vio"], fin[m]["cost"]))
            b = fin[best]
            parts.append(
                f"at {s['scale']}$\\times$ All-controls leaves {a['vio']} violation(s) at {a['cost']:,.1f}~\\$/h with a "
                f"{a.get('shift_mw', 0.0):,.1f}~MW $P_g$ shift, against {b['vio']} violation(s), {b['cost']:,.1f}~\\$/h, "
                f"and {b.get('shift_mw', 0.0):,.1f}~MW for {MODE_META[best][0]}")
        return ("Relative to the best selective method, " + "; ".join(parts) + ".") if parts else ""

    all_recs = [r for s in scen for m in METHODS for r in s["adaptive_pricing"].get(m, [])]
    n_capped = sum(1 for r in all_recs if r.get("status") == 9)
    cap_str = f"{n_capped} of {len(all_recs)} adaptive rounds ended at the SLSQP iteration limit"
    no_ref = [s for s in scen if not s.get("ref")]
    ref_caveat = (
        f"no reference interior-point OPF solution is available for {_join_and(str(s['scale']) + '$' + chr(92) + 'times$' for s in no_ref)}, "
        f"so remaining violations cannot be attributed to infeasibility of the case"
    ) if no_ref else "reference OPF costs are reported for context only"

    def method_items():
        return [
            r"\begin{itemize}",
            r"    \item \textbf{AC Sensitivity (baseline):} Finite-difference AC power-flow sensitivities of the violated constraints (or of generation cost once feasible).",
            r"    \item \textbf{GNN-Grad:} Autograd derivatives of the GNN node-level violation outputs (or of the cost output once feasible), averaged over small local perturbations ($\pm 5\%$) around the current point $x$.",
            rf"    \item \textbf{{GNN-SHAP (local):}} GradientSHAP / Expected Gradients \cite{{lundberg2017unified,erion2021improving}} with the baseline at $x$, evaluated over local perturbations ($\pm {int(round(100 * SHAP_RADIUS))}\%$) for up to {SHAP_TOP_K} violated constraints balanced across voltage, generator-$Q$, and thermal types; remaining constraints are scored by GNN-Grad.",
            r"    \item \textbf{Global GNN-SHAP:} A single ranking by mean $|\mathrm{SHAP}|$ share over Sobol probe samples, computed once per load level and reused in every round (violation share while infeasible, cost share once feasible).",
            r"\end{itemize}",
        ]

    lines = [
        r"\documentclass[preprint,12pt]{elsarticle}",
        r"",
        r"\usepackage{amsmath}",
        r"\usepackage{amssymb}",
        r"\usepackage{graphicx}",
        r"\usepackage{caption}",
        r"\usepackage{array}",
        r"\usepackage{epstopdf}",
        r"\usepackage{hyperref}",
        r"\usepackage{booktabs}",
        r"\usepackage{geometry}",
        r"\usepackage{subcaption}",
        r"\usepackage{threeparttable}",
        r"\usepackage{tabularx}",
        r"\usepackage{placeins}",
        r"",
        r"\emergencystretch=3em",
        r"",
        r"\begin{document}",
        r"",
        r"\begin{frontmatter}",
        r"",
        rf"\title{{Market-Merit-Preserving Two-Stage Adaptive Control Selection for AC Optimal Power Flow in the IEEE {meta['n_buses']}-Bus System Using Physics-Informed GNNs and SHAP}}",
        r"",
        r"\author{Mohamed Abuella\corref{cor1}}",
        r"\ead{mhdabuella@gmail.com}",
        r"\cortext[cor1]{Any feedback is welcome via email.}",
        r"",
        r"\affiliation{organization={Independent Researcher},",
        r"             city={Newcastle upon Tyne},",
        r"             country={United Kingdom}}",
        r"",
        r"\begin{abstract}",
        (
            f"Solving the AC Optimal Power Flow (AC-OPF) problem in large transmission grids is demanding because of high control "
            f"dimensionality and nonlinear power-flow couplings, and unrestricted redispatch can depart substantially from the wholesale "
            f"market schedule. This paper presents a two-stage, market-merit-preserving adaptive control-selection framework on the rated "
            f"MATPOWER IEEE {meta['n_buses']}-bus, {n_gens_total}-generator benchmark ({meta['n_controls']} controls: {s0['n_pg']} $P_g$, "
            f"{s0['n_vg']} $V_g$, {s0['n_t']} $T$, and {s0['n_q']} $Q_{{\\text{{sh}}}}$) at {n_sc_word} load levels: {loads_str}. "
            f"Starting from a merit-order DC-OPF schedule, Stage~1 activates only voltage and reactive controls; Stage~2 unlocks "
            f"top-ranked $P_g$ controls only if violations remain. Four selection methods are compared: AC Sensitivity, GNN-Grad, "
            f"GNN-SHAP, and Global GNN-SHAP, with a full-space All-controls run as a benchmark. In these experiments, {findings}."
        ),
        r"\end{abstract}",
        r"",
        r"\begin{keyword}",
        rf"Optimal Power Flow \sep Merit Order \sep Explainable AI \sep Graph Neural Network \sep GNN-SHAP \sep Adaptive Control Selection \sep IEEE {meta['n_buses']}-Bus System",
        r"\end{keyword}",
        r"",
        r"\end{frontmatter}",
        r"",
        r"% =====================================================================",
        r"\section{Introduction}",
        r"\label{sec:introduction}",
        (
            f"The AC-OPF minimizes generation cost subject to nonlinear AC power-flow equations, bus voltage limits, branch thermal "
            f"ratings, and generator capability bounds. In the IEEE {meta['n_buses']}-bus system, with {meta['n_buses']} buses, "
            f"{meta['n_lines']} lines, {meta['n_trafos']} transformers, and {n_gens_total} generating units, optimizing all "
            f"{meta['n_controls']} controls simultaneously increases solver dimensionality, finite-difference cost, and operational complexity."
        ),
        r"",
        (
            "In wholesale markets, generator active powers are cleared in merit order before network security remediation. Operators "
            "therefore benefit from relieving violations first with voltage setpoints, transformer taps, and shunt compensators, and "
            "from redispatching only the most effective generators when those measures are insufficient."
        ),
        r"",
        (
            "This study pairs a load-aware physics-informed GNN surrogate with a two-stage hierarchy and a common round structure, so "
            "that AC Sensitivity, GNN-Grad, GNN-SHAP, and Global GNN-SHAP are compared on the same control budgets."
        ),
        r"",
        r"% =====================================================================",
        r"\section{Related Works}",
        r"\label{sec:related_works}",
        r"Research on OPF dimensionality reduction and explainable grid analytics spans three complementary areas:",
        r"\begin{enumerate}",
        r"    \item \textbf{Sensitivity-Based Control Selection:} Classical methods rank controls through linearized sensitivities around an operating point \cite{dommel1968optimal}. These are accurate locally but require repeated power-flow evaluations when computed by finite differences.",
        r"    \item \textbf{Graph Neural Network Surrogates:} Message-passing networks embed grid topology \cite{kipf2017semi} and can be trained on power-flow data generated with open tools \cite{thurner2018pandapower}.",
        rf"    \item \textbf{{Shapley-Based Explanations:}} SHAP \cite{{lundberg2017unified}} and Expected Gradients \cite{{sundararajan2017axiomatic,erion2021improving}} attribute differentiable model outputs to input features, here the controls of the IEEE {meta['n_buses']}-bus system \cite{{zimmerman2011matpower,christie1993power}}.",
        r"\end{enumerate}",
        r"",
        r"% =====================================================================",
        r"\section{Methodology}",
        r"\label{sec:methodology}",
        rf"\subsection{{Rated IEEE {meta['n_buses']}-Bus System and Merit-Order Initialization}}",
        (
            f"The network is \\texttt{{pandapower.networks.case300()}} \\cite{{zimmerman2011matpower,thurner2018pandapower}}. "
            + (f"Branch thermal ratings are assigned as {ratings.get('margin', RATING_MARGIN)} times the "
               f"{ratings.get('from_scale', RATING_SCALE)}$\\times$ snapshot loading with a {ratings.get('floor_mva', RATING_FLOOR_MVA):g}~MVA floor. "
               if meta.get("use_ratings", True) else "")
            + (f"At each load level ({loads_str}), the starting active-power schedule is obtained from a merit-order DC-OPF "
               f"(\\texttt{{pandapower.rundcopp}}) and evaluated with a full AC power flow."
               if meta.get("market_init", True) else f"The load levels studied are {loads_str}.")
        ),
        r"",
        r"\subsection{Sobol Sampling and Load-Aware Physics-Informed GNN Surrogate}",
        (
            f"Hybrid global and local Sobol samples \\cite{{sobol1967distribution}}, with local perturbations within "
            f"$\\pm {meta['local_radius']}$ of the operating range and small load perturbations, are evaluated by AC power flow. A unified "
            f"surrogate pair ({meta.get('gnn_layers', 6)} message-passing layers, hidden dimension {meta.get('gnn_hidden', 64)}, "
            f"{train_str} across load levels) predicts the violation index and generation cost, with dense bus-voltage supervision "
            f"and node-level auxiliary heads for voltage, generator-$Q$, and thermal violations."
        ),
        r"",
        r"\subsection{Selection Methods and Two-Stage Evaluation Protocol}",
        r"Four methods score the candidate controls:",
        *method_items(),
        (
            f"\\textbf{{Stage~1}} keeps all {s0['n_pg']} $P_g$ fixed at the market schedule and adds [{s1_str}] voltage and reactive "
            f"controls per round (cumulative: {s1_cum} of {n_vtq}). \\textbf{{Stage~2}} is entered only if violations remain after all "
            f"{n_vtq} are active, and unlocks [{s2_str}] additional $P_g$ controls per round. While violations exist, AC Sensitivity, "
            f"GNN-Grad, and GNN-SHAP choose controls by weighted violation coverage, and Global GNN-SHAP takes the next controls in its "
            f"ranking. Each round is solved by warm-started SLSQP \\cite{{kraft1988software}} (at most {meta['maxit']} iterations), "
            f"with a thermal-aware acceptance guard and a bounded soft rescue step. Methods that become feasible earlier continue with "
            f"cost-based ranking to the common final round; a method that clears in Stage~1 never unlocks $P_g$. If Stage~2 is needed, "
            f"the surrogate used by each GNN method may be fine-tuned once on local samples after Stage~1; the additional power flows "
            f"are included in its count."
        ),
        r"",
        r"% =====================================================================",
        r"\section{Results and Discussion}",
        r"\label{sec:results}",
        r"\subsection{GNN Surrogate Fidelity and Global GNN-SHAP Control Importance}",
        (
            f"Across the {n_sc_word} load levels, the surrogates achieve cost $R^2$ of {r2_cost_str} and violation-index $R^2$ of "
            f"{r2_viol_str}. The node-level auxiliary heads attain $R^2$ of {aux['voltage_all']} (voltage), {aux['genQ_all']} "
            f"(generator $Q$), and {aux['thermal_all']} (thermal). At {s0['scale']}$\\times$ load the five highest-ranked controls by "
            f"combined global GNN-SHAP share are {top5_s0}. The figures show the top {PAPER_TOP_RANK} and {PAPER_TOP_BEES} controls; "
            f"all {meta['n_controls']} are available in the HTML dashboard."
        ),
        r"",
    ]

    for s in scen:
        tag = _tag_load(s)
        ld_tex = _tex_esc(_load_label(s))
        top_cum = float(np.sort(np.array(s["imp"]["comb"]))[::-1][:PAPER_TOP_RANK].sum())
        lines += [r"\begin{figure}[htbp]", r"    \centering"]
        for i, (key, cap) in enumerate((("comb", "Combined share"), ("viol", "Violation index share"), ("cost", "Generation cost share"))):
            lines += [
                r"    \begin{subfigure}[b]{0.32\textwidth}",
                rf"        \includegraphics[width=\textwidth]{{Figures/fig_gnn_shap_importance_{key}_{tag}.pdf}}",
                rf"        \caption{{{cap}}}",
                r"    \end{subfigure}" + (r"\hfill" if i < 2 else ""),
            ]
        lines += [
            rf"    \caption{{Global GNN-SHAP importance share of the top {PAPER_TOP_RANK} of {meta['n_controls']} controls ({top_cum:.1f}\% of the combined share) at {ld_tex}.}}",
            rf"    \label{{fig:gnn_shap_imp_{tag}}}",
            r"\end{figure}",
            r"",
            r"\begin{figure}[htbp]",
            r"    \centering",
            r"    \begin{subfigure}[b]{0.49\textwidth}",
            rf"        \includegraphics[width=\textwidth]{{Figures/fig_gnn_shap_summary_viol_{tag}.pdf}}",
            r"        \caption{Violation index target}",
            r"    \end{subfigure}\hfill",
            r"    \begin{subfigure}[b]{0.49\textwidth}",
            rf"        \includegraphics[width=\textwidth]{{Figures/fig_gnn_shap_summary_cost_{tag}.pdf}}",
            r"        \caption{Generation cost target}",
            r"    \end{subfigure}",
            rf"    \caption{{GNN-SHAP summary (beeswarm) for the top {PAPER_TOP_BEES} controls at {ld_tex}.}}",
            rf"    \label{{fig:gnn_shap_bees_{tag}}}",
            r"\end{figure}",
            r"\FloatBarrier",
            r"",
        ]

    lines += [
        r"\subsection{Two-Stage Selection Performance: AC Sensitivity vs. GNN-Grad vs. GNN-SHAP vs. Global GNN-SHAP}",
        f"Table~\\ref{{tab:cross_load_summary}} gives the final results. In summary, {findings}.",
        r"",
        early_budget_text(),
        r"",
        full_space_text(),
        r"",
        r"\begin{table}[htbp]",
        r"\centering",
        rf"\caption{{Cross-load summary of first violation clearance and final dispatch across {n_sc_word} load level(s). Shift is the total absolute change of non-slack $P_g$ from the market schedule.}}",
        r"\label{tab:cross_load_summary}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{l l c c r r r r r}",
        r"\toprule",
        r"Load & Method & Cleared Rnd & Final $k_{\text{VR}}+k_{P_g}$ & Viol. (Th.) & Cost (\$/h) & Shift (MW) & Total PFs & Time (s) \\",
        r"\midrule",
    ]
    for si, s in enumerate(scen):
        for mi, (mode, last) in enumerate(final_logs(s).items()):
            clr = _first_clear_rec(s["adaptive_pricing"][mode])
            lines.append(
                f"{str(s['scale']) + chr(36) + chr(92) + 'times' + chr(36) if mi == 0 else ''} & {MODE_META[mode][0]} & "
                f"{'R' + str(clr['round'] + 1) if clr else '--'} & {last['k_voltage_reactive']}+{last.get('k_pg', 0)} & "
                f"{last['vio']} ({last.get('th', {}).get('n_over', 0)}) & {last['cost']:,.1f} & "
                f"{last.get('shift_mw', 0.0):,.1f} & {pfs(last):,} & {last['cum_sec']:.1f} \\\\"
            )
        a = next((r for r in s["runs"] if r["kind"] == "all"), None)
        if a:
            lines.append(
                f" & All controls & -- & {n_vtq}+{s['n_pg']} & {a['vio']} ({a.get('th', {}).get('n_over', 0)}) & "
                f"{a['cost']:,.1f} & {a.get('shift_mw', 0.0):,.1f} & {a['evals']:,} & {a['sec']:.1f} \\\\"
            )
        if si < n_sc - 1:
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}", r"\FloatBarrier", r""]

    for s in scen:
        tag = _tag_load(s)
        ld_tex = _tex_esc(_load_label(s))
        volt_lbl = _tex_esc(s["volt"]["label"])
        max_r = max((len(s["adaptive_pricing"].get(m, [])) for m in METHODS), default=0)
        lines += [
            rf"\subsubsection{{{ld_tex}}}",
            _adaptive_finding_text(s),
            r"",
            r"\begin{figure}[htbp]",
            r"    \centering",
            r"    \begin{subfigure}[b]{0.32\textwidth}",
            rf"        \includegraphics[width=\textwidth]{{Figures/fig_voltage_profile_{tag}.pdf}}",
            rf"        \caption{{Voltage profile ({volt_lbl})}}",
            r"    \end{subfigure}\hfill",
            r"    \begin{subfigure}[b]{0.32\textwidth}",
            rf"        \includegraphics[width=\textwidth]{{Figures/fig_violation_relief_{tag}.pdf}}",
            r"        \caption{Violation relief}",
            r"    \end{subfigure}\hfill",
            r"    \begin{subfigure}[b]{0.32\textwidth}",
            rf"        \includegraphics[width=\textwidth]{{Figures/fig_cost_by_set_{tag}.pdf}}",
            r"        \caption{Generation cost}",
            r"    \end{subfigure}",
            rf"    \caption{{Voltage profile, two-stage violation relief, and generation cost at {ld_tex}.}}",
            rf"    \label{{fig:ov_{tag}}}",
            r"\end{figure}",
            r"",
            r"\begin{figure}[htbp]",
            r"    \centering",
            rf"    \includegraphics[width=0.62\textwidth]{{Figures/fig_effort_comparison_{tag}.pdf}}",
            rf"    \caption{{Computational effort comparison at {ld_tex}.}}",
            rf"    \label{{fig:effort_{tag}}}",
            r"\end{figure}",
            r"",
            rf"% Source table: Output/table_selection_summary_{tag}.txt",
            r"\begin{table}[htbp]",
            r"\centering",
            rf"\caption{{Cost (\$/h) and remaining violations by round at {ld_tex}.}}",
            rf"\label{{tab:cmp_{tag}}}",
            r"\resizebox{\textwidth}{!}{%",
            r"\begin{tabular}{l c c c c}",
            r"\toprule",
            "Round ($k_{\\text{VR}}+k_{P_g}$) & " + " & ".join(MODE_META[m][0] for m in METHODS) + r" \\",
            r"\midrule",
        ]
        for i in range(max_r):
            label, cells = f"{i + 1}", []
            for mode in METHODS:
                logs = s["adaptive_pricing"].get(mode, [])
                if i < len(logs):
                    rec = logs[i]
                    label = f"{i + 1} ({rec['k_voltage_reactive']}+{rec.get('k_pg', 0)})"
                    cells.append(f"{rec['cost']:,.1f} ({rec['vio']})")
                else:
                    cells.append("--")
            lines.append(f"{label} & " + " & ".join(cells) + r" \\")
        lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}", r""]

        ref_str = f" Reference interior-point OPF: {s['ref']:,.2f}~\\$/h." if s.get("ref") else ""
        lines += [
            rf"% Source table: Output/table_adaptive_selection_{tag}.txt",
            r"\begin{table}[htbp]",
            r"\centering",
            rf"\caption{{Detailed round-by-round performance at {ld_tex}.{ref_str}}}",
            rf"\label{{tab:runs_{tag}}}",
            r"\resizebox{\textwidth}{!}{%",
            r"\begin{tabular}{l c c r r r r r r r}",
            r"\toprule",
            r"Method & Rnd & Stage & $k_{\text{VR}}+k_{P_g}$ & Viol. & Thermal & Cost (\$/h) & Shift (MW) & Total PFs & Time (s) \\",
            r"\midrule",
        ]
        for mode in METHODS:
            for rec in s["adaptive_pricing"].get(mode, []):
                lines.append(
                    f"{MODE_META[mode][0]} & {rec['round'] + 1} & {rec.get('stage', 1)} & "
                    f"{rec['k_voltage_reactive']}+{rec.get('k_pg', 0)} & {rec['vio']} & {rec.get('th', {}).get('n_over', 0)} & "
                    f"{rec['cost']:,.1f} & {rec.get('shift_mw', 0.0):,.1f} & {pfs(rec):,} & {rec['cum_sec']:.1f} \\\\"
                )
        a = next((r for r in s["runs"] if r["kind"] == "all"), None)
        if a:
            lines += [
                r"\midrule",
                f"All controls & 1 & Full & {n_vtq}+{s['n_pg']} & {a['vio']} & {a.get('th', {}).get('n_over', 0)} & "
                f"{a['cost']:,.1f} & {a.get('shift_mw', 0.0):,.1f} & {a['evals']:,} & {a['sec']:.1f} \\\\",
            ]
        lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}", r"\FloatBarrier", r""]

    lines += [
        r"\subsection{Methodological Limitations}",
        (
            f"The results should be read with the following caveats: (i) {cap_str}, so differences between methods may partly reflect "
            f"solver truncation; (ii) {ref_caveat}; (iii) thermal ratings are constructed rather than measured; (iv) each case is a "
            f"single run, and the tested load levels are those used to train the surrogate; (v) transformer taps are treated as "
            f"continuous; and (vi) reported times exclude surrogate training and the one-off global SHAP computation, while local "
            f"GNN-SHAP times include attribution in rounds where every remaining candidate is selected."
        ),
        r"",
        r"% =====================================================================",
        r"\section{Conclusion}",
        r"\label{sec:conclusion}",
        (
            f"This study presented a two-stage, market-merit-preserving control-selection framework for the IEEE {meta['n_buses']}-bus "
            f"system, comparing four selection methods at {n_sc_word} load levels. In these experiments, {findings}. Future work should "
            f"raise the solver iteration limit, add reference OPF solutions, and test unseen load levels, outages, and repeated seeds "
            f"before any method is claimed to be generally superior."
        ),
        r"",
        r"% =====================================================================",
        r"\section*{Data and Source Codes Availability}",
        (
            f"The test case is available via MATPOWER and \\texttt{{pandapower}}. The simulation script (\\texttt{{opf\\_study.py}}), "
            f"dashboard (\\texttt{{dashboard.html}}), results (\\texttt{{results.json}}), figures (\\texttt{{Output/fig\\_*.pdf}}), "
            f"tables (\\texttt{{Output/table\\_*.txt}}), and this draft (\\texttt{{Output/paper\\_draft.tex}}) support the reported results."
        ),
        r"",
        r"% =====================================================================",
    ]
    lines += [
        r"\begin{thebibliography}{10}",
        r"\bibitem{zimmerman2011matpower} R. D. Zimmerman, C. E. Murillo-Sánchez, and R. J. Thomas, ``MATPOWER: Steady-state operations, planning, and analysis tools for power systems research and education,'' \textit{IEEE Trans. Power Syst.}, vol. 26, no. 1, pp. 12--19, Feb. 2011.",
        r"\bibitem{christie1993power} R. D. Christie, ``Power systems test case archive: 300 bus power flow test case,'' University of Washington, Tech. Rep., 1993.",
        r"\bibitem{thurner2018pandapower} L. Thurner et al., ``pandapower --- An open-source Python tool for convenient modeling, analysis, and optimization of electric power systems,'' \textit{IEEE Trans. Power Syst.}, vol. 33, no. 6, pp. 6510--6521, Nov. 2018.",
        r"\bibitem{kipf2017semi} T. N. Kipf and M. Welling, ``Semi-supervised classification with graph convolutional networks,'' in \textit{Proc. Int. Conf. Learn. Represent. (ICLR)}, 2017.",
        r"\bibitem{lundberg2017unified} S. M. Lundberg and S.-I. Lee, ``A unified approach to interpreting model predictions,'' in \textit{Advances in Neural Information Processing Systems (NeurIPS)}, vol. 30, 2017.",
        r"\bibitem{sundararajan2017axiomatic} M. Sundararajan, A. Taly, and Q. Yan, ``Axiomatic attribution for deep networks,'' in \textit{Proc. Int. Conf. Mach. Learn. (ICML)}, 2017.",
        r"\bibitem{erion2021improving} G. Erion, J. D. Janizek, P. Sturmfels, S. M. Lundberg, and S.-I. Lee, ``Improving performance of deep learning models with axiomatic attribution priors and expected gradients,'' \textit{Nature Machine Intelligence}, vol. 3, pp. 620--631, 2021.",
        r"\bibitem{sobol1967distribution} I. M. Sobol, ``On the distribution of points in a cube and the approximate evaluation of integrals,'' \textit{USSR Comput. Math. Math. Phys.}, vol. 7, no. 4, pp. 86--112, 1967.",
        r"\bibitem{kraft1988software} D. Kraft, ``A software package for sequential quadratic programming,'' DFVLR, Tech. Rep. DFVLR-FB 88-28, 1988.",
        r"\bibitem{dommel1968optimal} H. W. Dommel and W. F. Tinney, ``Optimal power flow solutions,'' \textit{IEEE Trans. Power App. Syst.}, vol. PAS-87, no. 10, pp. 1866--1876, Oct. 1968.",
        r"\end{thebibliography}",
        r"",
        r"\end{document}",
    ]
    (out_dir / "paper_draft.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


# ============================================================================
# Interactive HTML Dashboard (Preserves Exact Layout + SHAP Global/Local Tabs + All-Controls Toggle)
# ============================================================================
def build_dashboard_html(json_str, method_pdf_b64=""):
    safe_json = json_str.replace("</", "<\\/")
    html = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>OPF Two-Stage Market-Preserving Control Selection Dashboard</title>
<style>
  :root {
    --bg: #f8fafc; --card: #ffffff; --border: #e2e8f0; --text: #0f172a; --muted: #64748b;
    --exact: #1f2937; --grad: #2563eb; --shap: #0f7b8a; --gshap: #7c3aed; --all: #6b7280; --bad: #b3382c; --ok: #15803d;
    --sidebar-w: 245px;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: var(--bg); color: var(--text); line-height: 1.45; }

  .sidebar {
    position: fixed; top: 0; left: 0; bottom: 0; width: var(--sidebar-w);
    background: #0f172a; color: #f8fafc; display: flex; flex-direction: column;
    padding: 18px 14px; z-index: 30; border-right: 1px solid #1e293b; overflow-y: auto;
  }
  .sb-brand { padding: 4px 8px 14px; border-bottom: 1px solid rgba(255,255,255,0.1); margin-bottom: 12px; }
  .sb-brand-title { font-size: 1.02rem; font-weight: 700; color: #f8fafc; line-height: 1.3; }
  .sb-brand-sub { font-size: 0.74rem; color: #94a3b8; margin-top: 4px; }
  .sb-nav { display: flex; flex-direction: column; gap: 5px; flex: 1; }
  .sb-btn, .sb-link {
    width: 100%; display: flex; align-items: center; gap: 9px; text-align: left;
    padding: 9px 12px; border-radius: 8px; border: 1px solid transparent;
    background: transparent; color: #cbd5e1; font-size: 0.86rem; font-weight: 500;
    cursor: pointer; text-decoration: none; transition: all 0.15s;
  }
  .sb-btn:hover, .sb-link:hover { background: rgba(255,255,255,0.08); color: #ffffff; }
  .sb-btn.active { background: var(--shap); color: #ffffff; border-color: rgba(255,255,255,0.14); }
  .sb-sep { border-top: 1px solid rgba(255,255,255,0.1); margin: 10px 0 6px; padding-top: 10px; }
  .sb-sub-wrap { display: flex; flex-direction: column; gap: 3px; margin: 2px 0 4px 18px; padding-left: 10px; border-left: 1px solid rgba(255,255,255,0.18); }
  .sb-sub { width: 100%; text-align: left; padding: 6px 10px; border-radius: 6px; border: 1px solid transparent; background: transparent; color: #cbd5e1; font-size: 0.8rem; font-weight: 500; cursor: pointer; transition: all 0.15s; }
  .sb-sub:hover { background: rgba(255,255,255,0.08); color: #ffffff; }
  .sb-sub.active { background: rgba(15,123,138,0.35); color: #ffffff; border-color: rgba(255,255,255,0.14); }
  .sb-ico { width: 16px; height: 16px; flex-shrink: 0; opacity: 0.9; }

  .workspace { margin-left: var(--sidebar-w); min-height: 100vh; display: flex; flex-direction: column; }
  header { background: #1e293b; color: #f8fafc; padding: 14px 26px; }
  header h1 { margin: 0 0 6px; font-size: 1.15rem; font-weight: 600; }
  .meta-pills { display: flex; flex-wrap: wrap; gap: 8px; font-size: 0.77rem; color: #cbd5e1; }
  .pill { background: rgba(255,255,255,0.1); padding: 3px 10px; border-radius: 999px; }
  .toolbar { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 12px; padding: 10px 26px; background: var(--card); border-bottom: 1px solid var(--border); position: sticky; top: 0; z-index: 20; }
  .sc-label { font-size: 0.76rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; font-weight: 600; }
  .sc-btns, .btn-group { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; }
  button { border: 1px solid var(--border); background: #fff; color: var(--text); padding: 6px 13px; border-radius: 7px; font-size: 0.84rem; cursor: pointer; transition: all 0.15s; }
  button:hover { background: #f1f5f9; }
  button.active { background: #0f172a; color: #fff; border-color: #0f172a; }
  .sc-btns button.active { background: var(--shap); border-color: var(--shap); }
  select.ctrl-select { border: 1px solid var(--border); background: #fff; color: var(--text); padding: 6px 10px; border-radius: 7px; font-size: 0.84rem; cursor: pointer; min-width: 220px; max-width: 340px; }
  .sub-nav { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; justify-content: space-between; margin-bottom: 16px; padding: 10px 14px; background: var(--card); border: 1px solid var(--border); border-radius: 10px; }
  .sub-nav-label { font-size: 0.76rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; margin-right: 8px; }
  .toggle-switch-btn {
    display: inline-flex; align-items: center; gap: 8px; margin-left: auto;
    padding: 5px 11px; border-radius: 999px; border: 1px solid var(--border);
    background: #f8fafc; color: #334155; font-size: 0.82rem; font-weight: 500;
    cursor: pointer; transition: all 0.15s;
  }
  .toggle-switch-btn:hover { background: #f1f5f9; }
  .toggle-switch-btn.active { background: #f0fdfa; color: var(--shap); border-color: var(--shap); }
  .toggle-track { position: relative; width: 32px; height: 18px; border-radius: 999px; background: #cbd5e1; transition: background 0.18s; flex-shrink: 0; }
  .toggle-switch-btn.active .toggle-track { background: var(--shap); }
  .toggle-thumb { position: absolute; top: 2px; left: 2px; width: 14px; height: 14px; border-radius: 50%; background: #ffffff; box-shadow: 0 1px 2px rgba(0,0,0,0.2); transition: transform 0.18s; }
  .toggle-switch-btn.active .toggle-thumb { transform: translateX(14px); }
  main { max-width: 1320px; width: 100%; margin: 0 auto; padding: 20px 24px 48px; }
  .grid-4 { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 14px; margin-bottom: 18px; }
  .grid-2 { display: grid; grid-template-columns: repeat(auto-fit, minmax(490px, 1fr)); gap: 16px; margin-bottom: 18px; }
  .card { position: relative; background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 16px 18px; margin-bottom: 16px; }
  .card-head { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 10px; margin-bottom: 10px; }
  .card-head h2, .card-head h3 { margin: 0; font-size: 1.0rem; font-weight: 600; }
  .card h2, .card h3 { margin: 0 0 10px; font-size: 1.0rem; font-weight: 600; }
  .card-head h3 { margin-bottom: 0; }
  .card-dl-footer { display: flex; justify-content: flex-end; align-items: center; margin-top: 10px; }
  .dl-wrap { position: relative; display: inline-block; }
  .dl-trigger { display: inline-flex; align-items: center; justify-content: center; width: 30px; height: 28px; padding: 0; border-radius: 7px; border: 1px solid #cbd5e1; background: #f8fafc; color: #334155; }
  .dl-trigger:hover { background: #e2e8f0; color: #0f172a; }
  .dl-trigger svg { width: 15px; height: 15px; flex-shrink: 0; }
  .dl-popup { position: absolute; right: 0; bottom: 34px; min-width: 96px; background: #ffffff; border: 1px solid #cbd5e1; border-radius: 8px; box-shadow: 0 8px 20px rgba(15,23,42,0.14); padding: 4px; display: none; flex-direction: column; gap: 2px; z-index: 40; }
  .dl-popup.open { display: flex; }
  .dl-popup button { width: 100%; text-align: left; border: none; background: transparent; padding: 6px 10px; border-radius: 5px; font-size: 0.78rem; font-weight: 500; color: #0f172a; }
  .dl-popup button:hover { background: #f1f5f9; }
  .round-bar { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; margin-bottom: 10px; padding: 6px 8px; background: #f8fafc; border-radius: 8px; border: 1px solid var(--border); }
  .round-bar span { font-size: 0.78rem; color: var(--muted); margin-right: 4px; }
  .round-bar button { padding: 4px 10px; font-size: 0.78rem; }
  .kpi-title { font-size: 0.78rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.03em; margin-bottom: 4px; }
  .kpi-val { font-size: 1.28rem; font-weight: 700; margin-bottom: 4px; }
  .kpi-sub { font-size: 0.80rem; color: var(--muted); }
  .badge { display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 0.75rem; font-weight: 600; }
  .badge-ok { background: #dcfce7; color: var(--ok); }
  .badge-bad { background: #fee2e2; color: var(--bad); }
  .badge-exact { background: #e2e8f0; color: var(--exact); }
  .badge-grad { background: #dbeafe; color: var(--grad); }
  .badge-shap { background: #ccfbf1; color: var(--shap); }
  .badge-gshap { background: #ede9fe; color: var(--gshap); }
  .badge-phase { background: #fef3c7; color: #92400e; font-weight: 500; }
  table { width: 100%; border-collapse: collapse; font-size: 0.83rem; }
  th, td { text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--border); vertical-align: top; }
  th { background: #f8fafc; font-weight: 600; color: #334155; white-space: nowrap; }
  tr:hover td { background: #f8fafc; }
  .controls-bar { display: flex; flex-wrap: wrap; gap: 18px; align-items: flex-end; margin-bottom: 16px; }
  .ctrl-group label { display: block; font-size: 0.76rem; font-weight: 600; color: var(--muted); margin-bottom: 5px; text-transform: uppercase; }
  svg { width: 100%; height: auto; display: block; }
  .legend { display: flex; flex-wrap: wrap; gap: 14px; font-size: 0.8rem; margin-top: 8px; color: #334155; }
  .legend-item { display: inline-flex; align-items: center; gap: 6px; }
  .dot { width: 11px; height: 11px; border-radius: 50%; display: inline-block; }
  .method-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(250px, 1fr)); gap: 14px; }
  .method-box { border-left: 4px solid var(--border); padding: 10px 14px; background: #f8fafc; border-radius: 6px; }
  .small-list { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.75rem; color: #475569; max-width: 300px; word-break: break-word; }
  .vv-summary { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; margin-bottom: 10px; padding: 8px 12px; background: #f8fafc; border: 1px solid var(--border); border-radius: 8px; font-size: 0.83rem; }
  .vv-note { padding: 8px 12px; background: #fffbeb; border: 1px solid #fde68a; color: #92400e; border-radius: 7px; font-size: 0.8rem; margin-bottom: 10px; }
  .hidden { display: none; }
  .tooltip { position: fixed; pointer-events: none; background: rgba(15,23,42,0.92); color: #fff; padding: 6px 10px; border-radius: 6px; font-size: 0.76rem; z-index: 100; display: none; max-width: 320px; }

  @media (max-width: 900px) {
    .sidebar { position: static; width: 100%; height: auto; flex-direction: row; flex-wrap: wrap; align-items: center; padding: 12px; }
    .sb-brand { border-bottom: none; margin-bottom: 0; padding: 0 12px 0 0; }
    .sb-nav { flex-direction: row; flex-wrap: wrap; }
    .sb-btn { width: auto; padding: 6px 10px; }
    .sb-sep { border-top: none; margin: 0; padding-top: 0; }
    .workspace { margin-left: 0; }
  }
</style>
</head>
<body>

<aside class="sidebar">
  <div class="sb-brand">
    <div class="sb-brand-title">OPF Control Study</div>
    <div class="sb-brand-sub" id="sbBrandSub">IEEE 300-Bus &middot; Market-Preserving</div>
  </div>
  <nav class="sb-nav" id="mainTabs">
    <button class="sb-btn active" data-tab="overview">
      <svg class="sb-ico" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5"><rect x="2" y="2" width="5" height="5" rx="1"/><rect x="9" y="2" width="5" height="5" rx="1"/><rect x="2" y="9" width="5" height="5" rx="1"/><rect x="9" y="9" width="5" height="5" rx="1"/></svg>
      <span>Overview</span>
    </button>
    <button class="sb-btn" data-tab="cmp">
      <svg class="sb-ico" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5"><path d="M2 13h12M4 10V6m4 4V3m4 7V5"/></svg>
      <span>Selection comparison</span>
    </button>
    <button class="sb-btn" data-tab="shap">
      <svg class="sb-ico" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5"><path d="M3 4h10M3 8h7M3 12h4"/></svg>
      <span>SHAP importance</span>
    </button>
    <div class="sb-sub-wrap hidden" id="shapSubTabs">
      <button class="sb-sub active" data-shapsub="global">Global ranking</button>
      <button class="sb-sub" data-shapsub="local">Local ranking</button>
    </div>
    <button class="sb-btn" data-tab="volt">
      <svg class="sb-ico" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5"><path d="M2 10l3-4 3 2 3-5 3 4"/></svg>
      <span>Voltage profile</span>
    </button>
    <button class="sb-btn" data-tab="viovar">
      <svg class="sb-ico" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5"><path d="M8 2v12M8 5h5M8 11H3"/></svg>
      <span>Violations &amp; variations</span>
    </button>
    <button class="sb-btn" data-tab="method">
      <svg class="sb-ico" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5"><circle cx="8" cy="8" r="6"/><path d="M8 7v4m0-6.5v.5"/></svg>
      <span>Method description</span>
    </button>
    <div class="sb-sep">
      <button class="sb-btn" data-tab="github">
        <svg class="sb-ico" viewBox="0 0 16 16" fill="currentColor"><path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.01 8.01 0 0016 8c0-4.42-3.58-8-8-8z"/></svg>
        <span>GitHub Repo</span>
      </button>
    </div>
  </nav>
</aside>

<div class="workspace">
  <header>
    <h1>Two-Stage Market-Preserving OPF Control Selection &mdash; AC Sensitivity vs. GNN-Grad vs. GNN-SHAP vs. Global GNN-SHAP</h1>
    <div class="meta-pills" id="metaPills"></div>
  </header>

  <div class="toolbar">
    <span class="sc-label">Load Scenario</span>
    <div class="sc-btns" id="scBtns"></div>
  </div>

  <main id="main">
    <!-- TAB 0: Overview -->
    <section id="tab-overview">
      <div class="grid-4" id="ovSummaryCards"></div>
      <div class="card" id="cardMethodDiag">
        <div class="card-head">
          <h3>Methodology Workflow Overview &mdash; Two-Stage Market-Preserving GNN &amp; Equal-Budget OPF</h3>
        </div>
        <div id="methodDiagSvg"></div>
        <div class="card-dl-footer">
          <div class="dl-wrap">
            <button class="dl-trigger" title="Download figure" aria-label="Download figure" onclick="toggleDlPopup(this, event)"><span class="dl-ico"></span></button>
            <div class="dl-popup">
              <button onclick="closeDlPopups(); downloadChart('cardMethodDiag', 'fig_methodology_diagram', 'png', false)">PNG</button>
              <button onclick="closeDlPopups(); downloadChart('cardMethodDiag', 'fig_methodology_diagram', 'pdf', false)">PDF</button>
            </div>
          </div>
        </div>
      </div>
    </section>

    <!-- TAB 1: Selection Comparison -->
    <section id="tab-cmp" class="hidden">
      <div class="sub-nav">
        <div style="display:flex; flex-wrap:wrap; align-items:center; gap:8px;">
          <span class="sub-nav-label">Comparison view</span>
          <div class="btn-group" id="cmpSubTabs">
            <button class="active" data-sub="overview">Overview &amp; Cross-Load</button>
            <button data-sub="charts">Cost &amp; Violation Charts</button>
            <button data-sub="effort">Effort &amp; Surrogate</button>
            <button data-sub="rounds">Round-by-Round Table</button>
          </div>
        </div>
        <button type="button" class="toggle-switch-btn active" id="toggleAllControlsBtn" aria-pressed="true" title="Toggle comparison with the full-space All Controls AC-OPF baseline">
          <span>Include All Controls</span>
          <span class="toggle-track"><span class="toggle-thumb"></span></span>
        </button>
      </div>

      <!-- SUB-TAB 1A: Overview -->
      <div id="cmp-overview">
        <div class="grid-4" id="kpiCards"></div>
        <div class="card">
          <div class="card-head">
            <h3 id="crossTableTitle">Cross-Load Summary: Two-Stage Clearance, Frozen Pg &amp; Cost</h3>
          </div>
          <div style="overflow-x:auto"><table id="crossTable"></table></div>
          <div class="card-dl-footer">
            <div class="dl-wrap">
              <button class="dl-trigger" title="Download table" aria-label="Download table" onclick="toggleDlPopup(this, event)"><span class="dl-ico"></span></button>
              <div class="dl-popup">
                <button onclick="closeDlPopups(); downloadTableTxt('crossTable', 'table_cross_load_summary')">TXT</button>
              </div>
            </div>
          </div>
        </div>
      </div>

      <!-- SUB-TAB 1B: Cost & Violation Charts -->
      <div id="cmp-charts" class="hidden">
        <div class="grid-2">
          <div class="card" id="cardCost">
            <div class="card-head">
              <h3>Generation Cost Across Two-Stage Rounds &amp; Reference</h3>
            </div>
            <div class="round-bar" id="costRoundToggle"></div>
            <div id="chartCost"></div>
            <div class="card-dl-footer">
              <div class="dl-wrap">
                <button class="dl-trigger" title="Download figure" aria-label="Download figure" onclick="toggleDlPopup(this, event)"><span class="dl-ico"></span></button>
                <div class="dl-popup">
                  <button onclick="closeDlPopups(); downloadChart('cardCost', 'fig_generation_cost_rounds', 'png')">PNG</button>
                  <button onclick="closeDlPopups(); downloadChart('cardCost', 'fig_generation_cost_rounds', 'pdf')">PDF</button>
                </div>
              </div>
            </div>
          </div>
          <div class="card" id="cardVio">
            <div class="card-head">
              <h3>Two-Stage Violation Relief Trajectory (Stage 1 V/T/Qsh &rarr; Stage 2 +Pg)</h3>
            </div>
            <div class="round-bar" id="vioMethodToggle"></div>
            <div id="chartVio"></div>
            <div class="card-dl-footer">
              <div class="dl-wrap">
                <button class="dl-trigger" title="Download figure" aria-label="Download figure" onclick="toggleDlPopup(this, event)"><span class="dl-ico"></span></button>
                <div class="dl-popup">
                  <button onclick="closeDlPopups(); downloadChart('cardVio', 'fig_violation_relief_trajectory', 'png')">PNG</button>
                  <button onclick="closeDlPopups(); downloadChart('cardVio', 'fig_violation_relief_trajectory', 'pdf')">PDF</button>
                </div>
              </div>
            </div>
          </div>
        </div>
      </div>

      <!-- SUB-TAB 1C: Effort & Surrogate -->
      <div id="cmp-effort" class="hidden">
        <div class="grid-2">
          <div class="card" id="cardEffort">
            <div class="card-head">
              <h3>Cumulative AC Power Flows &amp; Runtime by Method</h3>
            </div>
            <div class="round-bar" id="effortModeToggle"></div>
            <div id="chartEffort"></div>
            <div class="card-dl-footer">
              <div class="dl-wrap">
                <button class="dl-trigger" title="Download figure" aria-label="Download figure" onclick="toggleDlPopup(this, event)"><span class="dl-ico"></span></button>
                <div class="dl-popup">
                  <button onclick="closeDlPopups(); downloadChart('cardEffort', 'fig_cumulative_effort', 'png')">PNG</button>
                  <button onclick="closeDlPopups(); downloadChart('cardEffort', 'fig_cumulative_effort', 'pdf')">PDF</button>
                </div>
              </div>
            </div>
          </div>
          <div class="card">
            <div class="card-head">
              <h3>Unified Surrogate Quality (Hold-Out R&sup2;)</h3>
            </div>
            <div id="surrogateBox"></div>
            <div class="card-dl-footer">
              <div class="dl-wrap">
                <button class="dl-trigger" title="Download table" aria-label="Download table" onclick="toggleDlPopup(this, event)"><span class="dl-ico"></span></button>
                <div class="dl-popup">
                  <button onclick="closeDlPopups(); downloadTableTxt('surrogateTable', 'table_surrogate_quality')">TXT</button>
                </div>
              </div>
            </div>
          </div>
        </div>
      </div>

      <!-- SUB-TAB 1D: Round-by-Round Table -->
      <div id="cmp-rounds" class="hidden">
        <div class="card">
          <div class="card-head">
            <h3>Round-by-Round Two-Stage Selection Details</h3>
          </div>
          <div class="controls-bar" style="margin-bottom:10px;">
            <div class="ctrl-group">
              <label>Filter by method</label>
              <div class="btn-group" id="roundMethodFilter">
                <button class="active" data-val="all">All methods</button>
                <button data-val="exact">AC Sensitivity</button>
                <button data-val="grad">GNN-Grad</button>
                <button data-val="shap">GNN-SHAP</button>
                <button data-val="gshap">Global GNN-SHAP</button>
                <button data-val="all_ctrl" id="roundFilterAllCtrl">All controls</button>
              </div>
            </div>
            <div class="ctrl-group">
              <label>Filter by round</label>
              <div class="btn-group" id="roundNumFilter"></div>
            </div>
          </div>
          <div style="overflow-x:auto"><table id="roundTable"></table></div>
          <div class="card-dl-footer">
            <div class="dl-wrap">
              <button class="dl-trigger" title="Download table" aria-label="Download table" onclick="toggleDlPopup(this, event)"><span class="dl-ico"></span></button>
              <div class="dl-popup">
                <button onclick="closeDlPopups(); downloadTableTxt('roundTable', 'table_round_by_round_selection')">TXT</button>
              </div>
            </div>
          </div>
        </div>
      </div>
    </section>

    <!-- TAB 2: SHAP Importance (Global ranking + Local ranking) -->
    <section id="tab-shap" class="hidden">
     <div id="shap-global">
      <div class="card">
        <div class="controls-bar">
          <div class="ctrl-group">
            <label>Importance target</label>
            <div class="btn-group" id="shapTargetBtns">
              <button class="active" data-val="comb">Combined (security + cost)</button>
              <button data-val="viol">Violation index</button>
              <button data-val="cost">Generation cost</button>
            </div>
          </div>
          <div class="ctrl-group">
            <label>Top controls shown</label>
            <div class="btn-group" id="shapTopBtns">
              <button class="active" data-val="top12">Top 12</button>
              <button data-val="top16">Top 16</button>
              <button data-val="all" id="btnTopAll">All</button>
            </div>
          </div>
          <div class="ctrl-group">
            <label>Control type</label>
            <div class="btn-group" id="shapTypeBtns"></div>
          </div>
        </div>
      </div>

      <div class="grid-2">
        <div class="card" id="cardShapBar">
          <div class="card-head">
            <h3 id="shapBarTitle">Mean |GNN-SHAP| Importance Share (%)</h3>
          </div>
          <div id="shapBarSvg"></div>
          <div class="card-dl-footer">
            <div class="dl-wrap">
              <button class="dl-trigger" title="Download figure" aria-label="Download figure" onclick="toggleDlPopup(this, event)"><span class="dl-ico"></span></button>
              <div class="dl-popup">
                <button onclick="closeDlPopups(); downloadChart('cardShapBar', 'fig_gnn_shap_importance', 'png')">PNG</button>
                <button onclick="closeDlPopups(); downloadChart('cardShapBar', 'fig_gnn_shap_importance', 'pdf')">PDF</button>
              </div>
            </div>
          </div>
        </div>
        <div class="card" id="cardShapBee">
          <div class="card-head">
            <h3 id="shapBeeTitle">GNN-SHAP Summary (Beeswarm)</h3>
          </div>
          <div id="shapBeeSvg"></div>
          <div class="legend">
            <span class="legend-item"><span class="dot" style="background:rgb(43,108,176)"></span> Low normalized setting</span>
            <span class="legend-item"><span class="dot" style="background:rgb(217,72,15)"></span> High normalized setting</span>
          </div>
          <div class="card-dl-footer">
            <div class="dl-wrap">
              <button class="dl-trigger" title="Download figure" aria-label="Download figure" onclick="toggleDlPopup(this, event)"><span class="dl-ico"></span></button>
              <div class="dl-popup">
                <button onclick="closeDlPopups(); downloadChart('cardShapBee', 'fig_gnn_shap_beeswarm', 'png')">PNG</button>
                <button onclick="closeDlPopups(); downloadChart('cardShapBee', 'fig_gnn_shap_beeswarm', 'pdf')">PDF</button>
              </div>
            </div>
          </div>
        </div>
      </div>
     </div>
     <div id="shap-local" class="hidden"></div>
    </section>

    <!-- TAB 3: Voltage Profile -->
    <section id="tab-volt" class="hidden">
      <div class="card" id="voltCard">
        <div class="card-head">
          <h3>Bus Voltage Profile Across Methods</h3>
          <div id="voltToggles"></div>
        </div>
        <div id="voltSvg"></div>
        <div class="card-dl-footer">
          <div class="dl-wrap">
            <button class="dl-trigger" title="Download figure" aria-label="Download figure" onclick="toggleDlPopup(this, event)"><span class="dl-ico"></span></button>
            <div class="dl-popup">
              <button onclick="closeDlPopups(); downloadChart('voltCard', 'fig_voltage_profile', 'png')">PNG</button>
              <button onclick="closeDlPopups(); downloadChart('voltCard', 'fig_voltage_profile', 'pdf')">PDF</button>
            </div>
          </div>
        </div>
      </div>
    </section>

    <!-- TAB 4: Violations & Variations -->
    <section id="tab-viovar" class="hidden">
      <div class="card" id="vvCard">
        <div class="card-head">
          <h3 id="vvChartTitle">Violations &amp; Variations</h3>
        </div>
        <div class="controls-bar" style="margin-bottom:10px;">
          <div class="ctrl-group">
            <label>View mode</label>
            <div class="btn-group" id="vvModeBtns">
              <button class="active" data-val="vio">Violations</button>
              <button data-val="ctrl">Control &Delta;</button>
              <button data-val="volt_dev">Bus &Delta;V</button>
            </div>
          </div>
          <div class="ctrl-group">
            <label>Method</label>
            <div class="btn-group" id="vvMethodBtns">
              <button class="active" data-val="exact">AC Sensitivity</button>
              <button data-val="grad">GNN-Grad</button>
              <button data-val="shap">GNN-SHAP</button>
              <button data-val="gshap">Global GNN-SHAP</button>
            </div>
          </div>
          <div class="ctrl-group">
            <label>Round</label>
            <div class="btn-group" id="vvRoundBtns"></div>
          </div>
          <div class="ctrl-group" id="vvDeltaRefGroup">
            <label>&Delta; reference</label>
            <div class="btn-group" id="vvDeltaRefBtns">
              <button class="active" data-val="start">vs Start (x0)</button>
              <button data-val="prev">vs Prev round</button>
            </div>
          </div>
          <div class="ctrl-group" id="vvScaleGroup">
            <label>Delta units</label>
            <div class="btn-group" id="vvScaleBtns">
              <button class="active" data-val="pct">% span</button>
              <button data-val="phys">Physical</button>
            </div>
          </div>
          <div class="ctrl-group">
            <label>Filter</label>
            <div class="btn-group" id="vvTypeBtns"></div>
          </div>
          <div class="ctrl-group">
            <label>Top shown</label>
            <div class="btn-group" id="vvTopBtns">
              <button data-val="15">15</button>
              <button class="active" data-val="30">30</button>
              <button data-val="all">All</button>
            </div>
          </div>
        </div>
        <div id="vvFallbackNote" class="vv-note hidden"></div>
        <div id="vvSummaryBar" class="vv-summary"></div>
        <div id="vvBarSvg"></div>
        <div id="vvLegend" class="legend"></div>
        <div class="card-dl-footer">
          <div class="dl-wrap">
            <button class="dl-trigger" title="Download figure" aria-label="Download figure" onclick="toggleDlPopup(this, event)"><span class="dl-ico"></span></button>
            <div class="dl-popup">
              <button onclick="closeDlPopups(); downloadChart('vvCard', 'fig_violations_variations', 'png')">PNG</button>
              <button onclick="closeDlPopups(); downloadChart('vvCard', 'fig_violations_variations', 'pdf')">PDF</button>
            </div>
          </div>
        </div>
      </div>
    </section>

    <!-- TAB 5: Method Description -->
    <section id="tab-method" class="hidden">
      <div class="card">
        <h2>Two-Stage Wholesale Market-Preserving OPF Control Selection &mdash; Rated IEEE 300-Bus System</h2>
        <p style="color:#334155; margin-top:4px;">
          To preserve the wholesale electricity market merit-order dispatch (<code>pandapower.rundcopp</code>), generator active powers (P<sub>g</sub>) are
          <strong>strictly frozen at the market schedule x<sub>0</sub></strong> during <strong>Stage 1</strong> while voltage, tap, and shunt controls
          (V<sub>g</sub>, T, Q<sub>sh</sub>) are unlocked round by round until violations clear or all 226 non-P<sub>g</sub> controls are exhausted.
          Only if AC violations still remain after Stage 1 does <strong>Stage 2</strong> unlock the most important P<sub>g</sub> controls incrementally,
          keeping the remaining generators frozen at their market schedule.
        </p>
        <div class="method-grid">
          <div class="method-box" style="border-left-color: var(--exact);">
            <h3 style="color:var(--exact)">1. AC Sensitivity (Baseline)</h3>
            <p style="font-size:0.86rem; margin:0;">
              Finite-difference sensitivities (&plusmn;2% step) of violated constraints (V, Q, thermal) computed directly from real AC power flows.
            </p>
          </div>
          <div class="method-box" style="border-left-color: var(--grad);">
            <h3 style="color:var(--grad)">2. GNN-Grad (Autograd)</h3>
            <p style="font-size:0.86rem; margin:0;">
              Autograd derivatives |&part;v&#770;<sub>c</sub> / &part;u<sub>j</sub>| of the unified load-aware physics-aware GNN node-violation heads
              averaged near <em>x</em> &mdash; 0 scoring AC power flows.
            </p>
          </div>
          <div class="method-box" style="border-left-color: var(--shap);">
            <h3 style="color:var(--shap)">3. GNN-SHAP (Local GradientSHAP)</h3>
            <p style="font-size:0.86rem; margin:0;">
              Balanced local <code>GradientExplainer</code> across voltage, gen-Q, and thermal rows with GNN-Grad fill &mdash; 0 scoring AC power flows,
              logging per-violation SHAP rankings.
            </p>
          </div>
          <div class="method-box" style="border-left-color: var(--gshap);">
            <h3 style="color:var(--gshap)">4. Global GNN-SHAP</h3>
            <p style="font-size:0.86rem; margin:0;">
              Class-partitioned global Sobol <code>GradientExplainer</code> violation ranking across the operating envelope &mdash; 0 per-round scoring cost.
            </p>
          </div>
        </div>
      </div>
      <div class="card">
        <h3>Wholesale Anchoring, Two-Stage Schedule &amp; Safeguards</h3>
        <ul style="font-size:0.88rem; color:#334155; padding-left:20px; margin:6px 0;">
          <li><strong>Rated Network &amp; Merit-Order Start:</strong> Branch thermal limits are enforced (<span id="methodRatings">1.3&times; nominal flow, 50 MVA floor</span>), and base active power is initialized at the merit-order DC-OPF schedule.</li>
          <li><strong>Stage 1 Rounds (P<sub>g</sub> frozen):</strong> Non-P<sub>g</sub> controls {V<sub>g</sub>, T, Q<sub>sh</sub>} are unlocked in rounds [<span id="methodS1">40, 80, 106</span>] (up to all 226). Methods clearing in Stage 1 finish with 0 MW P<sub>g</sub> shift.</li>
          <li><strong>Stage 2 Rounds (top P<sub>g</sub> only if needed):</strong> Only when violations remain after all 226 V/T/Q<sub>sh</sub> controls are active are top-ranked P<sub>g</sub> unlocked in rounds [<span id="methodS2">15, 15</span>], preserving merit order on the remaining frozen units.</li>
          <li><strong>Thermal-Aware Guard &amp; Soft Rescue:</strong> Each round optimizes via warm-started SLSQP (<code>maxiter = <span id="methodMaxit">22</span></code>) guarded against thermal regressions, with bounded L-BFGS-B soft refinement if SLSQP stalls.</li>
          <li><strong>All Controls Comparison:</strong> Full-space equal-PF AC-OPF over all <span id="methodCtrlCount">294</span> controls, toggleable ON/OFF in <em>Selection comparison</em>.</li>
        </ul>
      </div>
    </section>

    <!-- TAB 6: GitHub Repo -->
    <section id="tab-github" class="hidden">
      <div class="card">
        <h3>Source Code &amp; Reproducibility Repository</h3>
        <p style="font-size:0.88rem;color:#334155">Access the study scripts, configuration, and documentation on GitHub:</p>
        <p><a href="__GITHUB_URL__" target="_blank" rel="noopener noreferrer">__GITHUB_URL__</a></p>
      </div>
    </section>
  </main>
</div>

<div class="tooltip" id="tooltip"></div>

<script>
const DATA = __SAFE_JSON__;
const COMPILED_METHOD_PDF_B64 = "__METHOD_PDF_B64__";
const METHODS = ["exact", "grad", "shap", "gshap"];
const MODE_LABELS = { exact: "AC Sensitivity", grad: "GNN-Grad", shap: "GNN-SHAP", gshap: "Global GNN-SHAP" };
const SHORT_LABELS = { exact: "AC Sens", grad: "Grad", shap: "L-SHAP", gshap: "G-SHAP" };
const MODE_COLORS = { exact: "#1f2937", grad: "#2563eb", shap: "#0f7b8a", gshap: "#7c3aed", all: "#6b7280", bad: "#b3382c" };
const DL_SVG_ICON = `<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.6"><path d="M8 2v8m0 0l-3-3m3 3l3-3M3 12.5h10"/></svg>`;

let curTab = "overview";
let curShapSub = "global";
let curSc = 0;
let curCmpSub = "overview";
let costRoundSel = "all";
let includeAllControls = true;
let vioShow = { exact: true, grad: true, shap: true, gshap: true, all: true };
let effortMode = "final";
let roundMethodSel = "all";
let roundNumSel = "all";
let shapTarget = "comb";
let shapTop = "top12";
let shapType = "all";
let voltShow = { start: true, best: true, exact: false, grad: false, p_shap: false, gshap: false, all: false };
let vvMode = "vio";
let vvMethod = "exact";
let vvRound = "start";
let vvDeltaRef = "start";
let vvScale = "pct";
let vvType = "all";
let vvTop = "30";

function fmtNum(v, d = 1) {
  if (v === null || v === undefined || Number.isNaN(Number(v))) return "-";
  return Number(v).toLocaleString(undefined, { minimumFractionDigits: d, maximumFractionDigits: d });
}
function fmtInt(v) {
  if (v === null || v === undefined || Number.isNaN(Number(v))) return "-";
  return Math.round(Number(v)).toLocaleString();
}
function fmtSigned(v, d = 2) {
  const n = Number(v);
  if (!Number.isFinite(n)) return "-";
  return (n > 0 ? "+" : "") + n.toFixed(d);
}
function recRoundNum(rec) {
  if (!rec) return 0;
  return rec.round_num !== undefined ? Number(rec.round_num) : (Number(rec.round || 0) + 1);
}
function scTitle(s) { return `${s.scale}\u00d7 (${fmtNum(s.load_mw, 1)} MW)`; }
function showTip(ev, html) {
  const tip = document.getElementById("tooltip");
  tip.innerHTML = html;
  tip.style.display = "block";
  tip.style.left = Math.min(window.innerWidth - 330, ev.clientX + 12) + "px";
  tip.style.top = Math.min(window.innerHeight - 130, ev.clientY + 12) + "px";
}
function hideTip() { document.getElementById("tooltip").style.display = "none"; }
function closeDlPopups() { document.querySelectorAll(".dl-popup.open").forEach(p => p.classList.remove("open")); }
function toggleDlPopup(btn, ev) {
  ev.stopPropagation();
  const pop = btn.nextElementSibling;
  const wasOpen = pop && pop.classList.contains("open");
  closeDlPopups();
  if (pop && !wasOpen) pop.classList.add("open");
}
document.addEventListener("click", closeDlPopups);

function triggerDownload(href, filename) {
  const a = document.createElement("a");
  a.href = href; a.download = filename;
  document.body.appendChild(a); a.click(); a.remove();
}
function downloadTableTxt(tableId, baseName) {
  const tbl = document.getElementById(tableId);
  if (!tbl) return;
  const lines = Array.from(tbl.querySelectorAll("tr")).map(tr =>
    Array.from(tr.querySelectorAll("th,td")).map(td => td.innerText.replace(/\s+/g, " ").trim()).join("\t")
  );
  const blob = new Blob([lines.join("\n") + "\n"], { type: "text/plain;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  triggerDownload(url, `${baseName}.txt`);
  setTimeout(() => URL.revokeObjectURL(url), 2000);
}
function downloadChart(cardId, baseName, fmt) {
  const card = document.getElementById(cardId);
  if (!card) return;
  const svgEl = card.querySelector("svg");
  if (!svgEl) return;
  const clone = svgEl.cloneNode(true);
  if (!clone.getAttribute("xmlns")) clone.setAttribute("xmlns", "http://www.w3.org/2000/svg");
  const svgStr = new XMLSerializer().serializeToString(clone);
  if (fmt === "pdf" && cardId === "cardMethodDiag" && COMPILED_METHOD_PDF_B64) {
    triggerDownload(`data:application/pdf;base64,${COMPILED_METHOD_PDF_B64}`, `${baseName}.pdf`);
    return;
  }
  const blob = new Blob([svgStr], { type: "image/svg+xml;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  if (fmt === "pdf") {
    const w = window.open("", "_blank");
    if (w) { w.document.write(`<html><head><title>${baseName}</title></head><body style="margin:0">${svgStr}</body></html>`); w.document.close(); w.print(); }
    setTimeout(() => URL.revokeObjectURL(url), 2000);
    return;
  }
  const img = new Image();
  img.onload = () => {
    const vb = (svgEl.getAttribute("viewBox") || "").split(/\s+/).map(Number);
    const w = vb.length === 4 && vb[2] > 0 ? vb[2] * 2 : (img.naturalWidth || 900) * 2;
    const h = vb.length === 4 && vb[3] > 0 ? vb[3] * 2 : (img.naturalHeight || 400) * 2;
    const canvas = document.createElement("canvas");
    canvas.width = w; canvas.height = h;
    const ctx = canvas.getContext("2d");
    ctx.fillStyle = "#ffffff"; ctx.fillRect(0, 0, w, h); ctx.drawImage(img, 0, 0, w, h);
    triggerDownload(canvas.toDataURL("image/png"), `${baseName}.png`);
    URL.revokeObjectURL(url);
  };
  img.src = url;
}

function init() {
  document.querySelectorAll(".dl-ico").forEach(el => { el.innerHTML = DL_SVG_ICON; });
  const m = DATA.meta || {};
  document.getElementById("sbBrandSub").textContent = `IEEE ${m.n_buses || 300}-Bus \u00b7 Market-Preserving`;
  const setTxt = (id, v) => { const el = document.getElementById(id); if (el) el.textContent = v; };
  setTxt("methodCtrlCount", m.n_controls || 294);
  setTxt("methodMaxit", m.maxit || 22);
  setTxt("methodS1", (m.stage1_rounds || [40, 80, 106]).join(", "));
  setTxt("methodS2", (m.stage2_rounds || [15, 15]).join(", "));
  if (m.ratings) setTxt("methodRatings", `${m.ratings.margin}\u00d7 nominal flow, ${m.ratings.floor_mva} MVA floor`);
  document.getElementById("metaPills").innerHTML = [
    `${m.case || "IEEE 300-bus"}`,
    `${m.n_controls || 294} controls`,
    `Market DC-OPF start`,
    `S1: ${(m.stage1_rounds || []).join(",")} (Pg frozen)`,
    `S2: ${(m.stage2_rounds || []).join(",")} (+Pg)`,
  ].map(p => `<span class="pill">${p}</span>`).join("");

  const scBtns = document.getElementById("scBtns");
  scBtns.innerHTML = (DATA.scenarios || []).map((s, i) =>
    `<button class="${i === 0 ? 'active' : ''}" data-i="${i}">${scTitle(s)}</button>`
  ).join("");
  scBtns.querySelectorAll("button").forEach(b => b.onclick = () => {
    curSc = Number(b.dataset.i);
    scBtns.querySelectorAll("button").forEach((x, idx) => x.classList.toggle("active", idx === curSc));
    vvRound = "start";
    renderAll();
  });

  document.querySelectorAll("#mainTabs .sb-btn").forEach(btn => {
    btn.onclick = () => {
      curTab = btn.dataset.tab;
      document.querySelectorAll("#mainTabs .sb-btn").forEach(x => x.classList.toggle("active", x === btn));
      document.getElementById("shapSubTabs").classList.toggle("hidden", curTab !== "shap");
      document.querySelectorAll("main > section").forEach(sec => sec.classList.add("hidden"));
      document.getElementById(`tab-${curTab}`).classList.remove("hidden");
      renderAll();
    };
  });

  document.querySelectorAll("#shapSubTabs button").forEach(btn => {
    btn.onclick = () => {
      curShapSub = btn.dataset.shapsub;
      document.querySelectorAll("#shapSubTabs button").forEach(x => x.classList.toggle("active", x === btn));
      document.getElementById("shap-global").classList.toggle("hidden", curShapSub !== "global");
      document.getElementById("shap-local").classList.toggle("hidden", curShapSub !== "local");
      renderShap();
    };
  });

  document.querySelectorAll("#cmpSubTabs button").forEach(btn => {
    btn.onclick = () => {
      curCmpSub = btn.dataset.sub;
      document.querySelectorAll("#cmpSubTabs button").forEach(x => x.classList.toggle("active", x === btn));
      ["overview", "charts", "effort", "rounds"].forEach(sub => {
        document.getElementById(`cmp-${sub}`).classList.toggle("hidden", sub !== curCmpSub);
      });
      renderComparison();
    };
  });

  const allCtrlBtn = document.getElementById("toggleAllControlsBtn");
  if (allCtrlBtn) {
    allCtrlBtn.onclick = () => {
      includeAllControls = !includeAllControls;
      allCtrlBtn.classList.toggle("active", includeAllControls);
      allCtrlBtn.setAttribute("aria-pressed", String(includeAllControls));
      const rfAll = document.getElementById("roundFilterAllCtrl");
      if (rfAll) rfAll.classList.toggle("hidden", !includeAllControls);
      if (!includeAllControls && roundMethodSel === "all_ctrl") roundMethodSel = "all";
      renderComparison();
    };
  }

  document.querySelectorAll("#roundMethodFilter button").forEach(b => b.onclick = () => {
    roundMethodSel = b.dataset.val;
    document.querySelectorAll("#roundMethodFilter button").forEach(x => x.classList.toggle("active", x === b));
    renderRoundTable(DATA.scenarios[curSc]);
  });

  document.querySelectorAll("#shapTargetBtns button").forEach(b => b.onclick = () => {
    shapTarget = b.dataset.val;
    document.querySelectorAll("#shapTargetBtns button").forEach(x => x.classList.toggle("active", x === b));
    renderShap();
  });

  document.querySelectorAll("#shapTopBtns button").forEach(b => b.onclick = () => {
    shapTop = b.dataset.val;
    document.querySelectorAll("#shapTopBtns button").forEach(x => x.classList.toggle("active", x === b));
    renderShap();
  });

  document.getElementById("vvModeBtns").querySelectorAll("button").forEach(b => b.onclick = () => {
    vvMode = b.dataset.val; vvType = "all";
    document.getElementById("vvModeBtns").querySelectorAll("button").forEach(x => x.classList.toggle("active", x.dataset.val === vvMode));
    renderVioVar();
  });
  document.getElementById("vvMethodBtns").querySelectorAll("button").forEach(b => b.onclick = () => {
    vvMethod = b.dataset.val;
    document.getElementById("vvMethodBtns").querySelectorAll("button").forEach(x => x.classList.toggle("active", x.dataset.val === vvMethod));
    renderVioVar();
  });
  document.getElementById("vvDeltaRefBtns").querySelectorAll("button").forEach(b => b.onclick = () => {
    vvDeltaRef = b.dataset.val;
    document.getElementById("vvDeltaRefBtns").querySelectorAll("button").forEach(x => x.classList.toggle("active", x.dataset.val === vvDeltaRef));
    renderVioVar();
  });
  document.getElementById("vvScaleBtns").querySelectorAll("button").forEach(b => b.onclick = () => {
    vvScale = b.dataset.val;
    document.getElementById("vvScaleBtns").querySelectorAll("button").forEach(x => x.classList.toggle("active", x.dataset.val === vvScale));
    renderVioVar();
  });
  document.getElementById("vvTopBtns").querySelectorAll("button").forEach(b => b.onclick = () => {
    vvTop = b.dataset.val;
    document.getElementById("vvTopBtns").querySelectorAll("button").forEach(x => x.classList.toggle("active", x.dataset.val === vvTop));
    renderVioVar();
  });

  renderAll();
}

function renderAll() {
  const s = DATA.scenarios[curSc];
  if (curTab === "overview") renderOverview();
  else if (curTab === "cmp") renderComparison();
  else if (curTab === "shap") renderShap();
  else if (curTab === "volt") renderVolt(s);
  else if (curTab === "viovar") renderVioVar();
}

function renderOverview() {
  const m = DATA.meta || {};
  const s = DATA.scenarios[curSc];
  const ap = s.adaptive_pricing || {};
  const mk = s.market || {};
  const th0 = (s.start.thermal || {}).n_over || 0;
  const bestFin = METHODS.map(k => {
    const arr = ap[k] || [];
    const r = arr[arr.length - 1];
    return r ? { mode: k, vio: r.vio, th: (r.th || {}).n_over || 0, frozen: r.pg_frozen, shift: r.shift_mw } : null;
  }).filter(Boolean).sort((a, b) => a.vio - b.vio || a.shift - b.shift)[0];

  const ovCards = [
    {
      t: "Market-Anchored Start x0",
      v: `${s.start.vio} viol (${th0} th)`,
      s: mk.used ? `rundcopp: ${fmtNum(s.start.cost, 0)} $/h (${mk.n_pg_moved}/${s.n_pg} Pg vs cal.)` : `Cost: ${fmtNum(s.start.cost, 0)} $/h`
    },
    {
      t: "Unified GNN Hold-Out R\u00b2",
      v: `Viol ${s.r2.viol} \u00b7 Cost ${s.r2.cost}`,
      s: `Trained once on ${fmtInt((m.unified_surrogate || {}).n_train || m.samples)} samples`
    },
    {
      t: "Best Subset Violation Relief",
      v: bestFin ? `${MODE_LABELS[bestFin.mode]} (${bestFin.vio} vio)` : "-",
      s: bestFin ? `Thermal: ${bestFin.th} | ${bestFin.frozen}/${s.n_pg} Pg frozen | ${fmtNum(bestFin.shift, 0)} MW shift` : ""
    },
    {
      t: "Two-Stage Control Budget",
      v: `S1: ${s.n_vg + s.n_t + s.n_q} V/T/Qsh`,
      s: `Pg frozen in S1; S2 unlocks [${(m.stage2_rounds || []).join(",")}] top Pg only if needed`
    }
  ];
  document.getElementById("ovSummaryCards").innerHTML = ovCards.map(c =>
    `<div class="card" style="margin-bottom:0"><div class="kpi-title">${c.t}</div><div class="kpi-val">${c.v}</div><div class="kpi-sub">${c.s}</div></div>`
  ).join("");

  const W = 980, H = 760;
  function box(x, y, w, h, fill, stroke, lines, titleCol = "#0f172a") {
    let out = `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="6" fill="${fill}" stroke="${stroke}" stroke-width="1.6"/>`;
    const lh = 15, startY = y + (h - (lines.length - 1) * lh) / 2 + 4;
    lines.forEach((ln, idx) => {
      out += `<text x="${x + w / 2}" y="${startY + idx * lh}" text-anchor="middle" font-size="${idx === 0 ? 11.2 : 10.2}" font-weight="${idx === 0 ? 600 : 400}" fill="${idx === 0 ? titleCol : '#1e293b'}">${ln}</text>`;
    });
    return out;
  }
  const arr = (d, cls = "arrDark", col = "#475569", dash = "") =>
    `<path d="${d}" fill="none" stroke="${col}" stroke-width="1.5"${dash ? ` stroke-dasharray="${dash}"` : ""} marker-end="url(#${cls})"/>`;
  const scList = DATA.scenarios.map(x => `${Number(x.scale).toFixed(1)}\u00d7`).join(", ");
  const s1Txt = (m.stage1_rounds || [40, 80, 106]).join(", ");
  const s2Txt = (m.stage2_rounds || [15, 15]).join(", ");

  document.getElementById("methodDiagSvg").innerHTML = `<svg viewBox="0 0 ${W} ${H}" xmlns="http://www.w3.org/2000/svg" font-family="-apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif">
    <defs>
      <marker id="arrDark" markerWidth="8" markerHeight="6" refX="7" refY="3" orient="auto"><polygon points="0 0, 8 3, 0 6" fill="#475569"/></marker>
      <marker id="arrGreen" markerWidth="8" markerHeight="6" refX="7" refY="3" orient="auto"><polygon points="0 0, 8 3, 0 6" fill="#15803d"/></marker>
    </defs>
    <rect x="0" y="0" width="${W}" height="${H}" fill="#ffffff"/>
    <rect x="28" y="14" width="924" height="170" rx="10" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.4" stroke-dasharray="6,4"/>
    ${box(190, 26, 600, 34, "#dbeafe", "#1d4ed8", ["Phase 1: Rated Grid, Wholesale Merit-Order Dispatch (rundcopp) &amp; Multi-Load Sampling"], "#1e3a8a")}
    ${box(46, 88, 272, 78, "#ccfbf1", "#0f766e", [`Rated IEEE ${m.n_buses || 300}-Bus Grid`, `Scales: ${scList}`, `${s.n_pg || 68} Pg (market) + ${s.n_vg + s.n_t + s.n_q || 226} {Vg, T, Qsh}`])}
    ${box(354, 88, 272, 78, "#ccfbf1", "#0f766e", ["Market-Anchored Start &amp; Sobol", "Merit-order DC-OPF x0 + Stage-1/2", "Frozen-Pg &amp; \u0394Load samples"])}
    ${box(662, 88, 272, 78, "#ccfbf1", "#0f766e", ["Multi-Load AC-PF Dataset", "Newton\u2013Raphson (pandapower)", "Logs [x, s], cost, v_idx, Vm, Z_aux"])}
    ${arr("M490,60 L490,86")}
    ${arr("M490,60 L490,72 L182,72 L182,86")}
    ${arr("M490,60 L490,72 L798,72 L798,86")}
    ${arr("M318,127 L352,127")}
    ${arr("M626,127 L660,127")}

    <!-- Phase 2 -->
    <rect x="28" y="200" width="924" height="170" rx="10" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.4" stroke-dasharray="6,4"/>
    ${box(190, 212, 600, 34, "#dbeafe", "#1d4ed8", ["Phase 2: Unified Load-Aware Physics-Informed GNN Surrogate (Trained Once)"], "#1e3a8a")}
    ${box(46, 274, 272, 78, "#ffedd5", "#c2410c", ["Dynamic Load &amp; Physical Encoding", "Scaled loads (Pd, Qd), \u0394Load = s \u2212 1", "log-kV, Qc, thermal stress, bounds"])}
    ${box(354, 274, 272, 78, "#ffedd5", "#c2410c", ["Unified Physics-Aware GNN", `${m.gnn_layers || 6} layers (d=${m.gnn_hidden || 64}) over`, "1/|z_ij|-weighted graph &amp; trafos"])}
    ${box(662, 274, 272, 78, "#ffedd5", "#c2410c", ["Dual Physics Heads &amp; Checkpoint", "Cost C\u0302 (known Pg/slack) &amp; v\u0302_idx", "Node aux V\u0302m, \u0394V, \u0394Q, th \u2192 .pt"])}
    <!-- Transition 1 -> 2 -->
    ${arr("M490,166 L490,210")}
    ${arr("M798,166 L798,192 L490,192 L490,210")}

    ${arr("M490,246 L490,272")}
    ${arr("M490,246 L490,258 L182,258 L182,272")}
    ${arr("M490,246 L490,258 L798,258 L798,272")}
    ${arr("M318,313 L352,313")}
    ${arr("M626,313 L660,313")}

    <!-- Phase 3 -->
    <rect x="28" y="386" width="924" height="360" rx="10" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.4" stroke-dasharray="6,4"/>
    ${box(190, 398, 600, 34, "#dbeafe", "#1d4ed8", ["Phase 3: Two-Stage Market-Preserving Selection &amp; Equal-Budget OPF"], "#1e3a8a")}
    ${box(80, 460, 196, 74, "#e2e8f0", "#475569", ["1. AC Sensitivity", "Finite-diff AC-PFs", "(exact baseline)"])}
    ${box(288, 460, 196, 74, "#dbeafe", "#1d4ed8", ["2. GNN-Grad", "Surrogate autograd", "(0 scoring AC-PFs)"])}
    ${box(496, 460, 196, 74, "#cffafe", "#0e7490", ["3. GNN-SHAP (Local)", "Balanced GradientSHAP", "+ Grad fill (0 PFs)"])}
    ${box(704, 460, 196, 74, "#ede9fe", "#7c3aed", ["4. Global GNN-SHAP", "Global Sobol SHAP", "(0 per-round cost)"])}
    <!-- Transition 2 -> 3 -->
    ${arr("M490,352 L490,396")}
    ${arr("M798,352 L798,378 L490,378 L490,396")}

    ${arr("M490,432 L490,444 L178,444 L178,458")}
    ${arr("M490,432 L490,444 L386,444 L386,458")}
    ${arr("M490,432 L490,444 L594,444 L594,458")}
    ${arr("M490,432 L490,444 L802,444 L802,458")}
    
    ${box(134, 566, 712, 74, "#dcfce7", "#15803d", [
      "Two-Stage Market-Preserving Control Unlock + Warm-Started SLSQP / Soft Rescue",
      `Stage 1 (Pg frozen at market x0): unlocks {Vg, T, Qsh} in [${s1Txt}] until v=0 or all ${s.n_vg + s.n_t + s.n_q || 226} used`,
      `Stage 2 (only if v>0 after Stage 1): unlocks top-ranked Pg in [${s2Txt}], keeping other Pg frozen`
    ])}
    ${arr("M178,534 L178,550 L490,550 L490,564")}
    ${arr("M386,534 L386,550 L490,550 L490,564")}
    ${arr("M594,534 L594,550 L490,550 L490,564")}
    ${arr("M802,534 L802,550 L490,550 L490,564")}
    
    <!-- Warm-start feedback loop -->
    ${arr("M134,603 L52,603 L52,497 L78,497", "arrGreen", "#15803d", "5,4")}
    <text x="46" y="550" text-anchor="middle" font-size="9.5" fill="#166534" transform="rotate(-90 46 550)">Warm-start x (next round)</text>

    ${box(134, 662, 712, 70, "#f3e8ff", "#7e22ce", [
      "Equal-Round Evaluation &amp; Toggleable All-Controls Baseline",
      "Compares violations, thermal overload relief, Pg frozen count, MW shift, cost ($/h), &amp; PFs"
    ])}
    ${arr("M490,640 L490,660")}
  </svg>`;
}

function renderComparison() {
  const s = DATA.scenarios[curSc];
  if (curCmpSub === "overview") { renderKpis(s); renderCrossTable(s); }
  else if (curCmpSub === "charts") { renderCostChart(s); renderVioChart(s); }
  else if (curCmpSub === "effort") { renderEffortChart(s); renderSurrogateBox(s); }
  else if (curCmpSub === "rounds") { renderRoundTable(s); }
}

function renderKpis(s) {
  const ap = s.adaptive_pricing || {};
  const finList = METHODS.map(m => {
    const arr = ap[m] || [];
    const r = arr[arr.length - 1];
    return r ? { mode: m, cost: r.cost, vio: r.vio, th: (r.th || {}).n_over || 0, frozen: r.pg_frozen, shift: r.shift_mw, pfs: r.total_pfs } : null;
  }).filter(Boolean);
  const bestVio = finList.slice().sort((a, b) => a.vio - b.vio || a.shift - b.shift)[0];
  const minShift = finList.slice().sort((a, b) => a.shift - b.shift || a.vio - b.vio)[0];
  const allRun = (s.runs || []).find(r => r.kind === "all");

  const kpis = [
    { t: "Market Start x0", v: `${s.start.vio} viol`, s: `Thermal ${(s.start.thermal || {}).n_over || 0} | Cost ${fmtNum(s.start.cost, 0)} $/h` },
    { t: "Best Final Violations", v: bestVio ? `${MODE_LABELS[bestVio.mode]}: ${bestVio.vio}` : "-", s: bestVio ? `Th ${bestVio.th} | ${bestVio.frozen}/${s.n_pg} Pg frozen | ${fmtNum(bestVio.shift, 1)} MW` : "" },
    { t: "Lowest Market Shift", v: minShift ? `${fmtNum(minShift.shift, 1)} MW` : "-", s: minShift ? `${MODE_LABELS[minShift.mode]} (${minShift.frozen}/${s.n_pg} Pg frozen, ${minShift.vio} vio)` : "" },
    includeAllControls
      ? { t: "All Controls Baseline", v: allRun ? `${allRun.vio} viol` : "-", s: allRun ? `Th ${(allRun.th || {}).n_over || 0} | ${fmtNum(allRun.shift_mw, 0)} MW shift | ${fmtInt(allRun.evals)} PFs` : "" }
      : { t: "All Controls Baseline", v: "Hidden (toggle ON)", s: "Use 'Include All Controls' switch above to compare" }
  ];
  document.getElementById("kpiCards").innerHTML = kpis.map(k =>
    `<div class="card" style="margin-bottom:0"><div class="kpi-title">${k.t}</div><div class="kpi-val">${k.v}</div><div class="kpi-sub">${k.s}</div></div>`
  ).join("");
}

function renderCrossTable(activeSc) {
  document.getElementById("crossTableTitle").textContent =
    `Cross-Load Summary: Two-Stage Clearance, Frozen Pg & Cost (Active: ${scTitle(activeSc)})`;
  let html = `<thead><tr>
    <th>Load</th><th>Method</th><th>Final Stage</th><th>Unlocked (V/T/Q + Pg)</th><th>Pg Frozen</th>
    <th>Viol. (Thermal)</th><th>Cost ($/h)</th><th>Pg Shift (MW)</th><th>Total PFs</th><th>Time (s)</th>
  </tr></thead><tbody>`;
  DATA.scenarios.forEach((sc, idx) => {
    const ap = sc.adaptive_pricing || {};
    const hiStyle = idx === curSc ? ' style="background:#f0fdfa"' : "";
    METHODS.forEach((m, mi) => {
      const logs = ap[m] || [];
      if (!logs.length) return;
      const last = logs[logs.length - 1];
      const vBadge = last.vio === 0 ? `<span class="badge badge-ok">0</span>` : `<span class="badge badge-bad">${last.vio}</span>`;
      html += `<tr${hiStyle}>
        <td>${mi === 0 ? `<strong>${sc.scale}\u00d7</strong> (${fmtNum(sc.load_mw, 0)} MW)` : ""}</td>
        <td><span class="badge badge-${m}">${MODE_LABELS[m]}</span></td>
        <td>Stage ${last.stage || 1} (R${recRoundNum(last)})</td>
        <td>${last.k_voltage_reactive} + ${last.k_pg || 0}</td>
        <td><strong>${last.pg_frozen !== undefined ? last.pg_frozen : sc.n_pg} / ${sc.n_pg}</strong></td>
        <td>${vBadge} (${(last.th || {}).n_over || 0} th)</td>
        <td><strong>${fmtNum(last.cost, 1)}</strong></td>
        <td>${fmtNum(last.shift_mw, 1)}</td>
        <td>${fmtInt(last.total_pfs || last.cum_power_flows)}</td>
        <td>${fmtNum(last.cum_sec, 1)}</td>
      </tr>`;
    });
    const allR = (sc.runs || []).find(r => r.kind === "all");
    if (includeAllControls && allR) {
      const aBadge = allR.vio === 0 ? `<span class="badge badge-ok">0</span>` : `<span class="badge badge-bad">${allR.vio}</span>`;
      html += `<tr${hiStyle}>
        <td></td>
        <td><span class="badge" style="background:#f1f5f9;color:#334155">All controls</span></td>
        <td>Full space</td>
        <td>${sc.n_vg + sc.n_t + sc.n_q} + ${sc.n_pg}</td>
        <td>0 / ${sc.n_pg}</td>
        <td>${aBadge} (${(allR.th || {}).n_over || 0} th)</td>
        <td><strong>${fmtNum(allR.cost, 1)}</strong></td>
        <td>${fmtNum(allR.shift_mw, 1)}</td>
        <td>${fmtInt(allR.evals)}</td>
        <td>${fmtNum(allR.sec, 1)}</td>
      </tr>`;
    }
  });
  html += "</tbody>";
  document.getElementById("crossTable").innerHTML = html;
}

function renderCostChart(s) {
  const ap = s.adaptive_pricing || {};
  const maxR = Math.max(0, ...METHODS.map(m => (ap[m] || []).length));
  const barEl = document.getElementById("costRoundToggle");
  let bHtml = `<span>Round view:</span><button class="${costRoundSel === 'all' ? 'active' : ''}" data-r="all">All rounds</button>`;
  for (let r = 0; r < maxR; r++) bHtml += `<button class="${costRoundSel === r ? 'active' : ''}" data-r="${r}">Round ${r + 1}</button>`;
  barEl.innerHTML = bHtml;
  barEl.querySelectorAll("button").forEach(b => b.onclick = () => {
    costRoundSel = b.dataset.r === "all" ? "all" : Number(b.dataset.r);
    renderCostChart(s);
  });

  const items = [];
  const rIndices = costRoundSel === "all" ? Array.from({ length: maxR }, (_, i) => i) : [costRoundSel];
  rIndices.forEach(r => {
    METHODS.forEach(m => {
      const rec = (ap[m] || [])[r];
      if (rec) {
        items.push({
          label: `${SHORT_LABELS[m]} r${r + 1}`,
          sub: `${MODE_LABELS[m]} \u00b7 R${r + 1} (S${rec.stage || 1}: ${rec.k_voltage_reactive} V/T/Q + ${rec.k_pg || 0} Pg)`,
          cost: rec.cost, vio: rec.vio, th: (rec.th || {}).n_over || 0, shift: rec.shift_mw || 0, color: MODE_COLORS[m]
        });
      }
    });
  });
  const allR = (s.runs || []).find(r => r.kind === "all");
  if (includeAllControls && allR) {
    items.push({
      label: "All ctrl", sub: `All controls (${allR.dims} dims, 0 Pg frozen)`,
      cost: allR.cost, vio: allR.vio, th: (allR.th || {}).n_over || 0, shift: allR.shift_mw || 0, color: MODE_COLORS.all
    });
  }

  const W = 620, H = 315, padL = 64, padR = 18, padT = 24, padB = 68;
  const plotW = W - padL - padR, plotH = H - padT - padB;
  const vals = items.map(x => x.cost).concat(s.ref ? [s.ref] : []);
  const minV = vals.length ? Math.min(...vals) * 0.96 : 0;
  const maxV = vals.length ? Math.max(...vals) * 1.03 : 1;
  const spanV = Math.max(maxV - minV, 1e-6);
  const yScale = v => padT + plotH - ((v - minV) / spanV) * plotH;

  let svg = `<svg viewBox="0 0 ${W} ${H}">`;
  for (let i = 0; i <= 4; i++) {
    const v = minV + (spanV * i) / 4, y = yScale(v);
    svg += `<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="#e2e8f0" stroke-dasharray="3,3"/>`;
    svg += `<text x="${padL - 8}" y="${y + 4}" text-anchor="end" font-size="10" fill="#64748b">${fmtNum(v, 0)}</text>`;
  }
  if (s.ref) {
    const ry = yScale(s.ref);
    svg += `<line x1="${padL}" y1="${ry}" x2="${W - padR}" y2="${ry}" stroke="#0f172a" stroke-width="1.4" stroke-dasharray="5,4"/>`;
    svg += `<text x="${W - padR - 4}" y="${ry - 5}" text-anchor="end" font-size="10" fill="#0f172a">Ref OPF: ${fmtNum(s.ref, 0)}</text>`;
  }
  const slotW = plotW / Math.max(items.length, 1), barW = Math.min(32, slotW * 0.68);
  items.forEach((it, idx) => {
    const cx = padL + slotW * (idx + 0.5), yTop = yScale(it.cost), hBar = Math.max(2, padT + plotH - yTop);
    const fillCol = it.vio > 0 ? MODE_COLORS.bad : it.color;
    svg += `<rect x="${cx - barW / 2}" y="${yTop}" width="${barW}" height="${hBar}" rx="3" fill="${fillCol}" opacity="0.9"
      onmousemove="showTip(event, '<b>${it.sub}</b><br>Cost: ${fmtNum(it.cost, 1)} $/h<br>Violations: ${it.vio} (${it.th} th)<br>Pg shift: ${fmtNum(it.shift, 1)} MW')"
      onmouseout="hideTip()"/>`;
    svg += `<text x="${cx}" y="${yTop - 4}" text-anchor="middle" font-size="8" font-weight="600" fill="#0f172a">$${(it.cost / 1000).toFixed(1)}k</text>`;
    if (it.vio > 0) svg += `<text x="${cx}" y="${yTop - 13}" text-anchor="middle" font-size="8.5" fill="#b3382c">${it.vio}v</text>`;
    svg += `<text x="${cx}" y="${padT + plotH + 14}" text-anchor="end" font-size="9" fill="#334155" transform="rotate(-35 ${cx} ${padT + plotH + 14})">${it.label}</text>`;
  });
  svg += `<line x1="${padL}" y1="${padT + plotH}" x2="${W - padR}" y2="${padT + plotH}" stroke="#94a3b8"/>`;
  svg += `<text x="16" y="${padT + plotH / 2}" text-anchor="middle" font-size="10.5" fill="#475569" transform="rotate(-90 16 ${padT + plotH / 2})">Cost ($/h)</text></svg>`;
  document.getElementById("chartCost").innerHTML = svg;
}

function renderVioChart(s) {
  const ap = s.adaptive_pricing || {};
  const allR = (s.runs || []).find(r => r.kind === "all");
  const modes = (includeAllControls && allR) ? [...METHODS, "all"] : [...METHODS];
  const labelOf = m => m === "all" ? "All controls" : MODE_LABELS[m];
  const mBar = document.getElementById("vioMethodToggle");
  mBar.innerHTML = `<span>Methods:</span>` + modes.map(m =>
    `<button class="${vioShow[m] ? 'active' : ''}" data-m="${m}" style="border-left:4px solid ${MODE_COLORS[m]}">${labelOf(m)}</button>`
  ).join("");
  mBar.querySelectorAll("button").forEach(b => b.onclick = () => { vioShow[b.dataset.m] = !vioShow[b.dataset.m]; renderVioChart(s); });

  const nVtqTotal = (s.n_vg || 0) + (s.n_t || 0) + (s.n_q || 0);
  const maxK = Math.max(
    nVtqTotal + 30,
    ...METHODS.flatMap(m => (ap[m] || []).map(r => r.k_voltage_reactive + (r.k_pg || 0))),
    (includeAllControls && allR && vioShow.all) ? allR.dims : 0
  );
  const maxV = Math.max(
    1, s.start.vio,
    ...METHODS.flatMap(m => (ap[m] || []).map(r => r.vio)),
    (includeAllControls && allR && vioShow.all) ? allR.vio : 0
  );
  const W = 620, H = 315, padL = 52, padR = 18, padT = 24, padB = 46;
  const plotW = W - padL - padR, plotH = H - padT - padB;
  const xScale = k => padL + (k / maxK) * plotW;
  const yScale = v => padT + plotH - (v / maxV) * plotH;

  let svg = `<svg viewBox="0 0 ${W} ${H}">`;
  for (let i = 0; i <= 4; i++) {
    const v = Math.round((maxV * i) / 4), y = yScale(v);
    svg += `<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="#e2e8f0" stroke-dasharray="3,3"/>`;
    svg += `<text x="${padL - 8}" y="${y + 4}" text-anchor="end" font-size="10" fill="#64748b">${v}</text>`;
  }
  for (let i = 0; i <= 5; i++) {
    const k = Math.round((maxK * i) / 5), x = xScale(k);
    svg += `<text x="${x}" y="${padT + plotH + 16}" text-anchor="middle" font-size="10" fill="#64748b">${k}</text>`;
  }
  const xSplit = xScale(nVtqTotal);
  svg += `<line x1="${xSplit}" y1="${padT}" x2="${xSplit}" y2="${padT + plotH}" stroke="#64748b" stroke-width="1.3" stroke-dasharray="5,4"/>`;
  svg += `<text x="${xSplit - 5}" y="${padT + 12}" text-anchor="end" font-size="9.5" fill="#475569">Stage 1: V/T/Qsh (Pg frozen)</text>`;
  svg += `<text x="${xSplit + 5}" y="${padT + 12}" text-anchor="start" font-size="9.5" fill="#475569">Stage 2: +Top Pg</text>`;
  svg += `<line x1="${padL}" y1="${padT + plotH}" x2="${W - padR}" y2="${padT + plotH}" stroke="#94a3b8"/>`;
  svg += `<text x="${padL + plotW / 2}" y="${H - 8}" text-anchor="middle" font-size="10.5" fill="#475569">Total unlocked controls k (V/T/Qsh first, then top Pg)</text>`;
  svg += `<text x="16" y="${padT + plotH / 2}" text-anchor="middle" font-size="10.5" fill="#475569" transform="rotate(-90 16 ${padT + plotH / 2})">AC Violations</text>`;

  modes.forEach(m => {
    if (!vioShow[m]) return;
    if (m === "all") {
      if (!allR) return;
      svg += `<circle cx="${xScale(allR.dims)}" cy="${yScale(allR.vio)}" r="5.5" fill="${MODE_COLORS.all}" stroke="#ffffff" stroke-width="1.4"
        onmousemove="showTip(event, '<b>All controls</b> (${allR.dims} dims)<br>Violations: ${allR.vio} (${(allR.th || {}).n_over || 0} th)<br>Shift: ${fmtNum(allR.shift_mw, 1)} MW<br>Cost: ${fmtNum(allR.cost, 1)} $/h')"
        onmouseout="hideTip()"/>`;
      svg += `<text x="${xScale(allR.dims) - 6}" y="${yScale(allR.vio) - 8}" text-anchor="end" font-size="9" fill="#475569">All (${allR.vio}v)</text>`;
      return;
    }
    const pts = [{ k: 0, v: s.start.vio, rnd: 0, st: 1, fr: s.n_pg, sh: 0, th: (s.start.thermal || {}).n_over || 0 }]
      .concat((ap[m] || []).map(r => ({
        k: r.k_voltage_reactive + (r.k_pg || 0), v: r.vio, rnd: recRoundNum(r), st: r.stage || 1,
        fr: r.pg_frozen, sh: r.shift_mw || 0, th: (r.th || {}).n_over || 0
      })));
    const d = pts.map((p, i) => `${i === 0 ? "M" : "L"} ${xScale(p.k)} ${yScale(p.v)}`).join(" ");
    svg += `<path d="${d}" fill="none" stroke="${MODE_COLORS[m]}" stroke-width="2.3"/>`;
    pts.forEach(p => {
      svg += `<circle cx="${xScale(p.k)}" cy="${yScale(p.v)}" r="4.5" fill="${MODE_COLORS[m]}"
        onmousemove="showTip(event, '<b>${MODE_LABELS[m]}</b> (R${p.rnd}, Stage ${p.st})<br>Unlocked: ${p.k} | Frozen Pg: ${p.fr}/${s.n_pg}<br>Violations: ${p.v} (${p.th} th)<br>Shift: ${fmtNum(p.sh, 1)} MW')"
        onmouseout="hideTip()"/>`;
    });
  });
  svg += `</svg>`;
  document.getElementById("chartVio").innerHTML = svg;
}

function renderEffortChart(s) {
  const eBar = document.getElementById("effortModeToggle");
  eBar.innerHTML = `<span>Stage:</span>
    <button class="${effortMode === 'final' ? 'active' : ''}" data-e="final">Final round (incl. scoring)</button>
    <button class="${effortMode === 's1' ? 'active' : ''}" data-e="s1">End of Stage 1 (Pg frozen)</button>`;
  eBar.querySelectorAll("button").forEach(b => b.onclick = () => { effortMode = b.dataset.e; renderEffortChart(s); });

  const ap = s.adaptive_pricing || {};
  const allR = (s.runs || []).find(r => r.kind === "all");
  const modes = (includeAllControls && allR) ? [...METHODS, "all"] : [...METHODS];
  const labelOf = m => m === "all" ? "All controls" : MODE_LABELS[m];
  const rows = modes.map(m => {
    if (m === "all") {
      return { mode: "all", pfs: allR.evals || 0, sec: allR.sec || 0, rnd: `${allR.dims} dims` };
    }
    const logs = ap[m] || [];
    const rec = effortMode === "s1"
      ? (logs.slice().reverse().find(r => (r.stage || 1) === 1) || logs[0])
      : logs[logs.length - 1];
    return { mode: m, pfs: rec ? (rec.total_pfs || rec.cum_power_flows) : 0, sec: rec ? rec.cum_sec : 0, rnd: rec ? `R${recRoundNum(rec)} (S${rec.stage || 1})` : "-" };
  });

  const W = 600, H = 300, padL = 62, padR = 20, padT = 24, padB = 46;
  const plotW = W - padL - padR, plotH = H - padT - padB;
  const maxPf = Math.max(10, ...rows.map(r => r.pfs)) * 1.18;
  const yScale = v => padT + plotH - (v / maxPf) * plotH;

  let svg = `<svg viewBox="0 0 ${W} ${H}">`;
  for (let i = 0; i <= 4; i++) {
    const v = Math.round((maxPf * i) / 4), y = yScale(v);
    svg += `<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="#e2e8f0" stroke-dasharray="3,3"/>`;
    svg += `<text x="${padL - 8}" y="${y + 4}" text-anchor="end" font-size="10" fill="#64748b">${fmtInt(v)}</text>`;
  }
  const slotW = plotW / modes.length, barW = Math.min(68, slotW * 0.48);
  rows.forEach((r, idx) => {
    const cx = padL + slotW * (idx + 0.5), yTop = yScale(r.pfs), hBar = Math.max(2, padT + plotH - yTop);
    svg += `<rect x="${cx - barW / 2}" y="${yTop}" width="${barW}" height="${hBar}" rx="4" fill="${MODE_COLORS[r.mode]}"
      onmousemove="showTip(event, '<b>${labelOf(r.mode)}</b> (${r.rnd})<br>Total PFs: ${fmtInt(r.pfs)}<br>Runtime: ${fmtNum(r.sec, 1)} s')"
      onmouseout="hideTip()"/>`;
    svg += `<text x="${cx}" y="${yTop - 6}" text-anchor="middle" font-size="9.5" fill="#0f172a">${fmtInt(r.pfs)} (${fmtNum(r.sec, 1)}s)</text>`;
    svg += `<text x="${cx}" y="${padT + plotH + 18}" text-anchor="middle" font-size="10" fill="#334155">${labelOf(r.mode)}</text>`;
  });
  svg += `<line x1="${padL}" y1="${padT + plotH}" x2="${W - padR}" y2="${padT + plotH}" stroke="#94a3b8"/>`;
  svg += `<text x="16" y="${padT + plotH / 2}" text-anchor="middle" font-size="10.5" fill="#475569" transform="rotate(-90 16 ${padT + plotH / 2})">Total AC Power Flows</text></svg>`;
  document.getElementById("chartEffort").innerHTML = svg;
}

function renderSurrogateBox(s) {
  const st = s.sampling_stats || {};
  const ar2 = s.aux_r2 || {};
  let html = `<p style="font-size:0.85rem;color:#334155;margin:0 0 10px">
    ${st.checkpoint_loaded ? `Loaded checkpoint (0 training PFs); ${fmtInt(st.n_global || 128)} global + ${fmtInt(st.n_local || 128)} local Sobol probes for Global GNN-SHAP.`
      : `Converged: <strong>${st.n_converged || "-"}</strong> / ${st.n_requested || "-"} samples.`}
  </p>
  <table id="surrogateTable"><thead><tr><th>Target / Auxiliary Channel</th><th>Hold-out R\u00b2</th></tr></thead><tbody>
    <tr><td>Graph violation index log(1 + 100 v_idx)</td><td><strong>${s.r2.viol}</strong></td></tr>
    <tr><td>Generation cost ($/h)</td><td><strong>${s.r2.cost}</strong></td></tr>`;
  Object.keys(ar2).forEach(k => { html += `<tr><td>Node aux: ${k}</td><td>${ar2[k]}</td></tr>`; });
  html += `</tbody></table>`;
  document.getElementById("surrogateBox").innerHTML = html;
}

function renderRoundTable(s) {
  document.querySelectorAll("#roundMethodFilter button").forEach(b => b.classList.toggle("active", b.dataset.val === roundMethodSel));
  const rfAll = document.getElementById("roundFilterAllCtrl");
  if (rfAll) rfAll.classList.toggle("hidden", !includeAllControls);

  const ap = s.adaptive_pricing || {};
  const maxR = Math.max(0, ...METHODS.map(m => (ap[m] || []).length));
  const rfEl = document.getElementById("roundNumFilter");
  let rHtml = `<button class="${roundNumSel === 'all' ? 'active' : ''}" data-rn="all">All rounds</button>`;
  for (let r = 0; r < maxR; r++) rHtml += `<button class="${roundNumSel === r ? 'active' : ''}" data-rn="${r}">Round ${r + 1}</button>`;
  rfEl.innerHTML = rHtml;
  rfEl.querySelectorAll("button").forEach(b => b.onclick = () => { roundNumSel = b.dataset.rn === "all" ? "all" : Number(b.dataset.rn); renderRoundTable(s); });

  let html = `<thead><tr>
    <th>Method</th><th>Round</th><th>Stage</th><th>V/T/Q + Pg</th><th>Pg Frozen</th>
    <th>Viol. (Th.)</th><th>Cost ($/h)</th><th>Shift MW</th><th>Total PFs</th><th>Time (s)</th><th>Added Controls</th>
  </tr></thead><tbody>`;
  const activeModes = roundMethodSel === "all" ? METHODS : (roundMethodSel === "all_ctrl" ? [] : [roundMethodSel]);
  const activeRounds = roundNumSel === "all" ? Array.from({ length: maxR }, (_, i) => i) : [roundNumSel];
  activeRounds.forEach(r => {
    activeModes.forEach(m => {
      const rec = (ap[m] || [])[r];
      if (!rec) return;
      const vBadge = rec.vio === 0 ? `<span class="badge badge-ok">0</span>` : `<span class="badge badge-bad">${rec.vio}</span>`;
      html += `<tr>
        <td><span class="badge badge-${m}">${MODE_LABELS[m]}</span></td>
        <td><strong>R${recRoundNum(rec)}</strong></td>
        <td><span class="badge badge-phase">S${rec.stage || 1}${rec.soft_fallback ? " [soft]" : ""}</span></td>
        <td>${rec.k_voltage_reactive} + ${rec.k_pg || 0}</td>
        <td>${rec.pg_frozen !== undefined ? rec.pg_frozen : s.n_pg} / ${s.n_pg}</td>
        <td>${vBadge} (${(rec.th || {}).n_over || 0} th)</td>
        <td>${fmtNum(rec.cost, 1)}</td>
        <td>${fmtNum(rec.shift_mw, 1)}</td>
        <td>${fmtInt(rec.total_pfs || rec.cum_power_flows)}</td>
        <td>${fmtNum(rec.cum_sec, 1)}</td>
        <td class="small-list">${(rec.added || []).slice(0, 12).join(", ")}${(rec.added || []).length > 12 ? ` ... (+${rec.added.length - 12})` : ""}</td>
      </tr>`;
    });
  });
  const allR = (s.runs || []).find(r => r.kind === "all");
  if (includeAllControls && allR && (roundMethodSel === "all" || roundMethodSel === "all_ctrl") && roundNumSel === "all") {
    const aBadge = allR.vio === 0 ? `<span class="badge badge-ok">0</span>` : `<span class="badge badge-bad">${allR.vio}</span>`;
    html += `<tr>
      <td><span class="badge" style="background:#f1f5f9;color:#334155">All controls</span></td>
      <td><strong>Single</strong></td>
      <td><span class="badge badge-phase">Full</span></td>
      <td>${s.n_vg + s.n_t + s.n_q} + ${s.n_pg}</td>
      <td>0 / ${s.n_pg}</td>
      <td>${aBadge} (${(allR.th || {}).n_over || 0} th)</td>
      <td>${fmtNum(allR.cost, 1)}</td>
      <td>${fmtNum(allR.shift_mw, 1)}</td>
      <td>${fmtInt(allR.evals)}</td>
      <td>${fmtNum(allR.sec, 1)}</td>
      <td class="small-list">All ${allR.dims} controls</td>
    </tr>`;
  }
  html += "</tbody>";
  document.getElementById("roundTable").innerHTML = html;
}

function ctrlKind(name) {
  if (name.startsWith("Pg")) return "Pg";
  if (name.startsWith("Vg")) return "Vg";
  if (name.startsWith("T")) return "T";
  if (name.startsWith("Qsh")) return "Qsh";
  return "Other";
}

function renderShap() {
  const s = DATA.scenarios[curSc];
  const names = s.names || [];
  const impArr = (s.imp && s.imp[shapTarget]) ? s.imp[shapTarget] : [];
  const kindsPresent = ["all"].concat(["Pg", "Vg", "T", "Qsh"].filter(k => names.some(n => ctrlKind(n) === k)));
  if (!kindsPresent.includes(shapType)) shapType = "all";

  const tBar = document.getElementById("shapTypeBtns");
  tBar.innerHTML = kindsPresent.map(k => `<button class="${shapType === k ? 'active' : ''}" data-k="${k}">${k === "all" ? "All types" : k}</button>`).join("");
  tBar.querySelectorAll("button").forEach(b => b.onclick = () => { shapType = b.dataset.k; renderShap(); });

  const btnAll = document.getElementById("btnTopAll");
  if (btnAll) btnAll.textContent = `All (${names.length})`;

  let indices = names.map((nm, i) => ({ idx: i, name: nm, val: impArr[i] || 0 }))
    .filter(x => shapType === "all" || ctrlKind(x.name) === shapType)
    .sort((a, b) => b.val - a.val);
  if (shapTop === "top12") indices = indices.slice(0, 12);
  else if (shapTop === "top16") indices = indices.slice(0, 16);

  const tLabel = shapTarget === "comb" ? "Combined (security + cost)" : (shapTarget === "viol" ? "Violation index" : "Generation cost");
  document.getElementById("shapBarTitle").textContent = `Mean |GNN-SHAP| Importance Share (%) \u2014 ${tLabel}`;

  const W = 560, padL = 78, padR = 54, padT = 16, padB = 36;
  const rowH = Math.max(20, Math.min(28, 340 / Math.max(indices.length, 1)));
  const H = padT + padB + indices.length * rowH, plotW = W - padL - padR;
  const maxVal = Math.max(1.0, ...indices.map(x => x.val)) * 1.12;

  let barSvg = `<svg viewBox="0 0 ${W} ${H}">`;
  indices.forEach((it, r) => {
    const y = padT + r * rowH, bw = Math.max(1.5, (it.val / maxVal) * plotW), col = r < 8 ? MODE_COLORS.shap : "#94a3b8";
    barSvg += `<text x="${padL - 8}" y="${y + rowH * 0.65}" text-anchor="end" font-size="10" fill="#1e293b">${it.name}</text>`;
    barSvg += `<rect x="${padL}" y="${y + 3}" width="${bw}" height="${Math.max(8, rowH - 6)}" rx="3" fill="${col}"
      onmousemove="showTip(event, '<b>${it.name}</b> (${ctrlKind(it.name)})<br>${tLabel}: ${fmtNum(it.val, 2)}%')" onmouseout="hideTip()"/>`;
    barSvg += `<text x="${padL + bw + 5}" y="${y + rowH * 0.65}" font-size="9.5" fill="#334155">${fmtNum(it.val, 1)}%</text>`;
  });
  barSvg += `<line x1="${padL}" y1="${padT + indices.length * rowH}" x2="${W - padR}" y2="${padT + indices.length * rowH}" stroke="#94a3b8"/>`;
  barSvg += `<text x="${padL + plotW / 2}" y="${H - 8}" text-anchor="middle" font-size="10" fill="#475569">Share of total |GNN-SHAP| (%)</text></svg>`;
  document.getElementById("shapBarSvg").innerHTML = barSvg;

  const beeKey = shapTarget === "cost" ? 2 : 1;
  document.getElementById("shapBeeTitle").textContent =
    `GNN-SHAP Summary (Beeswarm) \u2014 ${shapTarget === "cost" ? "Generation cost ($/h)" : "Violation index (log)"}`;
  const beeItems = indices.slice(0, Math.min(indices.length, 16));
  const bRowH = Math.max(22, Math.min(30, 350 / Math.max(beeItems.length, 1)));
  const bH = padT + padB + beeItems.length * bRowH, beesObj = s.bees || {};
  let allSv = [0];
  beeItems.forEach(it => { (beesObj[it.name] || []).forEach(pt => { if (pt && pt.length > beeKey) allSv.push(Math.abs(pt[beeKey])); }); });
  const limSv = Math.max(...allSv) * 1.12 || 1.0, xBee = v => padL + ((v + limSv) / (2 * limSv)) * plotW;

  let beeSvg = `<svg viewBox="0 0 ${W} ${bH}">`;
  const xZero = xBee(0);
  beeSvg += `<line x1="${xZero}" y1="${padT}" x2="${xZero}" y2="${padT + beeItems.length * bRowH}" stroke="#94a3b8" stroke-dasharray="3,3"/>`;
  beeItems.forEach((it, r) => {
    const cy = padT + (r + 0.5) * bRowH;
    beeSvg += `<text x="${padL - 8}" y="${cy + 3.5}" text-anchor="end" font-size="10" fill="#1e293b">${it.name}</text>`;
    (beesObj[it.name] || []).forEach((pt, pi) => {
      if (!pt || pt.length <= beeKey) return;
      const uNorm = Math.max(0, Math.min(1, Number(pt[0]))), svVal = Number(pt[beeKey]);
      const jit = (((pi * 37) % 19) - 9) * 0.022 * bRowH;
      const red = Math.round(43 + uNorm * 174), grn = Math.round(108 - uNorm * 36), blu = Math.round(176 - uNorm * 161);
      beeSvg += `<circle cx="${xBee(svVal)}" cy="${cy + jit}" r="3.2" fill="rgb(${red},${grn},${blu})" fill-opacity="0.82"
        onmousemove="showTip(event, '<b>${it.name}</b><br>Norm. setting: ${fmtNum(uNorm, 2)}<br>SHAP: ${fmtSigned(svVal, 3)}')" onmouseout="hideTip()"/>`;
    });
  });
  beeSvg += `<line x1="${padL}" y1="${padT + beeItems.length * bRowH}" x2="${W - padR}" y2="${padT + beeItems.length * bRowH}" stroke="#94a3b8"/>`;
  beeSvg += `<text x="${padL + plotW / 2}" y="${bH - 8}" text-anchor="middle" font-size="10" fill="#475569">GNN-SHAP attribution value</text></svg>`;
  document.getElementById("shapBeeSvg").innerHTML = beeSvg;

  renderPerViolationShap(s);
}

function renderPerViolationShap(s) {
  let secEl = document.getElementById("perViolationShapCard");
  if (!secEl) {
    const shapTab = document.getElementById("shap-local");
    if (!shapTab) return;
    secEl = document.createElement("div");
    secEl.className = "card"; secEl.id = "perViolationShapCard";
    secEl.innerHTML = `
      <div class="card-head"><h3>Local SHAP Ranking per Violation (GNN-SHAP)</h3></div>
      <div id="pvShapNote" class="vv-note hidden"></div>
      <div id="pvShapControls" class="controls-bar" style="margin-bottom:10px;">
        <div class="ctrl-group"><label for="pvRoundSelect">Adaptive round</label><select id="pvRoundSelect" class="ctrl-select"></select></div>
        <div class="ctrl-group"><label for="pvViolSelect">Violated constraint</label><select id="pvViolSelect" class="ctrl-select"></select></div>
        <div class="ctrl-group"><label>Top controls shown</label>
          <div class="btn-group" id="pvTopBtns"><button data-top="12">Top 12</button><button class="active" data-top="16">Top 16</button><button data-top="25">Top 25</button></div>
        </div>
        <div class="ctrl-group"><label>Control type</label><div class="btn-group" id="pvTypeBtns"></div></div>
      </div>
      <div id="pvShapSvgWrap"></div>
      <div class="card-dl-footer"><div class="dl-wrap">
        <button class="dl-trigger" title="Download figure" aria-label="Download figure" onclick="toggleDlPopup(this, event)"><span class="dl-ico"></span></button>
        <div class="dl-popup">
          <button onclick="closeDlPopups(); downloadChart('perViolationShapCard', 'fig_shap_ranking_per_violation', 'png')">PNG</button>
          <button onclick="closeDlPopups(); downloadChart('perViolationShapCard', 'fig_shap_ranking_per_violation', 'pdf')">PDF</button>
        </div>
      </div></div>`;
    shapTab.appendChild(secEl);
    const icoEl = secEl.querySelector(".dl-ico");
    if (icoEl) icoEl.innerHTML = DL_SVG_ICON;
  }

  const noteEl = document.getElementById("pvShapNote"), ctrlBar = document.getElementById("pvShapControls"), wrapEl = document.getElementById("pvShapSvgWrap");
  const shapLogs = ((s.adaptive_pricing || {}).shap || []).filter(r => r && r.per_violation_shap);
  if (!shapLogs.length) {
    noteEl.classList.remove("hidden"); noteEl.textContent = "Per-violation SHAP matrix not present in this results file.";
    ctrlBar.classList.add("hidden"); wrapEl.innerHTML = ""; return;
  }
  noteEl.classList.add("hidden"); ctrlBar.classList.remove("hidden");

  const rndSel = document.getElementById("pvRoundSelect"), violSel = document.getElementById("pvViolSelect");
  const prevRndIdx = Math.min(Math.max(Number(rndSel.value || 0), 0), shapLogs.length - 1);
  rndSel.innerHTML = shapLogs.map((rec, i) => {
    const pv = rec.per_violation_shap;
    return `<option value="${i}" ${i === prevRndIdx ? "selected" : ""}>Round ${recRoundNum(rec)} (S${rec.stage || 1}, ${(pv.constraints || []).length} viols)</option>`;
  }).join("");

  const curRec = shapLogs[Number(rndSel.value || 0)] || shapLogs[0];
  const pv = curRec.per_violation_shap, consList = pv.constraints || [], magsList = pv.violation_magnitudes || [];
  const prevViolIdx = Math.min(Math.max(Number(violSel.value || 0), 0), Math.max(consList.length - 1, 0));
  violSel.innerHTML = consList.map((lbl, vi) => `<option value="${vi}" ${vi === prevViolIdx ? "selected" : ""}>${lbl} (mag: ${magsList[vi] ?? "-"})</option>`).join("");

  const candNames = pv.candidate_controls || [];
  const typeBtnGroup = document.getElementById("pvTypeBtns");
  const availTypes = ["all"].concat(["Pg", "Vg", "T", "Qsh"].filter(k => candNames.some(n => ctrlKind(n) === k)));
  let curType = (typeBtnGroup.querySelector("button.active") || {}).dataset?.type || "all";
  if (!availTypes.includes(curType)) curType = "all";
  typeBtnGroup.innerHTML = availTypes.map(k => `<button class="${curType === k ? 'active' : ''}" data-type="${k}">${k === "all" ? "All" : k}</button>`).join("");

  const vIdx = Math.min(Math.max(Number(violSel.value || 0), 0), Math.max(consList.length - 1, 0));
  const topBtnGroup = document.getElementById("pvTopBtns");
  const curTop = Number((topBtnGroup.querySelector("button.active") || {}).dataset?.top || 16);
  const rowVals = (pv.shap_matrix && pv.shap_matrix[vIdx]) ? pv.shap_matrix[vIdx] : [];

  let ranked = candNames.map((nm, ci) => ({ name: nm, type: ctrlKind(nm), val: Number(rowVals[ci] || 0) }))
    .filter(item => curType === "all" || item.type === curType)
    .sort((a, b) => b.val - a.val).slice(0, curTop);

  const W = 760, padL = 92, padR = 72, padT = 20, padB = 38;
  const rowH = Math.max(20, Math.min(28, 380 / Math.max(ranked.length, 1))), H = padT + padB + ranked.length * rowH;
  const plotW = W - padL - padR, maxVal = Math.max(1e-6, ...ranked.map(x => x.val)) * 1.14;
  const chosenSet = new Set(curRec.added || []);

  let svg = `<svg viewBox="0 0 ${W} ${H}">`;
  ranked.forEach((it, r) => {
    const y = padT + r * rowH, bw = Math.max(1.5, (it.val / maxVal) * plotW), isPicked = chosenSet.has(it.name);
    svg += `<text x="${padL - 8}" y="${y + rowH * 0.65}" text-anchor="end" font-size="10" fill="#1e293b">${it.name}${isPicked ? " *" : ""}</text>`;
    svg += `<rect x="${padL}" y="${y + 3}" width="${bw}" height="${Math.max(8, rowH - 6)}" rx="3" fill="${isPicked ? '#0f7b8a' : '#64a5b0'}"
      onmousemove="showTip(event, '<b>${it.name}</b> (${it.type}${isPicked ? ", selected in round" : ""})<br>Constraint: ${consList[vIdx] || "-"}<br>Local GNN-SHAP: ${it.val.toFixed(5)}')" onmouseout="hideTip()"/>`;
    svg += `<text x="${padL + bw + 6}" y="${y + rowH * 0.65}" font-size="9.5" fill="#334155">${it.val.toFixed(4)}</text>`;
  });
  svg += `<line x1="${padL}" y1="${padT + ranked.length * rowH}" x2="${W - padR}" y2="${padT + ranked.length * rowH}" stroke="#94a3b8"/>`;
  svg += `<text x="${padL + plotW / 2}" y="${H - 8}" text-anchor="middle" font-size="10" fill="#475569">Local GNN-SHAP sensitivity for ${consList[vIdx] || "constraint"} (* = picked in Round ${recRoundNum(curRec)})</text></svg>`;
  wrapEl.innerHTML = svg;

  const rerenderPv = () => renderPerViolationShap(s);
  rndSel.onchange = () => { document.getElementById("pvViolSelect").value = "0"; rerenderPv(); };
  violSel.onchange = rerenderPv;
  topBtnGroup.querySelectorAll("button").forEach(b => b.onclick = () => { topBtnGroup.querySelectorAll("button").forEach(x => x.classList.toggle("active", x === b)); rerenderPv(); });
  typeBtnGroup.querySelectorAll("button").forEach(b => b.onclick = () => { typeBtnGroup.querySelectorAll("button").forEach(x => x.classList.toggle("active", x === b)); rerenderPv(); });
}

function renderVolt(s) {
  const vData = s.volt || {}, buses = vData.buses || [];
  const seriesKeys = [
    { k: "start", lbl: "Start point", col: "#b3382c" },
    { k: "best", lbl: `Best (${vData.label || "best"})`, col: "#0f7b8a" },
    { k: "exact", lbl: "AC Sensitivity", col: "#1f2937" },
    { k: "grad", lbl: "GNN-Grad", col: "#2563eb" },
    { k: "p_shap", lbl: "GNN-SHAP", col: "#0d9488" },
    { k: "gshap", lbl: "Global GNN-SHAP", col: "#7c3aed" },
    { k: "all", lbl: "All controls", col: "#6b7280" },
  ].filter(x => Array.isArray(vData[x.k]) && vData[x.k].length === buses.length);

  const tBar = document.getElementById("voltToggles");
  tBar.innerHTML = `<div class="btn-group">` + seriesKeys.map(x =>
    `<button class="${voltShow[x.k] ? 'active' : ''}" data-k="${x.k}" style="border-left:4px solid ${x.col}">${x.lbl}</button>`
  ).join("") + `</div>`;
  tBar.querySelectorAll("button").forEach(b => b.onclick = () => { voltShow[b.dataset.k] = !voltShow[b.dataset.k]; renderVolt(s); });

  const W = 900, H = 340, padL = 56, padR = 20, padT = 22, padB = 46, plotW = W - padL - padR, plotH = H - padT - padB;
  const vmin = vData.vmin !== undefined ? vData.vmin : 0.94, vmax = vData.vmax !== undefined ? vData.vmax : 1.06;
  let allY = [vmin, vmax];
  seriesKeys.forEach(x => { if (voltShow[x.k]) allY = allY.concat(vData[x.k]); });
  const minY = Math.min(...allY) - 0.01, maxY = Math.max(...allY) + 0.01;
  const xAt = i => padL + (i / Math.max(buses.length - 1, 1)) * plotW;
  const yAt = v => padT + plotH - ((v - minY) / Math.max(maxY - minY, 1e-6)) * plotH;

  let svg = `<svg viewBox="0 0 ${W} ${H}">`;
  for (let i = 0; i <= 4; i++) {
    const v = minY + ((maxY - minY) * i) / 4, y = yAt(v);
    svg += `<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="#e2e8f0" stroke-dasharray="3,3"/>`;
    svg += `<text x="${padL - 8}" y="${y + 4}" text-anchor="end" font-size="10" fill="#64748b">${v.toFixed(3)}</text>`;
  }
  [vmin, vmax].forEach(lim => { svg += `<line x1="${padL}" y1="${yAt(lim)}" x2="${W - padR}" y2="${yAt(lim)}" stroke="#dc2626" stroke-width="1.1" stroke-dasharray="5,4"/>`; });
  const step = Math.max(1, Math.floor(buses.length / 18));
  for (let i = 0; i < buses.length; i += step) svg += `<text x="${xAt(i)}" y="${padT + plotH + 16}" text-anchor="middle" font-size="9.5" fill="#64748b">${buses[i]}</text>`;
  svg += `<line x1="${padL}" y1="${padT + plotH}" x2="${W - padR}" y2="${padT + plotH}" stroke="#94a3b8"/>`;
  svg += `<text x="${padL + plotW / 2}" y="${H - 8}" text-anchor="middle" font-size="10.5" fill="#475569">Bus number</text>`;
  svg += `<text x="16" y="${padT + plotH / 2}" text-anchor="middle" font-size="10.5" fill="#475569" transform="rotate(-90 16 ${padT + plotH / 2})">Voltage magnitude (pu)</text>`;
  seriesKeys.forEach(x => {
    if (!voltShow[x.k]) return;
    const d = vData[x.k].map((v, i) => `${i === 0 ? "M" : "L"} ${xAt(i)} ${yAt(v)}`).join(" ");
    svg += `<path d="${d}" fill="none" stroke="${x.col}" stroke-width="1.7" opacity="0.92"/>`;
  });
  svg += `</svg>`;
  document.getElementById("voltSvg").innerHTML = svg;
}

function renderVioVar() {
  const s = DATA.scenarios[curSc], ap = s.adaptive_pricing || {}, logs = ap[vvMethod] || [];
  const rBar = document.getElementById("vvRoundBtns");
  let rHtml = `<button class="${vvRound === 'start' ? 'active' : ''}" data-r="start">Start (x0)</button>`;
  logs.forEach((rec, idx) => { rHtml += `<button class="${vvRound === idx ? 'active' : ''}" data-r="${idx}">R${recRoundNum(rec)} (S${rec.stage || 1})</button>`; });
  rBar.innerHTML = rHtml;
  if (vvRound !== "start" && (typeof vvRound !== "number" || vvRound >= logs.length)) vvRound = logs.length ? 0 : "start";
  rBar.querySelectorAll("button").forEach(b => b.onclick = () => { vvRound = b.dataset.r === "start" ? "start" : Number(b.dataset.r); renderVioVar(); });

  document.getElementById("vvDeltaRefGroup").classList.toggle("hidden", vvMode !== "ctrl");
  document.getElementById("vvScaleGroup").classList.toggle("hidden", vvMode !== "ctrl");

  const tBar = document.getElementById("vvTypeBtns");
  const typeChoices = vvMode === "vio" ? [["all", "All"], ["V", "V"], ["Branch", "Branch"], ["Q", "Q"], ["P", "P"]]
    : vvMode === "ctrl" ? [["all", "All"], ["P", "Pg"], ["V", "Vg"], ["T", "T"], ["Q", "Qsh"]]
    : [["all", "All buses"], ["viol", "Violating buses"]];
  if (!typeChoices.some(c => c[0] === vvType)) vvType = "all";
  tBar.innerHTML = typeChoices.map(([val, lbl]) =>
    `<button class="${vvType === val ? 'active' : ''}" data-t="${val}">${lbl}</button>`
  ).join("");
  tBar.querySelectorAll("button").forEach(b => b.onclick = () => { vvType = b.dataset.t; renderVioVar(); });

  const noteEl = document.getElementById("vvFallbackNote"), sumEl = document.getElementById("vvSummaryBar");
  const rec = vvRound === "start" ? null : logs[vvRound];

  let items = [];
  if (vvMode === "vio") {
    document.getElementById("vvChartTitle").textContent = `Violations by Type (${MODE_LABELS[vvMethod]})`;
    const rawItems = rec ? (rec.vio_items || []) : (s.start.vio_items || []);
    if (!rawItems.length && (rec ? rec.vio : s.start.vio) > 0) {
      noteEl.classList.remove("hidden"); noteEl.textContent = "Detailed violation items not present in this JSON.";
    } else noteEl.classList.add("hidden");
    items = rawItems.filter(it => vvType === "all" || it[0] === vvType)
      .map(it => ({ name: it[1], type: it[0], val: Number(it[2]), detail: `Actual: ${it[3]} ${it[5]} | Limit: ${it[4]} ${it[5]}` }));
    const thN = rec ? ((rec.th || {}).n_over || 0) : ((s.start.thermal || {}).n_over || 0);
    sumEl.innerHTML = `<span><strong>Violations:</strong> ${rec ? rec.vio : s.start.vio} (Thermal: ${thN})</span>
      <span><strong>Cost:</strong> ${fmtNum(rec ? rec.cost : s.start.cost, 1)} $/h</span>
      ${rec ? `<span><strong>Pg Frozen:</strong> ${rec.pg_frozen}/${s.n_pg} | <strong>Shift:</strong> ${fmtNum(rec.shift_mw, 1)} MW</span>` : ""}`;
  } else if (vvMode === "ctrl") {
    document.getElementById("vvChartTitle").textContent = `Control Variations \u0394 (${MODE_LABELS[vvMethod]})`;
    const deltas = rec ? (rec.ctrl_deltas || []) : [];
    if (!deltas.length) {
      noteEl.classList.remove("hidden"); noteEl.textContent = "No control movement recorded for this state.";
    } else noteEl.classList.add("hidden");
    const ctrlMeta = DATA.controls_meta || [];
    items = deltas.map(row => {
      const [j, dStart, dPrev, curVal] = row;
      const cm = ctrlMeta[j] || { name: `c${j}`, kind: "Other", lo: 0, hi: 1, unit: "" };
      const span = Math.max(Number(cm.hi || 1) - Number(cm.lo || 0), 1e-6);
      const rawD = vvDeltaRef === "prev" ? Number(dPrev) : Number(dStart);
      const plotVal = vvScale === "pct" ? (rawD / span) * 100.0 : rawD;
      const kCode = cm.kind === "Vs" ? "V" : cm.kind;
      return {
        name: cm.name, type: kCode, val: plotVal,
        detail: `${cm.name}: val=${curVal} ${cm.unit || ""} | \u0394=${fmtSigned(rawD, 4)} ${cm.unit || ""} (${fmtSigned((rawD / span) * 100, 1)}% range)`
      };
    }).filter(it => vvType === "all" || it.type === vvType);
    sumEl.innerHTML = `<span><strong>Stage:</strong> ${rec ? "S" + (rec.stage || 1) : "Start"}</span>
      <span><strong>Unlocked:</strong> ${rec ? rec.k_voltage_reactive + " V/T/Q + " + (rec.k_pg || 0) + " Pg" : "0"}</span>
      <span><strong>Moved controls:</strong> ${deltas.length}</span>`;
  } else {
    document.getElementById("vvChartTitle").textContent = `Bus Voltage \u0394V (${MODE_LABELS[vvMethod]})`;
    noteEl.classList.add("hidden");
    const vData = s.volt || {}, buses = vData.buses || [], v0 = vData.start || [];
    const vCur = rec ? (vData[vvMethod === "shap" ? "p_shap" : vvMethod] || vData.best || v0) : v0;
    const vmin = vData.vmin !== undefined ? vData.vmin : 0.94, vmax = vData.vmax !== undefined ? vData.vmax : 1.06;
    items = buses.map((bNum, i) => {
      const dvPu = Number(vCur[i] || 1) - Number(v0[i] || 1);
      const isViol = Number(vCur[i] || 1) < vmin - 1e-4 || Number(vCur[i] || 1) > vmax + 1e-4;
      return { name: `Bus ${bNum}`, type: isViol ? "viol" : "ok", val: dvPu * 1000.0, detail: `Bus ${bNum}: V=${Number(vCur[i] || 1).toFixed(4)} pu | \u0394V=${fmtSigned(dvPu * 1000, 2)} mV` };
    }).filter(it => vvType === "all" || it.type === "viol");
    sumEl.innerHTML = `<span><strong>Monitored buses:</strong> ${buses.length}</span>`;
  }

  items.sort((a, b) => Math.abs(b.val) - Math.abs(a.val));
  if (vvTop !== "all") items = items.slice(0, Number(vvTop));

  const W = 860, padL = 96, padR = 64, padT = 18, padB = 38;
  const rowH = Math.max(20, Math.min(28, 360 / Math.max(items.length, 1))), H = padT + padB + items.length * rowH;
  const plotW = W - padL - padR, maxAbs = Math.max(1e-5, ...items.map(x => Math.abs(x.val))) * 1.15;
  const xPos = v => padL + ((v + maxAbs) / (2 * maxAbs)) * plotW, xZero = xPos(0);

  let svg = `<svg viewBox="0 0 ${W} ${H}">`;
  svg += `<line x1="${xZero}" y1="${padT}" x2="${xZero}" y2="${padT + items.length * rowH}" stroke="#64748b" stroke-width="1.2"/>`;
  items.forEach((it, r) => {
    const y = padT + r * rowH, bw = Math.max(1.5, (Math.abs(it.val) / maxAbs) * (plotW / 2));
    const bx = it.val >= 0 ? xZero : xZero - bw, col = it.val >= 0 ? "#0f7b8a" : "#b3382c";
    svg += `<text x="${padL - 8}" y="${y + rowH * 0.65}" text-anchor="end" font-size="10" fill="#1e293b">${it.name}</text>`;
    svg += `<rect x="${bx}" y="${y + 3}" width="${bw}" height="${Math.max(8, rowH - 6)}" rx="2.5" fill="${col}"
      onmousemove="showTip(event, '<b>${it.detail}</b>')" onmouseout="hideTip()"/>`;
    const tx = it.val >= 0 ? bx + bw + 5 : bx - 5, anc = it.val >= 0 ? "start" : "end";
    svg += `<text x="${tx}" y="${y + rowH * 0.65}" text-anchor="${anc}" font-size="9.5" fill="#334155">${fmtSigned(it.val, 2)}</text>`;
  });
  svg += `<line x1="${padL}" y1="${padT + items.length * rowH}" x2="${W - padR}" y2="${padT + items.length * rowH}" stroke="#94a3b8"/>`;
  svg += `<text x="${padL + plotW / 2}" y="${H - 8}" text-anchor="middle" font-size="10" fill="#475569">${vvMode === "ctrl" ? (vvScale === "pct" ? "Change (% of control span)" : "Change (physical units)") : (vvMode === "volt_dev" ? "\u0394V (mV)" : "Signed violation deviation")}</text></svg>`;
  document.getElementById("vvBarSvg").innerHTML = svg;
  document.getElementById("vvLegend").innerHTML =
    `<span class="legend-item"><span class="dot" style="background:#0f7b8a"></span> Positive / high-side</span>
     <span class="legend-item"><span class="dot" style="background:#b3382c"></span> Negative / low-side</span>`;
}

init();
</script>
</body>
</html>
"""
    return (
        html.replace("__SAFE_JSON__", safe_json)
        .replace("__METHOD_PDF_B64__", method_pdf_b64)
        .replace("__GITHUB_URL__", GITHUB_REPO_URL)
    )


# ============================================================================
# Main Study Pipeline
# ============================================================================
def main():
    t_start = time.time()
    out_dir = pathlib.Path(f"Output{OUT_SUFFIX}")
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = pathlib.Path(f"results{OUT_SUFFIX}.json")
    html_path = pathlib.Path(f"dashboard{OUT_SUFFIX}.html")

    if "--dashboard-only" in sys.argv and json_path.exists():
        out = json.loads(json_path.read_text(encoding="utf-8"))
        m_meta = out.get("meta", {})
        method_pdf_b64 = export_methodology_diagram(
            out_dir,
            [sc.get("scale", 1.0) for sc in out.get("scenarios", [])],
            n_buses=m_meta.get("n_buses", 300),
            n_controls=m_meta.get("n_controls", 294),
            n_pg=(out.get("scenarios", [{}])[0]).get("n_pg", 68),
        )
        export_figures_and_tables(out, out_dir)
        write_paper_draft(out, out_dir)
        html_str = build_dashboard_html(json.dumps(out, indent=2), method_pdf_b64=method_pdf_b64)
        html_path.write_text(html_str, encoding="utf-8")
        print(f"Regenerated {html_path}, {out_dir}/, and {out_dir / 'paper_draft.tex'} from {json_path}", flush=True)
        return

    ratings = None
    build_fn = build
    if USE_RATINGS:
        ratings = load_or_make_ratings(build, RATINGS_PATH)
        build_fn = make_rated_build(build, ratings)

    probe = build_fn(1.0)
    n_buses = len(probe.bus)
    n_lines = len(probe.line)
    n_trafos = len(probe.trafo)
    n_gens_total = int(probe.gen["in_service"].astype(bool).sum()) + int(probe.ext_grid["in_service"].astype(bool).sum())
    n_controls = len(probe._C)
    names_ref = [c[0] for c in probe._C]
    n_pg_ref = sum(1 for c in probe._C if c[1] == "P")
    method_pdf_b64 = export_methodology_diagram(out_dir, SCALES, n_buses=n_buses, n_controls=n_controls, n_pg=n_pg_ref)

    # Check if an existing compatible surrogate checkpoint can be loaded directly (avoids 6,144 wasted AC PFs)
    uni = None
    if CKPT_PATH.exists() and not RETRAIN:
        uni = load_unified_surrogates(CKPT_PATH, names_ref)
        if uni is not None:
            print(f"\n[Unified GNN] Loaded checkpoint {CKPT_PATH.resolve()} (hold-out R2: {uni['r2']}; 0 training PFs).", flush=True)

    # Phase A: Calibrate base point + merit-order market dispatch x0 at each scale
    scen_data = {}
    for scale in SCALES:
        t_prep = time.time()
        print(f"\n=== Load scale {scale:.2f}x: base calibration & wholesale market start ===", flush=True)
        net = build_fn(scale)
        C = net._C
        names = [c[0] for c in C]
        kinds = [c[1] for c in C]
        lo = np.array([c[3] for c in C], float)
        hi = np.array([c[4] for c in C], float)
        x_init = np.array([c[5] for c in C], float)
        Pi = [j for j, k in enumerate(kinds) if k == "P"]

        x_cal, base_ok, T_cal = calibrate_base(net, x_init)
        _, b_cal = evaluate(net, x_cal)
        if b_cal["vm"] is None:
            x_cal = x_init.copy()
            _, b_cal = evaluate(net, x_cal)
            T_cal = float(x_cal[Pi].sum())

        x0, b0 = x_cal.copy(), b_cal
        cost_cal = float(b_cal["cost"])
        _, counts_cal = inspect_violations(net, x_cal)
        th_cal = thermal_state(net)

        market = dict(
            requested=bool(MARKET_INIT), used=False,
            reason="" if MARKET_INIT else "disabled (--no-market-init)",
            cost_calibrated=round(cost_cal, 1), counts_calibrated=counts_cal,
            th_over_calibrated=th_cal["n_over"],
        )
        if MARKET_INIT:
            pg_mkt, minfo = market_schedule(net, C, Pi, lo, hi)
            market.update(minfo)
            if pg_mkt is not None:
                found_mkt = False
                for alpha in (1.0, 0.8, 0.5):
                    x_try = x_cal.copy()
                    x_try[Pi] = (1.0 - alpha) * x_cal[Pi] + alpha * pg_mkt
                    _, b_try = evaluate(net, x_try)
                    if b_try["vm"] is not None:
                        x0, b0, found_mkt = x_try, b_try, True
                        market["alpha"] = alpha
                        break
                if found_mkt:
                    dn = np.abs(x0[Pi] - x_cal[Pi]) / np.maximum(hi[Pi] - lo[Pi], 1e-9)
                    market.update(
                        used=True, reason="",
                        n_pg_moved=int((np.abs(x0[Pi] - x_cal[Pi]) > 0.5).sum()),
                        shift_l1_mw=round(float(np.abs(x0[Pi] - x_cal[Pi]).sum()), 1),
                        mean_norm_shift=round(float(dn.mean()), 3),
                        max_norm_shift=round(float(dn.max()), 3),
                    )
                else:
                    market.update(ok=True, used=False, reason="AC power flow diverged at market dispatch; calibrated x0 kept")
                    evaluate(net, x0)

        T0 = float(x0[Pi].sum())
        cost_scale = max(abs(float(b0["cost"])), 1.0)
        start_vio_items, start_vio_counts = inspect_violations(net, x0)
        start_th = thermal_state(net)
        market["cost_start"] = round(float(b0["cost"]), 1)
        market["th_over_start"] = start_th["n_over"]
        print(
            f"   Start x0 ({'market-anchored' if market['used'] else 'calibrated'}): "
            f"cost {b0['cost']:,.0f} $/h | violations {start_vio_counts} (th worst +{start_th['worst_pct_over']:.1f}%)",
            flush=True,
        )

        if uni is None:
            # Need training samples for unified GNN
            rows, samp_stats = generate_samples(
                net, x0, lo, hi, T0, NS, LOCAL_RADIUS,
                rng_seed=int(round(scale * 100)), dscale=DLOAD_PERT,
                include_stage_regimes=bool(MARKET_INIT),
            )
            X = np.array([rw[0] for rw in rows], float)
            Y = np.array([[rw[1]["vidx"], rw[1]["cost"]] for rw in rows], float)
            Z = np.array([rw[1]["aux"] for rw in rows], dtype=np.float32)
            Vm_arr = np.array([rw[1]["vm"] for rw in rows], dtype=np.float32)
            is_local = np.array([rw[2] for rw in rows], dtype=bool)
            s_col = np.array([rw[1].get("scale", scale) for rw in rows], float)
            print(f"   Training samples: {samp_stats['n_converged']}/{samp_stats['n_requested']} converged (thermal_vio={samp_stats['n_thermal']})", flush=True)
        else:
            # Checkpoint loaded -> 0 AC power-flow sampling needed; use Sobol probe points for Global GNN-SHAP
            X = _global_shap_probe_points(net, x0, lo, hi, n_samples=N_GLOBAL_SHAP_SAMPLES)
            Y, Z, Vm_arr, is_local, s_col = None, None, None, None, None
            samp_stats = dict(
                checkpoint_loaded=True,
                n_requested=N_GLOBAL_SHAP_SAMPLES, n_converged=len(X),
                n_global=N_GLOBAL_SHAP_SAMPLES // 2, n_local=N_GLOBAL_SHAP_SAMPLES - N_GLOBAL_SHAP_SAMPLES // 2,
            )

        scen_data[scale] = dict(
            net=net, C=C, names=names, kinds=kinds, lo=lo, hi=hi, x0=x0, T0=T0, b0=b0, cost_scale=cost_scale,
            start_vio_items=start_vio_items, start_vio_counts=start_vio_counts, start_th=start_th,
            market=market, samp_stats=samp_stats,
            X=X, Y=Y, Z=Z, Vm=Vm_arr, is_local=is_local, s_col=s_col, sec_prep=time.time() - t_prep,
        )

    # Phase B: Train unified load-aware GNN if not loaded from disk
    if uni is None:
        X_cat = np.vstack([np.hstack([d["X"], d["s_col"][:, None]]) for d in scen_data.values()])
        Y_cat = np.vstack([d["Y"] for d in scen_data.values()])
        Z_cat = np.concatenate([d["Z"] for d in scen_data.values()], axis=0)
        Vm_cat = np.vstack([d["Vm"] for d in scen_data.values()])
        loc_cat = np.concatenate([d["is_local"] for d in scen_data.values()])
        grp_cat = np.concatenate([np.full(len(d["X"]), float(sc)) for sc, d in scen_data.items()])
        print(f"\n[Unified GNN] Training ONE load-aware surrogate pair on {len(X_cat)} pooled samples ...", flush=True)
        t_tr = time.time()
        uni = train_unified_surrogates(probe, X_cat, Y_cat, Z=Z_cat, is_local=loc_cat, Vm=Vm_cat, group=grp_cat)
        save_unified_surrogates(CKPT_PATH, uni, names_ref)
        print(f"[Unified GNN] Trained in {time.time() - t_tr:.1f}s (hold-out R2: {uni['r2']}); saved {CKPT_PATH.resolve()}", flush=True)

    viol_model, viol_zs, cost_model = uni["viol_model"], uni["viol_zs"], uni["cost_model"]
    has_ft_pool = all(d["Y"] is not None for d in scen_data.values())
    if has_ft_pool:
        ft_X_all = np.vstack([np.hstack([d["X"], d["s_col"][:, None]]) for d in scen_data.values()])
        ft_Y_all = np.vstack([d["Y"] for d in scen_data.values()])
        ft_Z_all = np.concatenate([d["Z"] for d in scen_data.values()], axis=0)
        ft_Vm_all = np.vstack([d["Vm"] for d in scen_data.values()])
    else:
        ft_X_all = ft_Y_all = ft_Z_all = ft_Vm_all = None

    # Phase C: Per-scenario Global GNN-SHAP + Two-Stage Market-Preserving Adaptive OPF
    scenarios_out = []
    for scale in SCALES:
        t_sc = time.time()
        sd = scen_data[scale]
        print(f"\n=== Load scale {scale:.2f}x: Two-Stage Market-Preserving Control Selection ===", flush=True)
        net, C, names, kinds = sd["net"], sd["C"], sd["names"], sd["kinds"]
        lo, hi, x0, b0, cost_scale = sd["lo"], sd["hi"], sd["x0"], sd["b0"], sd["cost_scale"]
        start_vio_items, start_vio_counts, start_th = sd["start_vio_items"], sd["start_vio_counts"], sd["start_th"]
        X, Y, Z, Vm_arr, is_local = sd["X"], sd["Y"], sd["Z"], sd["Vm"], sd["is_local"]

        shap_res, _, (viol_model, viol_zs, cost_model) = shap_analysis(
            net, X, Y, names, Z=Z, is_local=is_local, return_models=True, Vm=Vm_arr,
            models=(viol_model, viol_zs, cost_model), scale=scale, train_info=uni,
        )
        rank_shap = [names[i] for i in np.argsort(-np.array(shap_res["imp"]["comb"]))]

        Pi = [j for j, k in enumerate(kinds) if k == "P"]
        pool = [j for j, k in enumerate(kinds) if k != "P"]
        n_pg = len(Pi)
        n_vg = sum(1 for k in kinds if k in ("V", "Vs"))
        n_t = sum(1 for k in kinds if k == "T")
        n_q = sum(1 for k in kinds if k == "Q")

        ft_data = dict(X=ft_X_all, Y=ft_Y_all, Z=ft_Z_all, Vm=ft_Vm_all) if has_ft_pool else None

        # Phase 1: Run each of the 4 methods (Stage 1 V/T/Qsh with Pg frozen -> Stage 2 top Pg only if needed)
        mode_logs, mode_states = {}, {}
        for mode in METHODS:
            evaluate(net, x0)
            logs_m, st_m = adaptive_pricing(
                net, x0, lo, hi, Pi, pool, names, cost_scale, mode,
                STAGE1_ROUNDS, STAGE2_ROUNDS,
                model=viol_model, zs=viol_zs, cost_model=cost_model,
                diagnose=True, x_base=x0, ft_data=ft_data, scale=scale,
                global_viol_share=shap_res["imp"]["viol"], global_cost_share=shap_res["imp"]["cost"],
            )
            mode_logs[mode] = logs_m
            mode_states[mode] = st_m

        # Phase 2: Equal-round cost refinement (methods that cleared in Stage 1 never touch Pg!)
        max_rounds = max((len(v) for v in mode_logs.values()), default=0)
        max_s1_rounds = max((sum(1 for rec, _ in v if rec.get("stage", 1) == 1) for v in mode_logs.values()), default=0)
        for mode in METHODS:
            logs_m = mode_logs[mode]
            cleared_in_s1 = bool(logs_m and logs_m[-1][0]["vio"] == 0 and logs_m[-1][0].get("stage", 1) == 1)
            tgt = max_s1_rounds if cleared_in_s1 else max_rounds
            if len(logs_m) < tgt:
                logs_m, st_m = adaptive_pricing(
                    net, x0, lo, hi, Pi, pool, names, cost_scale, mode,
                    STAGE1_ROUNDS, STAGE2_ROUNDS,
                    model=viol_model, zs=viol_zs, cost_model=cost_model,
                    diagnose=True, state=mode_states[mode], target_rounds=tgt,
                    x_base=x0, ft_data=ft_data, scale=scale,
                    global_viol_share=shap_res["imp"]["viol"], global_cost_share=shap_res["imp"]["cost"],
                )
                mode_logs[mode] = logs_m
                mode_states[mode] = st_m

        # Equal-PF-budget All controls baseline
        evaluate(net, x0)
        eq_maxit = max(1, max_rounds) * MAXIT
        max_pfs = max((logs[-1][0]["total_pfs"] for logs in mode_logs.values() if logs), default=MAXIT * 20)
        r_all, vm_all = solve_equal_pf_budget(
            net, x0, list(range(len(C))), "All controls", "all", len(C),
            cost_scale, eq_maxit, max_pfs,
        )
        x_all = np.array(r_all["x_final"])
        _, b_all = evaluate(net, x_all)
        _, counts_all = inspect_violations(net, x_all)
        th_all = thermal_state(net)
        pg_arr = np.array(Pi, dtype=int)
        dpg_all = x_all[pg_arr] - x0[pg_arr]
        dn_all = np.abs(x_all - x0) / np.maximum(hi - lo, 1e-9)
        r_all["vio_counts"] = counts_all
        r_all["th"] = dict(n_over=th_all["n_over"], ov_sum=round(th_all["ov_sum"], 4), worst_pct_over=round(th_all["worst_pct_over"], 1))
        r_all["moved_pg"] = int((np.abs(dpg_all) > 0.5).sum())
        r_all["moved_vtq"] = int(((dn_all > 1e-3) & (np.array(kinds) != "P")).sum())
        r_all["shift_mw"] = round(float(np.abs(dpg_all).sum()), 1)
        r_all["max_shift_mw"] = round(float(np.abs(dpg_all).max()) if len(dpg_all) else 0.0, 1)
        print(
            f"   [All controls] equal-budget AC-OPF | vio {r_all['vio']} (th {th_all['n_over']}, V {counts_all['V']}, Q {counts_all['Q']}) | "
            f"cost {r_all['cost']:,.1f} | shift {r_all['shift_mw']} MW | {r_all['evals']} PFs / {r_all['sec']}s",
            flush=True,
        )

        ref_cost = reference_opf(scale)
        runs_out = [r_all]
        volt_series = {}
        for mode in METHODS:
            logs_m = mode_logs[mode]
            if logs_m:
                last_rec, last_vm = logs_m[-1]
                runs_out.append(last_rec)
                if last_vm is not None:
                    v_key = "p_shap" if mode == "shap" else mode
                    volt_series[v_key] = np.round(np.asarray(last_vm, float)[net._vb], 4).tolist()
        if vm_all is not None:
            volt_series["all"] = np.round(np.asarray(vm_all, float)[net._vb], 4).tolist()

        candidates_best = [
            (r["vio"], r["cost"], r["label"], r.get("vm_vec"))
            for r in (
                [dict(vio=r_all["vio"], cost=r_all["cost"], label="All controls", vm_vec=vm_all)]
                + [dict(vio=logs[-1][0]["vio"], cost=logs[-1][0]["cost"], label=logs[-1][0]["label"], vm_vec=logs[-1][1])
                   for logs in mode_logs.values() if logs]
            )
            if r.get("vm_vec") is not None
        ]
        candidates_best.sort(key=lambda t: (t[0], t[1]))
        best_lbl, best_vm_full = (candidates_best[0][2], candidates_best[0][3]) if candidates_best else ("Start", b0["vm"])

        volt_out = dict(
            buses=[int(b) + 1 for b in net._vb],
            start=np.round(np.asarray(b0["vm"], float)[net._vb], 4).tolist(),
            best=np.round(np.asarray(best_vm_full, float)[net._vb], 4).tolist(),
            label=best_lbl,
            vmin=round(float(np.min(net._vmin[net._vb])), 4),
            vmax=round(float(np.max(net._vmax[net._vb])), 4),
            **volt_series,
        )

        controls_meta = [
            dict(
                name=c[0], kind=c[1], lo=round(float(c[3]), 4), hi=round(float(c[4]), 4),
                unit=("MW" if c[1] == "P" else ("pu" if c[1] in ("V", "Vs") else ("tap" if c[1] == "T" else "Mvar"))),
            )
            for c in C
        ]

        scenarios_out.append(dict(
            scale=float(scale),
            load_mw=round(float(net.load["p_mw"].sum()), 2),
            n_pg=n_pg, n_vg=n_vg, n_t=n_t, n_q=n_q,
            names=names, controls_meta=controls_meta,
            sampling_stats=sd["samp_stats"],
            market=sd["market"],
            start=dict(
                cost=round(float(b0["cost"]), 3), vio=int(b0["vio"]),
                vio_items=start_vio_items, vio_counts=start_vio_counts,
                thermal=dict(n_over=start_th["n_over"], ov_sum=round(start_th["ov_sum"], 4), worst_pct_over=round(start_th["worst_pct_over"], 1)),
            ),
            ref=ref_cost,
            imp=shap_res["imp"], r2=shap_res["r2"], aux_r2=shap_res.get("aux_r2", {}),
            **({"r2_baseline": shap_res["r2_baseline"]} if "r2_baseline" in shap_res else {}),
            bees=shap_res["bees"], rank_shap=rank_shap,
            adaptive_pricing={m: [rec for rec, _ in mode_logs[m]] for m in METHODS},
            runs=runs_out, volt=volt_out,
            sec_total=round(time.time() - t_sc + sd["sec_prep"], 1),
        ))

    meta_out = dict(
        case=f"MATPOWER IEEE {n_buses}-bus (case300)",
        n_buses=n_buses, n_lines=n_lines, n_trafos=n_trafos, n_gens_total=n_gens_total, n_controls=n_controls,
        samples=NS, local_radius=LOCAL_RADIUS,
        stage1_rounds=STAGE1_ROUNDS, stage2_rounds=STAGE2_ROUNDS,
        adaptive_rounds=ADAPTIVE_ROUNDS, maxit=MAXIT,
        gnn_layers=GNN_LAYERS, gnn_hidden=GNN_HIDDEN, physics_aware=PHYSICS_AWARE,
        market_init=MARKET_INIT, use_ratings=USE_RATINGS,
        ratings=({k: ratings[k] for k in ("margin", "floor_mva", "from_scale")} if ratings else None),
        methods=list(METHODS),
        unified_surrogate=dict(
            checkpoint=str(CKPT_PATH), load_aware=True, scales=[float(s) for s in SCALES],
            dload_pert=DLOAD_PERT, n_train=int(uni.get("n_train", 0)), r2=uni.get("r2", {}),
        ),
        sec_total=round(time.time() - t_start, 1),
    )
    out = dict(meta=meta_out, scenarios=scenarios_out)

    json_str = json.dumps(out, indent=2)
    json_path.write_text(json_str, encoding="utf-8")
    export_figures_and_tables(out, out_dir)
    write_paper_draft(out, out_dir)
    html_str = build_dashboard_html(json_str, method_pdf_b64=method_pdf_b64)
    html_path.write_text(html_str, encoding="utf-8")
    print(
        f"\nDone in {meta_out['sec_total']}s -> {json_path}, {html_path}, {out_dir}/, and {out_dir / 'paper_draft.tex'}",
        flush=True,
    )


if __name__ == "__main__":
    main()


