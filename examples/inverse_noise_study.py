"""Multi-noise Monte Carlo inversion study for AmyloFitGlobalNLSSolver (2 vs 4 concentrations)."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from biolaser_twin.identifiability import (
    KineticObservableConfig,
    nominal_kinetic_forward_observables,
)
from biolaser_twin.identifiability.observability import observation_noise_std
from biolaser_twin.solvers import AmyloFitGlobalNLSSolver


def _condition_number_at_truth(
    theta_true: np.ndarray,
    times: np.ndarray,
    m0_vals: list[float],
    cfg_base: KineticObservableConfig,
    eps: float = 1e-4,
) -> float:
    d = len(theta_true)
    cols = []
    for m0 in m0_vals:
        cfg_i = replace(cfg_base, c_total_um=m0)
        y0 = nominal_kinetic_forward_observables(theta_true, times, cfg_i)
        sc = observation_noise_std(y0, cfg_i)
        jac_i = np.zeros((y0.size, d), dtype=float)
        for j in range(d):
            dp = np.zeros(d)
            dp[j] = eps
            yp = nominal_kinetic_forward_observables(theta_true + dp, times, cfg_i)
            ym = nominal_kinetic_forward_observables(theta_true - dp, times, cfg_i)
            jac_i[:, j] = ((yp - ym) / (2.0 * eps * sc)).reshape(-1)
        cols.append(jac_i)
    j_full = np.vstack(cols)
    jtj = j_full.T @ j_full
    return float(np.linalg.cond(jtj))


def main() -> None:
    times = np.linspace(0.0, 480.0, 13)
    theta_true = np.array([-8.5, -1.3, -7.0, -0.5])
    cfg_base = KineticObservableConfig(observable_set="full_lasing", s_sigma_known=True, c_total_um=30.0)
    noise_levels = [0.005, 0.01, 0.02, 0.05, 0.10]
    conc_sets = {
        "2_conc": [30.0, 60.0],
        "4_conc": [20.0, 40.0, 60.0, 80.0],
    }
    n_seeds = 8

    summary: dict[str, object] = {"theta_true": theta_true.tolist(), "designs": {}}
    for label, m0_vals in conc_sets.items():
        clean_series = [
            nominal_kinetic_forward_observables(theta_true, times, replace(cfg_base, c_total_um=m0))
            for m0 in m0_vals
        ]
        cond_jtj = _condition_number_at_truth(theta_true, times, m0_vals, cfg_base)
        noise_out: dict[str, object] = {}
        for nl in noise_levels:
            l2_errs = []
            for seed in range(n_seeds):
                rng = np.random.default_rng(1000 + seed)
                y_noisy = [
                    y + rng.normal(0.0, nl * np.maximum(1.0, np.abs(y)))
                    for y in clean_series
                ]
                theta_init = theta_true + rng.uniform(-0.25, 0.25, size=4)
                fits = AmyloFitGlobalNLSSolver(cfg_base, seed=seed).fit_predict_multi(
                    [times] * len(m0_vals), y_noisy, m0_vals, theta_init=theta_init, n_laplace=2
                )
                l2_errs.append(float(np.linalg.norm(fits[0].theta_log10 - theta_true)))
            arr = np.asarray(l2_errs, dtype=float)
            q25, q50, q75 = np.percentile(arr, [25.0, 50.0, 75.0])
            noise_out[f"{nl:.3f}"] = {
                "median_l2": round(float(q50), 5),
                "iqr_l2": round(float(q75 - q25), 5),
                "p25_l2": round(float(q25), 5),
                "p75_l2": round(float(q75), 5),
            }
        summary["designs"][label] = {
            "m0_um": m0_vals,
            "cond_jtj": round(cond_jtj, 2),
            "noise_levels": noise_out,
        }

    out_dir = Path(__file__).resolve().parent / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "inverse_noise_study.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
