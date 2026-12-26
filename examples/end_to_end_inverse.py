"""Connected end-to-end forward-to-inverse pipeline using AmyloFitGlobalNLSSolver."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
import time

import numpy as np

from biolaser_twin.extractor import extract_sweep_features
from biolaser_twin.identifiability import (
    KineticObservableConfig,
    nominal_kinetic_forward_observables,
)
from biolaser_twin.observations import (
    calibrate_kinetic_adapter_from_dev,
    extract_kinetic_observable_series,
)
from biolaser_twin.simulator import (
    FabryPerotConfig,
    FabryPerotTruthSimulator,
    SampleHistory,
    trajectory_to_truth_states,
)
from biolaser_twin.simulator.kinetics import MECHANISM_ZOO, solve_pbe
from biolaser_twin.solvers import AmyloFitGlobalNLSSolver


def _simulate_observed_features(
    c_total_um: float,
    times_min: np.ndarray,
    pump_energies_uj: np.ndarray,
    seed: int,
) -> tuple[list, np.ndarray, np.ndarray]:
    spec = replace(MECHANISM_ZOO["M4"], c_total_um=c_total_um)
    traj = solve_pbe(spec, times_min)
    states = trajectory_to_truth_states(traj, tht_conc_mm=3.0, cavity_length_um=30.0)
    sim = FabryPerotTruthSimulator(
        FabryPerotConfig(cavity_length_um=30.0, level=1, n_spatial_px=8, seed=seed)
    )
    history = SampleHistory()
    feats_list = []
    for st in states:
        bundle, history = sim.render_pump_sweep_with_history(
            st, excitation_nm=445.0, pump_energies_uj=pump_energies_uj, history=history
        )
        feats_list.append(
            extract_sweep_features(bundle.frames, bundle.wavelengths_nm, bundle.pump_energies_uj)
        )
    return feats_list, traj.oligomer_um, traj.m_mass_um


def main() -> None:
    t0 = time.perf_counter()
    times = np.linspace(0.0, 480.0, 13)
    pumps = np.geomspace(8.0, 260.0, 8)

    # 1. Calibrate kinetic adapter on an independent dev trajectory (c_total = 45 uM, M4)
    dev_feats, _, _ = _simulate_observed_features(45.0, times, pumps, seed=101)
    theta_nom_ref = np.array([-7.3, -1.4, -6.6, -2.1])
    cfg_dev = KineticObservableConfig(observable_set="full_lasing", s_sigma_known=True, c_total_um=45.0)
    y_nom_dev = nominal_kinetic_forward_observables(theta_nom_ref, times, cfg_dev)
    adapter = calibrate_kinetic_adapter_from_dev(dev_feats, y_nom_dev, max_pump_uj=float(pumps[-1]))

    # 2. Simulate held-out test trajectories (30 uM and 60 uM) through full FP simulator + extractor
    test_m0 = [30.0, 60.0]
    y_obs_list = []
    true_q1 = []
    for idx, m0 in enumerate(test_m0):
        feats_m0, olig_m0, _ = _simulate_observed_features(m0, times, pumps, seed=200 + idx)
        y_m0, _ = extract_kinetic_observable_series(
            feats_m0, adapter=adapter, max_pump_uj=float(pumps[-1]), observable_set="full_lasing"
        )
        y_obs_list.append(y_m0)
        trap_fn = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
        area = float(trap_fn(4.0 * olig_m0, times))
        true_q1.append(area / ((times[-1] - times[0]) * m0))

    # 3. Multi-concentration global NLS inversion
    cfg_fit = KineticObservableConfig(observable_set="full_lasing", s_sigma_known=True, c_total_um=30.0)
    fits = AmyloFitGlobalNLSSolver(cfg_fit, seed=7).fit_predict_multi(
        [times, times], y_obs_list, test_m0, theta_init=theta_nom_ref + np.array([0.2, -0.1, 0.2, -0.1])
    )

    out = {
        "runtime_s": round(time.perf_counter() - t0, 3),
        "theta_hat_log10": [round(float(v), 4) for v in fits[0].theta_log10],
        "theta_std_log10": [round(float(v), 4) for v in fits[0].theta_std],
        "q1_true": [round(float(v), 5) for v in true_q1],
        "q1_fit": [round(float(f.q1_mean), 5) for f in fits],
        "q2_fit": [round(float(f.q2_mean), 5) for f in fits],
    }
    out_dir = Path(__file__).resolve().parent / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "end_to_end_inverse.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
