"""Nested mesh-convergence study (1x, 1.5x, 2x, 4x) and independent Julia OrdinaryDiffEq check."""

from __future__ import annotations

import json
import math
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np

from biolaser_twin.simulator import compute_aggregate_scattering_cm1
from biolaser_twin.simulator.kinetics import MECHANISM_ZOO, build_log_pivot_grid, solve_pbe


def _rel_l_inf(a: np.ndarray, b: np.ndarray, floor: float = 1e-12) -> float:
    return float(np.max(np.abs(a - b)) / max(float(np.max(np.abs(b))), floor))


def _richardson_and_gci(e_1x: float, e_2x: float, r: float = 2.0, f_s: float = 1.25) -> dict[str, float]:
    """Compute observed order p and Roache Grid Convergence Index from 1x/2x errors vs 4x."""
    if e_2x <= 1e-14 or e_1x <= e_2x:
        return {"p_obs": 1.0, "gci_1x_pct": 100.0 * f_s * e_1x, "gci_2x_pct": 100.0 * f_s * e_2x}
    p_obs = float(np.clip(math.log(e_1x / e_2x, r), 0.5, 4.0))
    denom = max((r**p_obs) - 1.0, 1e-6)
    gci_1x = 100.0 * f_s * e_1x / denom
    gci_2x = 100.0 * f_s * e_2x / denom
    return {"p_obs": p_obs, "gci_1x_pct": gci_1x, "gci_2x_pct": gci_2x}


def run_julia_comparison(pivots: np.ndarray, times: np.ndarray, py_traj) -> dict[str, float] | None:
    """Solve M2 PBE independently in Julia (OrdinaryDiffEq.RadauIIA5) and compare M and mu2."""
    julia_bin = shutil.which("julia")
    if julia_bin is None:
        return None
    jl_script = Path(__file__).resolve().parent / "julia_pbe_check.jl"
    if not jl_script.exists():
        return None
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        piv_csv = tmp / "pivots.csv"
        t_csv = tmp / "times.csv"
        out_csv = tmp / "julia_out.csv"
        np.savetxt(piv_csv, pivots, delimiter=",")
        np.savetxt(t_csv, times, delimiter=",")
        proc = subprocess.run(
            [julia_bin, str(jl_script), str(piv_csv), str(t_csv), str(out_csv)],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0 or not out_csv.exists():
            return {"error": proc.stderr.strip()}
        jl_data = np.loadtxt(out_csv, delimiter=",")
    m_jl = jl_data[:, 1]
    mu2_jl = jl_data[:, 2]
    return {
        "max_rel_diff_M_mass": _rel_l_inf(py_traj.m_mass_um, m_jl, floor=py_traj.c_total_um),
        "max_rel_diff_mu2": _rel_l_inf(py_traj.m2_second_moment_um, mu2_jl, floor=1.0),
    }


def main() -> None:
    times = np.linspace(0.0, 600.0, 25)
    grid_specs = [
        ("1x", 96, 224),
        ("1.5x", 96, 336),
        ("2x", 96, 448),
        ("4x", 96, 896),
    ]
    results: dict[str, object] = {"grids": [], "mechanisms": {}, "julia_4x_M2": None}
    pivots_map = {
        label: build_log_pivot_grid(q_min=4, l_max=1e5, n_discrete=nd, n_log_bins=nl)
        for label, nd, nl in grid_specs
    }
    results["grids"] = [
        {"label": label, "n_discrete": nd, "n_log_bins": nl, "total_bins": int(len(pivots_map[label]))}
        for label, nd, nl in grid_specs
    ]

    trajs_m2 = {}
    for mech_name in ("M2", "M4"):
        spec = MECHANISM_ZOO[mech_name]
        trajs = {
            label: solve_pbe(spec, times, pivots=pivots_map[label])
            for label, _, _ in grid_specs
        }
        if mech_name == "M2":
            trajs_m2 = trajs
        ref = trajs["4x"]
        scat_ref = compute_aggregate_scattering_cm1(ref)

        mech_out: dict[str, object] = {}
        for label in ("1x", "1.5x", "2x"):
            tr = trajs[label]
            scat = compute_aggregate_scattering_cm1(tr)
            mech_out[label] = {
                "rel_err_M_mass_vs_4x": _rel_l_inf(tr.m_mass_um, ref.m_mass_um, floor=ref.c_total_um),
                "rel_err_mu2_vs_4x": _rel_l_inf(tr.m2_second_moment_um, ref.m2_second_moment_um, floor=1.0),
                "rel_err_scat_vs_4x": _rel_l_inf(scat, scat_ref, floor=1e-6),
                "max_rel_mass_error": float(tr.max_rel_mass_error),
            }
        mech_out["4x"] = {"max_rel_mass_error": float(ref.max_rel_mass_error)}
        mech_out["gci_mu2"] = _richardson_and_gci(
            mech_out["1x"]["rel_err_mu2_vs_4x"],
            mech_out["2x"]["rel_err_mu2_vs_4x"],
        )
        mech_out["gci_scat"] = _richardson_and_gci(
            mech_out["1x"]["rel_err_scat_vs_4x"],
            mech_out["2x"]["rel_err_scat_vs_4x"],
        )
        results["mechanisms"][mech_name] = mech_out

    results["julia_4x_M2"] = run_julia_comparison(pivots_map["4x"], times, trajs_m2["4x"])

    out_dir = Path(__file__).resolve().parent / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "mesh_convergence.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
