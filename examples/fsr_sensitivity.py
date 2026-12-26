"""FSR and threshold feature-extractor sensitivity study across fidelity, PSF, and window settings."""

from __future__ import annotations

import json
from pathlib import Path
import warnings

import numpy as np

from biolaser_twin.extractor.frame_features import FSRAmbiguityWarning, extract_sweep_features
from biolaser_twin.simulator import FabryPerotConfig, FabryPerotTruthSimulator, TruthSampleState


def main() -> None:
    n0 = 1.345
    l_um = 30.0
    state = TruthSampleState(
        refractive_index=n0,
        cavity_length_um=l_um,
        microviscosity_cp=2.5,
        bound_fraction=0.65,
        scattering_loss_cm1=0.25,
        tht_conc_mm=3.0,
        bound_tht_um=None,
    )
    pumps = np.geomspace(5.0, 80.0, 10)
    n_seeds = 12
    configs = [
        ("L0_ideal", 0, None, 0.15, (460.0, 520.0)),
        ("L1_dispersion", 1, None, 0.15, (460.0, 520.0)),
        ("L2_jitter3pct", 2, 0.03, 0.15, (460.0, 520.0)),
        ("L2_default8pct", 2, None, 0.15, (460.0, 520.0)),
        ("L2_coarse_psf", 2, 0.03, 1.25, (460.0, 520.0)),
        ("L2_narrow_win", 2, 0.03, 0.15, (481.0, 487.0)),
    ]

    rows: list[dict[str, object]] = []
    for label, level, jitter, psf_nm, (w_lo, w_hi) in configs:
        n_g = n0 + (0.0194 if level >= 1 else 0.0)
        fsr_ana = float((485.0**2) / (2.0 * n_g * l_um * 1000.0))
        biases = []
        lasing_flags = []
        ambig_flags = []

        for seed in range(n_seeds):
            sim = FabryPerotTruthSimulator(
                FabryPerotConfig(
                    cavity_length_um=l_um,
                    refractive_index=n0,
                    level=level,
                    pump_jitter_rel=jitter,
                    spec_psf_fwhm_nm=psf_nm,
                    lambda_min_nm=w_lo,
                    lambda_max_nm=w_hi,
                    n_spatial_px=8,
                    seed=500 + seed,
                )
            )
            bundle = sim.render_pump_sweep(state, 445.0, pumps)
            with warnings.catch_warnings(record=True):
                warnings.simplefilter("always", FSRAmbiguityWarning)
                feats = extract_sweep_features(
                    bundle.frames,
                    bundle.wavelengths_nm,
                    bundle.pump_energies_uj,
                    spec_psf_fwhm_nm=psf_nm,
                    dark_frames=bundle.dark_frames,
                    nominal_cavity_um=l_um,
                )
            lasing_flags.append(bool(feats.lasing_detected))
            ambig_flags.append(bool(feats.fsr_ambiguous))
            if feats.mean_fsr_nm is not None:
                biases.append(float(feats.mean_fsr_nm - fsr_ana))

        b_arr = np.asarray(biases, dtype=float)
        p5, p50, p95 = np.percentile(b_arr, [5.0, 50.0, 95.0]) if b_arr.size else (0.0, 0.0, 0.0)
        rows.append(
            {
                "config": label,
                "fsr_analytical_nm": round(fsr_ana, 4),
                "median_bias_nm": round(float(p50), 4),
                "p05_bias_nm": round(float(p5), 4),
                "p95_bias_nm": round(float(p95), 4),
                "lasing_detection_rate": round(float(np.mean(lasing_flags)), 3),
                "ambiguity_flag_rate": round(float(np.mean(ambig_flags)), 3),
            }
        )

    out_dir = Path(__file__).resolve().parent / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "fsr_sensitivity.json"
    out_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
