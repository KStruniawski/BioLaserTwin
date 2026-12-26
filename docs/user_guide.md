# BioLaserTwin User Guide

## Installation

```bash
pip install biolaser-twin
# Or from source:
pip install -e ".[dev]"
```

## Quickstart: Forward Simulation & Feature Extraction

```python
import numpy as np
from biolaser_twin.simulator import FabryPerotConfig, FabryPerotTruthSimulator, trajectory_to_truth_states
from biolaser_twin.simulator.kinetics import MECHANISM_ZOO, solve_pbe
from biolaser_twin.extractor import extract_sweep_features

traj = solve_pbe(MECHANISM_ZOO["M2"], np.array([0.0, 240.0]))
state = trajectory_to_truth_states(traj, tht_conc_mm=3.0, cavity_length_um=30.0)[1]

sim = FabryPerotTruthSimulator(FabryPerotConfig(cavity_length_um=30.0, level=1, seed=7))
bundle = sim.render_pump_sweep(state, excitation_nm=445.0, pump_energies_uj=np.geomspace(10.0, 250.0, 8))
feats = extract_sweep_features(bundle.frames, bundle.wavelengths_nm, bundle.pump_energies_uj)
print(feats.mean_fsr_nm, feats.threshold_energy_uj, feats.lasing_detected)
```

## Custom Mirror Reflectance (`MirrorSpectrum`)

Users can inject custom mirror spectra from CSV/TSV or JSON files via `load_mirror_spectrum`:

```python
from biolaser_twin.simulator import FabryPerotConfig, FabryPerotTruthSimulator, load_mirror_spectrum

ms = load_mirror_spectrum("my_mirror.csv")  # columns: wavelength_nm, reflectance (or R / T)
sim = FabryPerotTruthSimulator(FabryPerotConfig(mirror_spectrum=ms, level=1))
```

- `MirrorSpectrum` validates strictly increasing `wavelength_nm`, `0 <= R <= 1`, and `R + T <= 1` when `transmittance` is supplied.
- If only `transmittance` (`T`) is provided, `load_mirror_spectrum` assumes lossless `R = 1 - T` and emits a `UserWarning`.

## Custom Gain Envelope (`GainEnvelopeParams`)

```python
from biolaser_twin.simulator import GainEnvelopeParams, FabryPerotConfig

gp = GainEnvelopeParams(center_nm=480.0, sigma_nm=12.0, g0_coeff=0.05)
cfg = FabryPerotConfig(gain_params=gp, level=1)
```

Passing `gain_params=None` (the default) reproduces `v0.2.0` outputs bit-for-bit.

## FSR Ambiguity Diagnostics

`extract_sweep_features(..., fsr_mode="median")` emits `FSRAmbiguityWarning` and sets `feats.fsr_ambiguous = True` when fewer than 3 peaks are found, spacing CV exceeds `0.40`, suppressed half-modes are detected, or peak separation approaches the spectrometer PSF limit. Pass `fsr_mode="strict"` to raise `ValueError` instead of falling back.

## Parameter Selection Guide

- **Pump energy ladder (`pump_energies_uj`)**: Span roughly $0.2\times$ to $4\times E_{\mathrm{th}}$ (e.g., `np.geomspace(5.0, 80.0, 10)` for `bound_tht_um=None` at `tht_conc_mm=3.0`) so both the sub-threshold fluorescence baseline and the above-threshold lasing slope are sampled without saturating the 16-bit ADC (`65535`).
- **Spectrometer resolution (`spec_psf_fwhm_nm`)**: Keep $\mathrm{PSF}_{\mathrm{FWHM}} < 0.5 \times \mathrm{FSR}$ (note that `level=2` doubles `spec_psf_fwhm_nm` internally).
- **PBE grid resolution**: Use the default `(96, 224)` grid (`320` bins) for fast sweeps ($\sim 1\%$ $\mu_2$ accuracy) and `(96, 448)` (`544` bins) when $\le 0.4\%$ $\mu_2$ accuracy is needed.
- **Kinetic inversion conditioning**: Prefer $\ge 4$ initial monomer concentrations ($20$--$80\,\mu\mathrm{M}$) and $\le 5\%$ relative observation noise to keep $\kappa(J^T J)$ well-conditioned.
