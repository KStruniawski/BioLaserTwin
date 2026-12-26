# Troubleshooting

## 1. `FSRAmbiguityWarning` or `ValueError` in `fsr_mode="strict"`
- **Cause**: Narrow spectral window (`< 3` longitudinal modes), attenuated alternate comb modes, or coarse spectrometer PSF (`spec_psf_fwhm_nm >= 0.8 * FSR`) merging adjacent peaks.
- **Fix**: Widen `[lambda_min_nm, lambda_max_nm]`, increase cavity length `cavity_length_um` (smaller FSR) only if PSF resolves it, or use `fsr_mode="median"` when downstream masking handles `fsr_ambiguous=True`.

## 2. `ValueError: mirror_spectrum wavelength grid does not cover the configured spectral window`
- **Cause**: Supplied `MirrorSpectrum` does not span `[lambda_min_nm, lambda_max_nm]` (accounting for `dbr_shift_nm`).
- **Fix**: Provide mirror data covering at least `[lambda_min_nm - dbr_shift_nm, lambda_max_nm - dbr_shift_nm]`.

## 3. Censored Thresholds (`lasing_detected=False`, `threshold_energy_uj=None`)
- **Cause**: Pump sweep maximum energy is below $E_{\mathrm{th}}$ (e.g., high scattering loss or low bound ThT).
- **Fix**: Extend `pump_energies_uj` upper bound or use `build_observation_record` / `extract_kinetic_observable_series`, which explicitly mask censored `e_th` entries.

## 4. Slow Test Execution or High CPU Thread Contention
- **Fix**: Set `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1` (configured automatically in `tests/conftest.py` via `torch.set_num_threads(1)`). Use `pytest -m "not slow"` for fast local checks (~2 min; `137.7 s` in reference log) and `pytest -v` for the full verification suite.
