# Data Provenance

## 1. SGGW Dielectric DBR Mirror Spectra (`biolaser_twin/simulator/sggw_dbr_mirror_spectra.json`)
- **Source**: Digitized from the SGGW dielectric distributed Bragg reflector (DBR) characterization (`353`–`698` nm, `1` nm grid).
- **Columns**:
  - `experiment_T_0deg`: Measured normal-incidence transmittance $T_{\mathrm{exp}}(0^\circ)$.
  - `experiment_R_0deg_inferred`: Normal-incidence reflectance inferred under the lossless dielectric approximation $R = 1 - T_{\mathrm{exp}}(0^\circ)$ (used as the default `dbr_curve="experiment_R_0deg_inferred"`).
  - `experiment_R_20deg`: Measured oblique-incidence ($20^\circ$) reflectance (retained for reference; blue-shifted relative to normal incidence and not used for normal-incidence cavity rendering).
  - `tmm_digitized_T_0deg`, `tmm_digitized_R_0deg`: Digitized Transfer-Matrix Method (TMM) normal-incidence design curves.

## 2. Experimental Microcavity Dataset (`spectra-96` ROI Exemplar)
- **Origin**: Experimental ThT-doped amyloid-fibril Fabry–Pérot microcavity measurements recorded at the University of Warsaw / SGGW biophotonics setup (shared with collaborator consent for software validation).
- **Raw Archive vs Bundled Subset**: The full raw `.spe` imaging archive spans tens of gigabytes of spatially resolved spectrometer frames. `BioLaserTwin` bundles only the compact digitized `spectra-96` reference file (`sggw_exp_lasing_spectrum_96.json`, containing the seven resolved mode wavelengths, relative amplitudes, and experimental metadata) used for the illustrative cavity-mode-spacing comparison, without redistributing raw `.spe` binaries.
