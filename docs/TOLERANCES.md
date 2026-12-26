# Numerical Tolerance Policy (`BioLaserTwin v0.3.0`)

1. **PBE Stoichiometric Mass Conservation**:
   - Fragmentation matrix column mass leak normalized by gross flux: $\le 64\,\varepsilon_{\mathrm{mach}}$ (`np.finfo(float).eps`).
   - Full ODE trajectory `max_rel_mass_error`: $< 10^{-8}$ across all 7 mechanisms (`M0`–`M5`, `M_w`).
2. **Mesh Convergence & Cross-Language Audit**:
   - `1x` (`96 + 224` = `320` bins) vs `4x` (`96 + 896` = `975` bins): relative $L_\infty$ error $\le 1.5\%$ on $\mu_2$ and RGD scattering (observed `1.06%` for `M2`, `1.08%` for `M4`); `2x` (`96 + 448` = `544` bins) vs `4x`: $\le 1.0\%$ (observed `0.34%` for `M2`, `0.35%` for `M4`; Roache $\mathrm{GCI}_{2\times} = 0.20\%$).
   - Independent Julia `OrdinaryDiffEq.jl` (`Rodas5P`, `reltol=1e-9, abstol=1e-11`) cross-check on `4x` M2 grid: relative $L_\infty$ discrepancy $< 10^{-4}$ on fibril mass $M(t)$ and second moment $\mu_2(t)$ (observed `3.78e-10` and `3.46e-10`).
3. **Analytical & Symbolic Limits**:
   - SymPy verification of round-trip mirror loss $-\ln(R^2)/(2L)$ and $E_{\mathrm{th}}$: $< 10^{-7}$ relative error.
   - Passive Airy FSR vs $\lambda^2 / (2 n_g L)$: $< 0.1\%$; Airy FWHM vs finesse limit: $< 1\%$.
   - Cohen (2011) early-time and Oosawa (1975) primary-only limits: $< 10^{-2}$ relative error.
4. **Cross-Platform Golden Regression (`tests/data/golden_frames_v020.npz`)**:
   - `level=0` deterministic frames: `rtol=1e-10`.
   - `level=1, 2` stochastic Poisson–Gaussian frames: $\ge 99.9\%$ of pixels within $\le 1$ count of `v0.2.0` golden frames (`history=None` remains bitwise identical to zero-history).
