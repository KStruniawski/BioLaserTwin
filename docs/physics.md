# BioLaserTwin Physical & Mathematical Model

`BioLaserTwin` couples a mechanistic amyloid aggregation population-balance model to a gain-loaded Fabry–Pérot microcavity forward simulator.

## 1. Aggregation Kinetics (Population Balance Equation)

For monomer concentration $m(t)$, on-pathway oligomer $O_{\mathrm{on}}(t)$, off-pathway oligomer $O_{\mathrm{off}}(t)$, and fibril length bins $c_i(t)$ on Kumar–Ramkrishna pivots $x_i \in [q, L_{\max}]$ ($\mu\mathrm{M}$):

- Primary nucleation flux: $J_n = k_n m^{n_c}$
- Secondary nucleation flux: $J_2 = k_2 M \frac{m^{n_2}}{1 + (m / K_M)^{n_2}}$, where $M = \sum_i x_i c_i$
- Oligomer balance:
  $$\frac{dO_{\mathrm{on}}}{dt} = J_n + J_2 - (k_c + k_d + k_{\mathrm{off}}) O_{\mathrm{on}}, \qquad \frac{dO_{\mathrm{off}}}{dt} = k_{\mathrm{off}} O_{\mathrm{on}} - k_{d,\mathrm{off}} O_{\mathrm{off}}$$
- Monomer balance:
  $$\frac{dm}{dt} = -q (J_n + J_2) + q k_d O_{\mathrm{on}} + q k_{d,\mathrm{off}} O_{\mathrm{off}} - 2 k_+ m \sum_{i < N} c_i$$
- Fibril elongation & conservative fragmentation:
  $$\frac{dc_i}{dt} = k_c O_{\mathrm{on}}\,\delta_{i,1} - \left(F_{i} - F_{i-1}\right) + k_f \sum_j \mathbf{F}_{ij} c_j, \qquad F_i = \frac{2 k_+ m}{\Delta x_i} c_i$$
  where $\sum_i x_i \mathbf{F}_{ij} = 0$ enforces exact stoichiometric mass conservation.

## 2. Aggregate Optics & Microviscosity

- **Rayleigh–Gans–Debye (RGD) thin-rod scattering** ($\ell = x_i$): sums $\sigma_{\mathrm{scat}}(x_i,\lambda) c_i(t)$ across all fibril bins (plus oligomer contributions), transitioning smoothly from the Rayleigh limit ($\propto \ell^2$, scaling with $\mu_2 = \sum_i x_i^2 c_i$) to the thin-rod limit ($\propto \ell$).
- **Crowding microviscosity & Förster–Hoffmann rotor**: $\eta_{\mathrm{eff}}$ increases with fibril mass fraction, modulating free ThT quantum yield via $(\eta_{\mathrm{eff}} / \eta_0)^x$ ($x = 0.55$).

## 3. Gain-Loaded Fabry–Pérot Cavity

- **Round-trip mirror loss**:
  $$\alpha_m(\lambda) = -\frac{\ln R(\lambda)^2}{2L}$$
  where $L$ is the physical cavity length ($\mathrm{cm}$) and $R(\lambda)$ is either a constant scalar/roll-off, the built-in SGGW DBR spectrum (`use_sggw_dbr=True`), or a user-supplied `MirrorSpectrum`.
- **Total cavity loss**: $\alpha_{\mathrm{tot}}(\lambda) = \alpha_m(\lambda) + \alpha_{\mathrm{scat}}(\lambda) + \alpha_{\mathrm{reabs}}(\lambda)$.
- **Small-signal gain & lasing threshold**:
  $$g_0(\lambda) = g_{0,\mathrm{coeff}}\, E_{\mathrm{exc}}\, \mathrm{env}(\lambda), \qquad E_{\mathrm{th}} = \frac{\min_\lambda \alpha_{\mathrm{tot}}(\lambda)}{g_{0,\mathrm{coeff}}\, E_{\mathrm{exc}}}$$
  where $E_{\mathrm{exc}}$ is the dimensionless ThT excitation drive (weighted sum of bound and viscosity-modulated free ThT, attenuated by Beer--Lambert inner filtering), $\mathrm{env}(\lambda) = \exp[-(\lambda - \lambda_c)^2/(2\sigma^2)]$ is the Gaussian gain envelope ($\lambda_c = \texttt{center\_nm} + \texttt{bound\_shift\_nm}\,f_{\mathrm{bound}}$, $\sigma = \texttt{sigma\_nm}$), and $R(\lambda)$ is clamped to $[0.5, 0.9999]$ in $\alpha_m(\lambda)$.
- **Smooth gain clamping, softplus source, & Airy transfer**:
  $$g_{\mathrm{eff}}(\lambda) = 0.995\,\alpha_{\mathrm{tot}}(\lambda)\tanh\!\left(\frac{g_0(\lambda) E_{\mathrm{pump}}}{\alpha_{\mathrm{tot}}(\lambda)}\right), \qquad S(\lambda, E_{\mathrm{pump}}) = \left(a_{\mathrm{ASE}} r + s_{\mathrm{stim}} \frac{\ln(1 + e^{\beta(r-1)})}{\beta}\right)\mathrm{env}(\lambda), \quad r = \frac{E_{\mathrm{pump}}}{E_{\mathrm{th}}}$$
  $$I(\lambda) = S(\lambda, E_{\mathrm{pump}})\,\frac{(1 - R(\lambda))^2}{(1 - G_{\mathrm{rt}}(\lambda))^2 + 4 G_{\mathrm{rt}}(\lambda)\sin^2\!\left(\frac{2\pi n_{\mathrm{eff}}(\lambda) L}{\lambda}\right)} + I_{\mathrm{halo}}(\lambda)$$

## 4. Fidelity Levels & Longitudinal History

- **Level 0**: Ideal dispersionless cavity, noiseless deterministic rendering.
- **Level 1**: Group-index dispersion ($n_g = n_0 + 0.0194$) + spectrometer PSF convolution + $0.06\text{ nm}$ spatial slit tilt + Poisson--Gaussian detector noise.
- **Level 2**: Level 1 + $8\%$ default pump-energy jitter and $0.22\text{ nm}$ spatial slit tilt.
- **Longitudinal History (`SampleHistory`)**: Tracks cumulative photobleaching and local thermal drift across repeated pump sweeps (`history=None` is bit-identical to zero-history).
