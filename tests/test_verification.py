"""Verification tests for analytical cavity limits and 445 nm DesignConfig support."""

import numpy as np
from scipy.signal import find_peaks

from biolaser_twin.identifiability import DesignConfig, active_observable_mask, reduced_forward_observables
from biolaser_twin.simulator import FabryPerotConfig, FabryPerotTruthSimulator


def test_passive_fsr_matches_analytical():
    """Passive Airy peak spacing matches lambda^2 / (2 * n_g * L) within 0.1%."""
    n0 = 1.345
    l_um = 25.0
    for level in (0, 1):
        n_g = n0 + (0.0194 if level >= 1 else 0.0)
        sim = FabryPerotTruthSimulator(
            FabryPerotConfig(cavity_length_um=l_um, refractive_index=n0, mirror_reflectivity=0.985, level=level)
        )
        wl = np.linspace(480.0, 490.0, 32768)
        trans = sim.airy_transmission(wl, state=None)
        peaks, _ = find_peaks(trans, height=0.5, distance=20)
        fsr_sim = float((485.0**2) * np.median(np.abs(np.diff(1.0 / wl[peaks]))))
        fsr_ana = float((485.0**2) / (2.0 * n_g * l_um * 1000.0))
        assert abs(fsr_sim - fsr_ana) / fsr_ana < 1e-3


def test_passive_airy_fwhm_matches_finesse():
    """Passive Airy linewidth matches FSR / (pi*sqrt(R)/(1-R)) within 1%."""
    n0, l_um, r_val = 1.345, 20.0, 0.988
    sim = FabryPerotTruthSimulator(
        FabryPerotConfig(cavity_length_um=l_um, refractive_index=n0, mirror_reflectivity=r_val, level=0)
    )
    wl = np.linspace(482.0, 488.0, 150000)
    trans = sim.airy_transmission(wl, state=None)
    peaks, _ = find_peaks(trans, height=0.8)
    pk = peaks[len(peaks) // 2]
    half = 0.5 * trans[pk]
    left = pk
    while left > 0 and trans[left] > half:
        left -= 1
    right = pk
    while right < len(trans) - 1 and trans[right] > half:
        right += 1
    fwhm_sim = float(wl[right] - wl[left])
    fsr_ana = (485.0**2) / (2.0 * n0 * l_um * 1000.0)
    fwhm_ana = fsr_ana / (np.pi * np.sqrt(r_val) / (1.0 - r_val))
    assert abs(fwhm_sim - fwhm_ana) / fwhm_ana < 0.01


def test_445nm_design_config_mask_and_forward():
    """445 nm excitation is properly recognized in active_observable_mask and reduced_forward_observables."""
    d_single = DesignConfig(excitations_nm=(445.0,))
    mask_single = active_observable_mask(d_single)
    assert mask_single.tolist() == [True, False, True, False, True, True]

    d_dual = DesignConfig(excitations_nm=(405.0, 445.0))
    mask_dual = active_observable_mask(d_dual)
    assert mask_dual.tolist() == [True, True, True, True, True, True]

    obs_440 = reduced_forward_observables(np.array([40.0, 0.5, 0.5, 2.0]), DesignConfig(excitations_nm=(440.0,)))
    obs_445 = reduced_forward_observables(np.array([40.0, 0.5, 0.5, 2.0]), d_single)
    assert obs_445[2] != obs_440[2]  # 445 nm has distinct excitation efficiency from 440 nm


def test_two_peak_fsr_uses_485nm_reference():
    """Two-peak spectra must use the same 485 nm inverse-wavelength FSR convention as >=3 peaks."""
    from biolaser_twin.extractor.frame_features import extract_sweep_features

    wl = np.linspace(495.0, 510.0, 3001)
    spec = 0.05 + np.exp(-0.5 * ((wl - 500.0) / 0.1) ** 2) + np.exp(-0.5 * ((wl - 503.0) / 0.1) ** 2)
    frames = np.tile(spec[None, None, :], (2, 4, 1))
    feats = extract_sweep_features(frames, wl, np.array([10.0, 50.0]), spec_psf_fwhm_nm=0.2)
    expected = (485.0**2) * abs(1.0 / 503.0 - 1.0 / 500.0)
    assert feats.mean_fsr_nm is not None
    assert abs(feats.mean_fsr_nm - expected) < 0.02


def test_estimate_kinetic_noise_std_supports_four_channels():
    """estimate_kinetic_noise_std must handle 4-channel series without broadcasting errors."""
    from biolaser_twin.observations import estimate_kinetic_noise_std

    rep1 = np.ones((5, 4))
    rep2 = np.ones((5, 4)) * 1.1
    stds = estimate_kinetic_noise_std([rep1, rep2])
    assert stds.shape == (5, 4)


def test_fsr_ambiguity_comb_attenuation_and_strict_mode():
    """Attenuating alternate comb modes triggers FSRAmbiguityWarning and strict mode raises."""
    import warnings
    import pytest
    from biolaser_twin.extractor.frame_features import FSRAmbiguityWarning, extract_sweep_features

    wl = np.linspace(477.0, 491.0, 2801)
    comb_centers = [480.0, 482.6, 485.2, 487.8]

    def _make_frames(alpha: float) -> np.ndarray:
        spec = np.full_like(wl, 0.01)
        amps = [1.0, alpha, 1.0, alpha]
        for c, a in zip(comb_centers, amps):
            spec += a * np.exp(-0.5 * ((wl - c) / 0.08) ** 2)
        return np.tile(spec[None, None, :], (2, 4, 1))

    # Full comb: unambiguous ~2.60 nm FSR
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        feats_full = extract_sweep_features(
            _make_frames(1.0), wl, np.array([10.0, 50.0]), spec_psf_fwhm_nm=0.15
        )
    assert not feats_full.fsr_ambiguous
    assert feats_full.n_fsr_peaks == 4
    assert abs(feats_full.mean_fsr_nm - (485.0**2) * abs(1.0 / 482.6 - 1.0 / 480.0)) < 0.05
    assert not any(isinstance(w.message, FSRAmbiguityWarning) for w in rec)

    # Attenuated odd modes (alpha=0.05): odd peaks fall below prominence -> 2-peak 5.2 nm spacing
    with pytest.warns(FSRAmbiguityWarning):
        feats_att = extract_sweep_features(
            _make_frames(0.05), wl, np.array([10.0, 50.0]), spec_psf_fwhm_nm=0.15
        )
    assert feats_att.fsr_ambiguous
    assert feats_att.n_fsr_peaks == 2

    with pytest.raises(ValueError, match="FSR ambiguity"):
        extract_sweep_features(
            _make_frames(0.05), wl, np.array([10.0, 50.0]), spec_psf_fwhm_nm=0.15, fsr_mode="strict"
        )


def test_mirror_spectrum_validation_and_lossless_warning(tmp_path):
    """MirrorSpectrum validates physical bounds, warns on lossless 1-T, and drives simulator."""
    import json
    import pytest
    from biolaser_twin.simulator import (
        FabryPerotConfig,
        FabryPerotTruthSimulator,
        MirrorSpectrum,
        TruthSampleState,
        load_mirror_spectrum,
    )

    with pytest.raises(ValueError, match="strictly increasing"):
        MirrorSpectrum(wavelength_nm=np.array([500.0, 490.0]), reflectance=np.array([0.99, 0.99]))
    with pytest.raises(ValueError, match="0 <= R <= 1"):
        MirrorSpectrum(wavelength_nm=np.array([460.0, 520.0]), reflectance=np.array([0.99, 1.05]))
    with pytest.raises(ValueError, match="energy conservation"):
        MirrorSpectrum(
            wavelength_nm=np.array([460.0, 520.0]),
            reflectance=np.array([0.95, 0.95]),
            transmittance=np.array([0.10, 0.02]),
        )

    csv_path = tmp_path / "mirror_T.csv"
    csv_path.write_text("wavelength_nm,T\n450.0,0.01\n530.0,0.01\n", encoding="utf-8")
    with pytest.warns(UserWarning, match="assuming lossless R = 1 - T"):
        ms_csv = load_mirror_spectrum(csv_path)
    assert np.allclose(ms_csv.reflectance, [0.99, 0.99])

    json_path = tmp_path / "mirror_R.json"
    json_path.write_text(
        json.dumps({"wavelength_nm": [450.0, 530.0], "R": [0.985, 0.985], "T": [0.01, 0.01]}),
        encoding="utf-8",
    )
    ms_json = load_mirror_spectrum(json_path)
    sim = FabryPerotTruthSimulator(FabryPerotConfig(mirror_spectrum=ms_json, level=0, seed=0))
    state = TruthSampleState(1.345, 25.0, 2.0, 0.4, 0.2, 0.5)
    bundle = sim.render_pump_sweep(state, 445.0, np.array([10.0, 40.0]))
    assert bundle.frames.shape == (2, 64, 1024)

    narrow_ms = MirrorSpectrum(wavelength_nm=np.array([480.0, 490.0]), reflectance=np.array([0.99, 0.99]))
    sim_narrow = FabryPerotTruthSimulator(FabryPerotConfig(mirror_spectrum=narrow_ms, level=0, seed=0))
    with pytest.raises(ValueError, match="does not cover"):
        sim_narrow.render_pump_sweep(state, 445.0, np.array([10.0]))


def test_gain_envelope_params_bit_identical_default():
    """GainEnvelopeParams() produces bit-identical output to gain_params=None."""
    from biolaser_twin.simulator import GainEnvelopeParams, TruthSampleState, effective_gain_and_emission

    wl = np.linspace(460.0, 510.0, 501)
    state = TruthSampleState(1.345, 25.0, 2.0, 0.5, 0.3, 0.8, bound_tht_um=25.0)
    s_none, g_none, eth_none = effective_gain_and_emission(state, 445.0, 25.0, wl, gain_params=None)
    s_def, g_def, eth_def = effective_gain_and_emission(
        state, 445.0, 25.0, wl, gain_params=GainEnvelopeParams()
    )
    assert np.array_equal(s_none, s_def)
    assert np.array_equal(g_none, g_def)
    assert eth_none == eth_def

    s_custom, _, eth_custom = effective_gain_and_emission(
        state, 445.0, 25.0, wl, gain_params=GainEnvelopeParams(center_nm=485.0, g0_coeff=0.09)
    )
    assert eth_custom < eth_none
    assert float(wl[np.argmax(s_custom)]) > float(wl[np.argmax(s_none)])


def test_sympy_analytical_mirror_loss_and_threshold():
    """Symbolic SymPy check of round-trip mirror loss -ln(R^2)/(2L) and threshold E_th."""
    import sympy as sp
    from biolaser_twin.simulator import TruthSampleState, effective_gain_and_emission

    R, L, g0 = sp.symbols("R L g0", positive=True)
    alpha_m = -sp.log(R**2) / (2 * L)
    assert sp.simplify(sp.exp(-2 * alpha_m * L) - R**2) == 0

    r_val = 0.985
    l_um = 25.0
    l_cm = l_um * 1e-4
    alpha_sym = float(alpha_m.subs({R: r_val, L: l_cm}).evalf())

    # Zero scattering, negligible reabsorption (tht_conc_mm -> 0, bound_tht_um = 20.0)
    state = TruthSampleState(1.345, l_um, 1.0, 0.5, 0.0, 1e-9, bound_tht_um=20.0)
    wl = np.array([482.0])
    _, _, eth_num = effective_gain_and_emission(state, 442.0, 10.0, wl, mirror_reflectivity=r_val)
    total_exc_expected = 0.55 * 20.0
    eth_sym = float((alpha_m / (g0 * total_exc_expected)).subs({R: r_val, L: l_cm, g0: 0.045}).evalf())
    assert abs(eth_num - eth_sym) / eth_sym < 1e-7
    assert abs(alpha_sym - (-np.log(r_val**2) / (2.0 * l_cm))) < 1e-12
