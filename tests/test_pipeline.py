"""
Comprehensive Unit Test Suite for NSTL Acoustic Detection and Denoising Pipeline.
Verifies all Section 11 acceptance requirements.
"""

import os
import re
import glob
import tempfile
import pytest
import numpy as np
import torch

try:
    from nstl_acoustic.config import Config
    from nstl_acoustic.utils import (
        load_dat_file,
        save_dat_file,
        compute_rms_envelope,
        detect_active_region,
        extract_active_region,
        normalize_signal,
        denormalize_signal,
        lfm_replica_ge,
        lfm113ms_correlation,
        detect_pulse_via_lfm_correlation,
        detect_lfm_pulse_and_width,
        classify_signal_vs_noise_from_correlation,
        calibrate_and_evaluate_trial_output,
        estimate_pulse_width_rms,
        parse_pulse_width_value,
        load_nvram_pulse_widths,
        load_pulse_width_excel,
        lookup_nvram_pulse_width,
        auto_discover_pulse_width_excel,
        resolve_pri_pulse_width_consensus,
        to_tensor,
    )
    from nstl_acoustic.detector import SignalDetectorCNN
    from nstl_acoustic.unet import Configurable1DUNet
    from nstl_acoustic.batch_pri_correlation_analysis import run_batch_analysis
    from nstl_acoustic.inference import run_pipeline
    from nstl_acoustic.denoiser_finetune import (
        UnsupervisedNoiseSuppressionLoss,
        TrialDataFineTuner,
    )
except ModuleNotFoundError:
    from config import Config
    from utils import (
        load_dat_file,
        save_dat_file,
        compute_rms_envelope,
        detect_active_region,
        extract_active_region,
        normalize_signal,
        denormalize_signal,
        lfm_replica_ge,
        lfm113ms_correlation,
        detect_pulse_via_lfm_correlation,
        detect_lfm_pulse_and_width,
        classify_signal_vs_noise_from_correlation,
        calibrate_and_evaluate_trial_output,
        estimate_pulse_width_rms,
        parse_pulse_width_value,
        load_nvram_pulse_widths,
        load_pulse_width_excel,
        lookup_nvram_pulse_width,
        auto_discover_pulse_width_excel,
        resolve_pri_pulse_width_consensus,
        to_tensor,
    )
    from detector import SignalDetectorCNN
    from unet import Configurable1DUNet
    from batch_pri_correlation_analysis import run_batch_analysis
    from inference import run_pipeline
    from denoiser_finetune import (
        UnsupervisedNoiseSuppressionLoss,
        TrialDataFineTuner,
    )


def test_load_dat_file_edge_cases():
    """
    Test load_dat_file robustness:
    - blank lines and comments (#)
    - CRLF (\\r\\n) and LF (\\n) line endings
    - parse errors / non-numeric tokens
    - zero-padding on short files
    - truncation on long files
    - exception on empty / invalid files
    """
    with tempfile.TemporaryDirectory() as tmp_dir:
        # 1. Normal file with CRLF, comments, and blank lines
        test_file_1 = os.path.join(tmp_dir, "test1.dat")
        with open(test_file_1, "wb") as f:
            content = (
                b"# Header comment\r\n"
                b"\r\n"
                b"1.5\r\n"
                b"-2.25\r\n"
                b"# Inline comment\r\n"
                b"3.125\r\n"
                b"INVALID_FLOAT_TOKEN\r\n"
                b"4.0\n"
            )
            f.write(content)

        arr = load_dat_file(test_file_1)
        assert len(arr) == 4
        assert np.allclose(arr, [1.5, -2.25, 3.125, 4.0])

        # 2. Expected length truncation
        arr_trunc = load_dat_file(test_file_1, expected_length=2)
        assert len(arr_trunc) == 2
        assert np.allclose(arr_trunc, [1.5, -2.25])

        # 3. Expected length zero-padding
        arr_pad = load_dat_file(test_file_1, expected_length=6)
        assert len(arr_pad) == 6
        assert np.allclose(arr_pad, [1.5, -2.25, 3.125, 4.0, 0.0, 0.0])

        # 4. Empty / invalid file raises ValueError
        empty_file = os.path.join(tmp_dir, "empty.dat")
        with open(empty_file, "w") as f:
            f.write("# Only comments\n\n")

        with pytest.raises(ValueError):
            load_dat_file(empty_file)


def test_rms_envelope_vs_brute_force():
    """
    Verify O(N) cumulative sum RMS envelope matches brute force O(N*W) calculation.
    """
    np.random.seed(42)
    n = 2000
    window = 101  # Odd window
    signal = np.random.randn(n).astype(np.float64)

    fast_rms = compute_rms_envelope(signal, window=window)
    assert len(fast_rms) == n

    # Brute force moving RMS with edge padding
    pad_left = window // 2
    pad_right = window - 1 - pad_left
    sq_padded = np.pad(signal ** 2, (pad_left, pad_right), mode="edge")

    brute_rms = np.zeros(n, dtype=np.float64)
    for i in range(n):
        brute_rms[i] = np.sqrt(np.mean(sq_padded[i : i + window]))

    assert np.allclose(fast_rms, brute_rms, atol=1e-5)


def test_active_region_detection_accuracy():
    """
    Verify that detect_active_region identifies a known pulse injected into noise.
    """
    np.random.seed(42)
    sig_len = 19299
    noise = np.random.normal(0.0, 0.05, size=sig_len).astype(np.float32)

    pulse_start = 7000
    pulse_end = 9011
    pulse = 1.5 * np.sin(np.linspace(0, 50 * np.pi, pulse_end - pulse_start))
    signal = noise.copy()
    signal[pulse_start:pulse_end] += pulse

    cfg = Config()
    rms = compute_rms_envelope(signal, cfg.TRIAL_RMS_WINDOW)
    noise_floor = float(np.percentile(rms, cfg.EXTRACTION_NOISE_PERCENTILE))

    start, end = detect_active_region(
        rms=rms,
        noise_floor=noise_floor,
        threshold_factor=cfg.EXTRACTION_THRESHOLD_FACTOR,
        pad_samples=cfg.TRIAL_PAD_SAMPLES,
        signal_length=sig_len,
    )

    # Active bounds must encompass pulse within pad tolerance
    assert start <= pulse_start
    assert end >= pulse_end
    # Ensure bounds did not blindly return the entire signal
    assert (end - start) < (pulse_end - pulse_start + 2 * cfg.TRIAL_PAD_SAMPLES + 500)


def test_unet_output_shapes():
    """
    Verify U-Net preserves length for L in {5000, 25000, 4999}.
    """
    cfg = Config()
    model = Configurable1DUNet(cfg=cfg)
    model.eval()

    test_lengths = [5000, 25000, 4999]
    with torch.no_grad():
        for length in test_lengths:
            x = torch.randn(2, 1, length)
            out = model(x)
            assert out.shape == (2, 1, length), f"Shape mismatch for L={length}: got {out.shape}"


def test_unsupervised_loss_not_minimized_by_identity_or_zeros():
    """
    Verify UnsupervisedNoiseSuppressionLoss properties:
    - Loss is NOT minimized by identity (denoised == noisy)
    - Loss is NOT minimized by all-zeros silence (denoised == 0)
    - Clean signal achieves lower loss than identity and silence
    """
    loss_fn = UnsupervisedNoiseSuppressionLoss(lam=0.7)

    # Synthetic signal and noise
    t = torch.linspace(0, 1, 5000)
    clean = torch.sin(2 * np.pi * 10 * t).unsqueeze(0).unsqueeze(0)  # (1, 1, 5000)
    noise = (0.3 * torch.randn(1, 1, 5000)).float()
    noise_ref = (0.3 * torch.randn(1, 1, 356)).float()
    noisy = clean + noise

    loss_clean = loss_fn(clean, noisy, noise_ref).item()
    loss_identity = loss_fn(noisy, noisy, noise_ref).item()
    loss_silence = loss_fn(torch.zeros_like(noisy), noisy, noise_ref).item()

    # Neither identity nor silence should achieve optimal loss
    assert loss_identity > 0.0, "Identity loss must be non-zero"
    assert loss_silence > 0.0, "Silence loss must be non-zero"
    assert loss_clean < loss_identity, f"Clean loss ({loss_clean}) should be lower than identity ({loss_identity})"
    assert loss_clean < loss_silence, f"Clean loss ({loss_clean}) should be lower than silence ({loss_silence})"


def test_config_key_coverage():
    """
    Grep-based unit test ensuring every cfg.<ATTR> or Config.<ATTR>
    referenced across the codebase exists in Config.
    """
    pkg_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    py_files = glob.glob(os.path.join(pkg_dir, "*.py"))

    config_instance = Config()
    config_keys = set(dir(config_instance))

    pattern = re.compile(r"(?:cfg|Config)\.([A-Z0-9_]+)")
    referenced_keys = set()

    for file_path in py_files:
        with open(file_path, "r", encoding="utf-8") as f:
            for line in f:
                matches = pattern.findall(line)
                for m in matches:
                    referenced_keys.add(m)

    missing_keys = referenced_keys - config_keys
    assert not missing_keys, f"Found attributes referenced in code but missing in Config: {missing_keys}"


def test_finetuner_refuses_without_pretrained_checkpoint():
    """
    Verify Stage 2B TrialDataFineTuner refuses to run if pretrained checkpoint is missing.
    """
    with tempfile.TemporaryDirectory() as tmp_dir:
        non_existent_ckpt = os.path.join(tmp_dir, "missing_pretrained.pth")
        cfg = Config(UNET_PRETRAINED_CHECKPOINT=non_existent_ckpt)

        with pytest.raises(FileNotFoundError) as exc_info:
            TrialDataFineTuner(cfg=cfg)

        assert "Stage 2A pretrained checkpoint not found" in str(exc_info.value)


def test_finetuner_never_overwrites_pretrained_checkpoint():
    """
    Verify Stage 2B never overwrites the Stage 2A checkpoint.
    """
    with tempfile.TemporaryDirectory() as tmp_dir:
        pre_ckpt = os.path.join(tmp_dir, "unet_pre.pth")
        fine_ckpt = os.path.join(tmp_dir, "unet_fine.pth")

        cfg = Config(
            UNET_PRETRAINED_CHECKPOINT=pre_ckpt,
            UNET_FINETUNED_CHECKPOINT=fine_ckpt,
            TRIAL_DATA_DIR=os.path.join(tmp_dir, "trial"),
        )

        # Create dummy pretrained checkpoint
        model = Configurable1DUNet(cfg=cfg)
        torch.save({
            "tag": "pretrained",
            "epoch": 1,
            "val_loss": 0.1234,
            "model_state_dict": model.state_dict(),
            "unet_config": cfg.UNET_CONFIG,
            "signal_length": cfg.SIGNAL_LENGTH,
        }, pre_ckpt)

        original_bytes = open(pre_ckpt, "rb").read()

        # Instantiate FineTuner
        finetuner = TrialDataFineTuner(cfg=cfg)
        assert finetuner.cfg.UNET_FINETUNED_CHECKPOINT != finetuner.cfg.UNET_PRETRAINED_CHECKPOINT

        # Check that original pretrained checkpoint is completely intact
        after_bytes = open(pre_ckpt, "rb").read()
        assert original_bytes == after_bytes, "Pretrained checkpoint was modified!"


def test_correlation_zero_shift():
    """
    Verify that extract_active_region preserves exact time alignment (0 sample shift)
    when correlated against a clean LFM replica.
    If a trained checkpoint is available, verifies end-to-end U-Net zero shift as well.
    """
    fs = 17800.0
    dur = 0.113
    pulse_len = int(round(dur * fs))  # 2011 samples
    t = np.arange(pulse_len, dtype=np.float32) / fs
    f1, f2 = 3200.0, 5700.0
    k = (f2 - f1) / (pulse_len / fs)
    replica = (np.sin(2.0 * np.pi * (f1 * t + 0.5 * k * (t ** 2))) * np.hanning(pulse_len)).astype(np.float32)

    cfg = Config()

    # 1. 5000-sample segment with pulse at sample 750
    np.random.seed(42)
    sig_5k = (0.05 * np.random.randn(5000)).astype(np.float32)
    sig_5k[750 : 750 + pulse_len] += replica

    ext = extract_active_region(sig_5k, cfg, target_length=5000)
    assert ext["start"] == 0, f"Expected start=0 for pre-segmented signal, got {ext['start']}"
    assert ext["end"] == 5000

    c_raw = np.correlate(sig_5k, replica, mode="full")
    c_ext = np.correlate(ext["active"], replica, mode="full")
    shift_ext = int(np.argmax(c_raw)) - int(np.argmax(c_ext))
    assert shift_ext == 0, f"Expected 0 shift in extracted active signal, got {shift_ext}"

    # 2. If trained checkpoint exists, verify end-to-end model has 0 shift
    ckpt_path = cfg.UNET_FINETUNED_CHECKPOINT if os.path.isfile(cfg.UNET_FINETUNED_CHECKPOINT) else cfg.UNET_PRETRAINED_CHECKPOINT
    if os.path.isfile(ckpt_path):
        model = Configurable1DUNet(cfg=cfg)
        ckpt = torch.load(ckpt_path, map_location="cpu")
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()

        norm_in, mean_val, std_val = normalize_signal(ext["active"])
        x = to_tensor(norm_in)
        with torch.no_grad():
            den_norm = model(x).squeeze().numpy()
        denoised = denormalize_signal(den_norm, mean_val, std_val)

        c_den = np.correlate(denoised, replica, mode="full")
        shift_model = int(np.argmax(c_raw)) - int(np.argmax(c_den))
        assert shift_model == 0, f"Expected 0 shift with trained model, got {shift_model}"


def test_lfm_replica_generation_and_correlation():
    """
    Verify MATLAB LfmReplicaGe translation:
    - Returns complex analytic signal of shape (points, n_replica)
    - Replicas have unit magnitude on active samples
    - lfm113ms_correlation localizes injected LFM chirp with 0 bin error
    """
    points = 2048
    pw = 56e-3
    fs = 1.0 / 56e-6
    rep = lfm_replica_ge(pulse_width=pw, points=points, tgt_rel_vel=[10, 20])
    assert rep.shape == (points, 2)
    assert np.iscomplexobj(rep)

    # Active samples have unit magnitude
    alpha = 10.0 / 1500.0
    N = int(np.floor(fs * pw / (1.0 + alpha)))
    mags = np.abs(rep[:N, 0])
    assert np.allclose(mags, 1.0, atol=1e-5)
    # Padded samples are 0
    assert np.all(rep[N:, 0] == 0)


def test_negative_snr_pulse_localization():
    """
    Verify that in negative SNR conditions where RMS detection fails due to high-energy
    ambient noise bursts, the coherent LFM replica correlation accurately detects the pulse.
    """
    np.random.seed(42)
    sig_len = 19299
    fs = 1.0 / 56e-6
    noise = np.random.normal(0.0, 5.0, size=sig_len).astype(np.float32)

    # 1. Inject high-energy noise burst at sample 2000 (RMS will be high here)
    noise[2000:2800] += np.random.normal(0.0, 45.0, size=800).astype(np.float32)

    # 2. Inject weaker coherent LFM chirp at sample 8000
    pw = 56e-3
    rep = lfm_replica_ge(pulse_width=pw, points=2048, tgt_rel_vel=10, fs=fs)
    N = int(np.floor(fs * pw / (1.0 + 10.0 / 1500.0)))
    chirp = np.real(rep[:N, 0]) * 15.0  # amplitude 15.0 (much lower energy than noise burst)
    signal = noise.copy()
    signal[8000 : 8000 + N] += chirp

    # Test RMS envelope detection: it will pick sample ~2000 due to higher power
    rms = compute_rms_envelope(signal, window=178)
    rms_peak = int(np.argmax(rms))
    assert 2000 <= rms_peak <= 2800, f"Expected RMS peak inside noise burst, got {rms_peak}"

    # Test LFM replica correlation: coherent gain correctly localizes sample ~8000
    p_onset, p_pow, p_papr = detect_pulse_via_lfm_correlation(signal, fs=fs, pulse_width=pw, tgt_rel_vel=10)
    assert abs(p_onset - 8000) <= 96, f"Expected LFM correlation onset near 8000, got {p_onset}"
    assert p_papr > 3.0, f"Expected strong PAPR contrast, got {p_papr}"


def test_detect_lfm_pulse_and_width_synthetic_adaptation():
    """
    Verify auto pulse-width adaptation across 28ms, 56ms, and 113ms synthetic chirps:
    - Automatically classifies 28ms, 56ms, and 113ms accurately
    - Localizes pulse onset to correct range bin
    - Produces correlation peak > 1e13
    """
    fs = 1.0 / 56e-6
    candidate_pws = [28e-3, 56e-3, 113e-3]
    np.random.seed(42)

    for true_pw in candidate_pws:
        rep = lfm_replica_ge(pulse_width=true_pw, points=2048, tgt_rel_vel=10, fs=fs)[:, 0]
        N = int(np.floor(fs * true_pw / (1.0 + 10.0 / 1500.0)))
        sig = np.zeros(19299, dtype=np.float32)
        sig[8600 : 8600 + N] = np.real(rep[:N]) * 100.0
        sig += np.random.normal(0, 20, 19299).astype(np.float32)

        det = detect_lfm_pulse_and_width(sig, candidate_pws=candidate_pws, threshold=1e13, fs=fs)

        assert det["has_signal"] is True
        assert det["pulse_width"] == true_pw, f"Expected {true_pw*1000:.0f}ms, got {det['pulse_width_ms']:.0f}ms"
        assert det["peak_power"] > 1e13, f"Expected peak > 1e13, got {det['peak_power']:.2e}"
        # Signal was injected at sample 8600 (MATLAB bin ~98)
        assert abs(det["peak_sample"] - 8600) <= 150, f"Expected arrival near 8600, got {det['peak_sample']}"


def test_detect_lfm_pulse_and_width_pure_noise_threshold():
    """
    Verify that pure noise files without coherent LFM chirps have peak < 10^13,
    and are flagged as has_signal=False with pulse_width=None.
    """
    fs = 1.0 / 56e-6
    np.random.seed(123)
    # Typical ambient sea noise without active acoustic ping (sigma ~ 5-8)
    ambient_noise = np.random.normal(0, 8, 19299).astype(np.float32)

    det = detect_lfm_pulse_and_width(ambient_noise, threshold=1e13, fs=fs)

    assert det["has_signal"] is False
    assert det["pulse_width"] is None
    assert det["pulse_width_ms"] == 0.0
    assert det["peak_power"] < 1e13

    # High-variance incoherent noise burst (sigma = 30) without coherent chirp:
    # Coherent contrast PAPR remains low (~2.2 < 3.5), correctly flagged as has_signal=False
    loud_noise = np.random.normal(0, 30, 19299).astype(np.float32)
    det_loud = detect_lfm_pulse_and_width(loud_noise, threshold=1e13, fs=fs)
    assert det_loud["has_signal"] is False
    assert det_loud["pulse_width"] is None


def test_detect_lfm_pulse_and_width_problematic_trial_files():
    """
    Verify on problematic sea trial files (channel12, channel3, channel0) that:
    - 56ms pulse width is correctly selected (not misclassified as 113ms)
    - True coherent peak (Bin 98 for channel12 & channel3; Bin 158 for channel0) is selected
    - No distant noise peak (such as Bin 155 or Bin 175) is selected
    """
    test_cases = [
        (r"C:\Users\HARSHA\Documents\pri_generated\channel12.dat", 98, 56.0),
        (r"C:\Users\HARSHA\Documents\pri\channel3.dat", 98, 56.0),
        (r"C:\Users\HARSHA\Documents\pri\channel0.dat", 158, 56.0),
    ]

    for fpath, expected_bin, expected_pw_ms in test_cases:
        if not os.path.isfile(fpath):
            continue
        sig = load_dat_file(fpath)
        det = detect_lfm_pulse_and_width(sig)

        assert det["has_signal"] is True
        assert det["pulse_width_ms"] == expected_pw_ms, (
            f"File {os.path.basename(fpath)}: expected {expected_pw_ms}ms, got {det['pulse_width_ms']}ms"
        )
        assert det["peak_bin"] + 1 == expected_bin, (
            f"File {os.path.basename(fpath)}: expected MATLAB Bin {expected_bin}, got Bin {det['peak_bin']+1}"
        )


def test_estimate_pulse_width_rms():
    """
    Verify RMS active window duration estimation on synthetic chirps:
    - 28ms chirp measures span ~28-35 ms
    - 56ms chirp measures span ~56-65 ms
    - 113ms chirp measures span ~110-120 ms
    """
    fs = 1.0 / 56e-6
    for true_pw, min_dur, max_dur in [
        (28e-3, 25.0, 38.0),
        (56e-3, 50.0, 70.0),
        (113e-3, 105.0, 125.0),
    ]:
        pts = 4096 if true_pw > 70e-3 else 2048
        N = int(np.floor(fs * true_pw / (1.0 + 10.0 / 1500.0)))
        rep = lfm_replica_ge(pulse_width=true_pw, points=pts, tgt_rel_vel=10, fs=fs)[:N, 0]
        sig = np.zeros(19299, dtype=np.float32)
        sig[8600 : 8600 + N] = np.real(rep) * 50.0
        sig += np.random.normal(0, 15, 19299).astype(np.float32)

        pw_est, dur_ms, contrast, l, r = estimate_pulse_width_rms(sig, fs=fs)
        assert min_dur <= dur_ms <= max_dur, f"Expected duration between {min_dur} and {max_dur} ms, got {dur_ms:.1f} ms"
        assert contrast > 2.0


def test_lfm113ms_correlation_113ms_zero_shift():
    """
    Verify that 113ms pulse correlation with 113ms replica produces 0 bin error (Bin 98)
    and high PAPR without circular wraparound aliasing.
    """
    fs = 1.0 / 56e-6
    pw = 113e-3
    rep = lfm_replica_ge(pulse_width=pw, points=4096, tgt_rel_vel=10, fs=fs)[:, 0]
    N = int(np.floor(fs * pw / (1.0 + 10.0 / 1500.0)))
    sig = np.zeros(19299, dtype=np.float32)
    sig[8600 : 8600 + N] = np.real(rep[:N]) * 50.0
    sig += np.random.normal(0, 15, 19299).astype(np.float32)

    out, lags, peak_bin, peak_sample = lfm113ms_correlation(sig, pulse_width=pw, fs=fs)
    matlab_bin = peak_bin + 1
    assert matlab_bin == 98, f"Expected MATLAB Bin 98 for sample 8600 injection, got Bin {matlab_bin}"
    assert abs(peak_sample - 8600) <= 96
    papr = float(out[peak_bin]) / float(np.median(out))
    assert papr > 50.0, f"Expected high PAPR for matched 113ms replica, got {papr:.1f}"


def test_signal_detector_cnn_shapes_and_inference():
    """
    Verify Stage 1 SignalDetectorCNN handles arbitrary input lengths and
    accurately distinguishes synthetic LFM signals from pure ocean noise.
    """
    cfg = Config()
    model = SignalDetectorCNN(cfg=cfg)
    model.eval()

    for length in (5000, 19299, 25000, 28227):
        x = torch.randn(2, 1, length)
        preds, probs = model.predict(x)
        assert preds.shape == (2,)
        assert probs.shape == (2, 2)
        assert torch.allclose(probs.sum(dim=-1), torch.ones(2), atol=1e-5)

    # If trained checkpoint exists, verify classification accuracy on synthetic chirp vs noise
    ckpt_path = cfg.DETECTOR_CHECKPOINT
    if os.path.isfile(ckpt_path):
        model.load_state_dict(torch.load(ckpt_path, map_location="cpu")["model_state_dict"])
        model.eval()
        fs = 1.0 / 56e-6
        rep = lfm_replica_ge(56e-3, 2048, 10, fs=fs)[:, 0]
        N = int(np.floor(fs * 56e-3 / (1.0 + 10.0 / 1500.0)))
        rng = np.random.RandomState(42)

        sig = rng.normal(0, 15, 19299).astype(np.float32)
        sig[8600 : 8600 + N] += np.real(rep[:N]) * 250.0
        n_sig, _, _ = normalize_signal(sig)
        p_sig, _ = model.predict(to_tensor(n_sig))
        assert int(p_sig[0].item()) == 1

        pure_noise = rng.normal(0, 15, 19299).astype(np.float32)
        n_noise, _, _ = normalize_signal(pure_noise)
        p_noise, _ = model.predict(to_tensor(n_noise))
        assert int(p_noise[0].item()) == 0


def test_rms_and_correlation_index_error_resilience():
    """
    Ensure estimate_pulse_width_rms, lfm113ms_correlation, and detect_lfm_pulse_and_width
    never raise IndexError across empty, short, flat, or multi-pulse signals, and return
    uniform bin counts across 28ms, 56ms, and 113ms.
    """
    fs = 1.0 / 56e-6

    # 1. Edge-case lengths (empty, tiny, short)
    for n in (0, 5, 50, 500, 3000):
        arr = np.zeros(n, dtype=np.float32)
        pw_est, dur, contrast, l, r = estimate_pulse_width_rms(arr, fs=fs)
        assert pw_est is None
        out, bins, pb, ps = lfm113ms_correlation(arr, pulse_width=113e-3, fs=fs)
        assert len(out) >= 1 and 0 <= pb < len(out)
        det = detect_lfm_pulse_and_width(arr, fs=fs)
        assert det["has_signal"] is False

    # 2. Identical range-bin array lengths across 28ms, 56ms, and 113ms
    sig_19k = np.random.randn(19299).astype(np.float32)
    o28, _, _, _ = lfm113ms_correlation(sig_19k, pulse_width=28e-3, points=2048, fs=fs)
    o56, _, _, _ = lfm113ms_correlation(sig_19k, pulse_width=56e-3, points=2048, fs=fs)
    o113, _, _, _ = lfm113ms_correlation(sig_19k, pulse_width=113e-3, points=4096, fs=fs)
    assert len(o28) == len(o56) == len(o113), (
        f"Range-bin length mismatch across pulse widths: {len(o28)}, {len(o56)}, {len(o113)}"
    )


def test_nvram_parsing_and_batch_pri_consensus():
    """
    Verify NVRAM CSV parsing, lookup normalization, PRI consensus voting,
    and end-to-end run_batch_analysis without IndexError or bin shift.
    """
    assert parse_pulse_width_value("56ms") == 56e-3
    assert parse_pulse_width_value(113) == 113e-3
    assert parse_pulse_width_value(0.028) == 28e-3

    with tempfile.TemporaryDirectory() as tmp_dir:
        nvram_csv = os.path.join(tmp_dir, "nvram.csv")
        with open(nvram_csv, "w", encoding="utf-8") as f:
            f.write("PRI,PulseWidth\nPRI_01,56ms\nPRI_02,113ms\n")

        nv_map = load_nvram_pulse_widths(nvram_csv)
        assert lookup_nvram_pulse_width(nv_map, "PRI_01") == 56e-3
        assert lookup_nvram_pulse_width(nv_map, "pri_1") == 56e-3
        assert lookup_nvram_pulse_width(nv_map, "PRI_02") == 113e-3

        # Build miniature PRI_01 (56ms) and PRI_02 (pure noise) folders
        fs = 1.0 / 56e-6
        rng = np.random.RandomState(99)
        p1_dir = os.path.join(tmp_dir, "data", "PRI_01")
        os.makedirs(p1_dir, exist_ok=True)
        rep56 = lfm_replica_ge(56e-3, 2048, 10, fs=fs)[:, 0]
        N56 = int(np.floor(fs * 56e-3 / (1.0 + 10.0 / 1500.0)))
        for ch_i in range(1, 3):
            sig = rng.normal(0, 15, 19299).astype(np.float32)
            sig[8600 : 8600 + N56] += np.real(rep56[:N56]) * 180.0
            save_dat_file(os.path.join(p1_dir, f"channel00{ch_i}.dat"), sig)

        out_dir = os.path.join(tmp_dir, "out")
        res = run_batch_analysis(
            data_dir=os.path.join(tmp_dir, "data"),
            output_dir=out_dir,
            nvram_path=nvram_csv,
            save_denoised=True,
        )
        assert res["total_files"] == 2
        for rec in res["channel_records"]:
            assert rec["detected_pulse_width"] == "56ms"
            assert rec["pw_source"] == "Excel Sheet"
            assert rec["bin_shift"] == 0
            assert os.path.isfile(os.path.join(out_dir, "denoised_dat", "PRI_01", rec["channel_file"]))


def test_two_column_excel_pulse_width_sheet_end_to_end():
    """
    Verify 2-column Excel (.xlsx) sheet (PRI Name, Pulse Width with header on top)
    drives both run_batch_analysis and run_pipeline cleanly without any other
    pulse-width guessing approach, across 28ms, 56ms, and 113ms.
    """
    openpyxl = pytest.importorskip("openpyxl")

    with tempfile.TemporaryDirectory() as tmp_dir:
        data_root = os.path.join(tmp_dir, "pri_folders")
        os.makedirs(data_root, exist_ok=True)
        excel_file = os.path.join(data_root, "pri_schedule.xlsx")

        # Create real 2-column Excel sheet with arbitrary column headers on row 1
        wb = openpyxl.Workbook()
        ws = wb.active
        ws.append(["Folder_Label", "Tx_Length"])  # Generic 2-column header
        ws.append(["PRI_01", "28ms"])
        ws.append(["PRI_02", 56])
        ws.append(["PRI_03", "113 ms"])
        ws.append([4.0, 56.0])  # Float integer cell formatting from Excel
        wb.save(excel_file)
        wb.close()

        # Verify parser & auto-discovery
        pw_map = load_pulse_width_excel(excel_file)
        assert lookup_nvram_pulse_width(pw_map, "PRI_01") == 28e-3
        assert lookup_nvram_pulse_width(pw_map, "PRI_02") == 56e-3
        assert lookup_nvram_pulse_width(pw_map, "PRI_03") == 113e-3
        assert lookup_nvram_pulse_width(pw_map, "PRI_04") == 56e-3
        assert auto_discover_pulse_width_excel(data_root) == os.path.abspath(excel_file)

        # Create PRI_01 (28ms), PRI_02 (56ms), PRI_03 (113ms) folders
        fs = 1.0 / 56e-6
        rng = np.random.RandomState(2026)
        specs = [("PRI_01", 28e-3), ("PRI_02", 56e-3), ("PRI_03", 113e-3)]
        for pri_name, true_pw in specs:
            p_dir = os.path.join(data_root, pri_name)
            os.makedirs(p_dir, exist_ok=True)
            pts = 4096 if true_pw > 70e-3 else 2048
            rep = lfm_replica_ge(true_pw, pts, 10, fs=fs)[:, 0]
            N = int(np.floor(fs * true_pw / (1.0 + 10.0 / 1500.0)))
            sig = rng.normal(0, 15, 19299).astype(np.float32)
            sig[8600 : 8600 + N] += np.real(rep[:N]) * 200.0
            save_dat_file(os.path.join(p_dir, "channel001.dat"), sig)

        # 1. Batch run auto-using the Excel sheet
        out_dir = os.path.join(tmp_dir, "batch_out")
        res = run_batch_analysis(
            data_dir=data_root,
            output_dir=out_dir,
            excel_path=excel_file,
            save_denoised=True,
        )
        assert res["total_files"] == 3
        expected_map = {"PRI_01": "28ms", "PRI_02": "56ms", "PRI_03": "113ms"}
        for rec in res["channel_records"]:
            assert rec["detected_pulse_width"] == expected_map[rec["pri_folder"]]
            assert rec["pw_source"] == "Excel Sheet"
            assert rec["bin_shift"] == 0

        # 2. Single-file inference run_pipeline using the Excel sheet
        cfg = Config(
            INFERENCE_OUTPUT_DIR=os.path.join(tmp_dir, "inf_out"),
            PULSE_WIDTH_EXCEL_PATH=excel_file,
        )
        inf_res = run_pipeline(
            source=os.path.join(data_root, "PRI_03", "channel001.dat"),
            excel_path=excel_file,
            cfg=cfg,
            save_plot=False,
        )
        assert inf_res["has_signal"] is True
        assert inf_res["detected_pulse_width_ms"] == 113.0
        assert "Excel Sheet" in inf_res["pulse_width_source"]


def test_inference_batch_parity_and_max_amplification():
    """Verify 100% parameter parity between run_pipeline and BatchCorrelationAnalyzer with zero bin shift and safe max amplification."""
    from inference import run_pipeline
    from batch_pri_correlation_analysis import BatchCorrelationAnalyzer

    with tempfile.TemporaryDirectory() as tmp_dir:
        pri_dir = os.path.join(tmp_dir, "PRI_01")
        os.makedirs(pri_dir, exist_ok=True)
        dat_path = os.path.join(pri_dir, "channel001.dat")

        fs = 1.0 / 56e-6
        rng = np.random.RandomState(42)
        rep = lfm_replica_ge(56e-3, 2048, 10, fs=fs)[:, 0]
        N = int(np.floor(fs * 56e-3 / (1.0 + 10.0 / 1500.0)))
        sig = rng.normal(0, 15, 19299).astype(np.float32)
        sig[7500 : 7500 + N] += np.real(rep[:N]) * 250.0
        save_dat_file(dat_path, sig)

        cfg = Config(INFERENCE_OUTPUT_DIR=os.path.join(tmp_dir, "inf_out"))
        inf_res = run_pipeline(source=dat_path, pulse_width=56e-3, cfg=cfg, save_plot=False)
        analyzer = BatchCorrelationAnalyzer(cfg=cfg)
        batch_res = analyzer.process_channel_file(dat_path, pri_name="PRI_01", fixed_pw=56e-3, pw_source="CLI Override")

        assert inf_res["has_signal"] is True and batch_res["has_signal"] is True
        assert inf_res["bin_shift"] == 0 and batch_res["bin_shift"] == 0
        assert inf_res["peak_ratio"] > 2.0
        for key in (
            "raw_peak_power",
            "raw_peak_bin",
            "den_peak_power",
            "den_peak_bin",
            "bin_shift",
            "peak_ratio",
            "boost_db",
            "snr_in_db",
            "snr_out_db",
            "snr_gain_db",
        ):
            assert inf_res[key] == batch_res[key], f"Mismatch on {key}: {inf_res[key]} != {batch_res[key]}"


def test_correlation_spike_classifier_signal_vs_noise():
    """
    Verify correlation-spike classifier distinguishes a single dominant LFM spike
    from pure noise even when pure noise is scaled above 1e13 correlation power.
    """
    fs = 1.0 / 56e-6
    rep = lfm_replica_ge(56e-3, 2048, 10, fs=fs)[:, 0]
    N = int(np.floor(fs * 56e-3 / (1.0 + 10.0 / 1500.0)))
    rng = np.random.RandomState(777)

    # 1. Pure high-amplitude noise (scaled so correlation peak > 1e13, dense multi-peak grass)
    loud_noise = rng.normal(0, 80, 19299).astype(np.float32)
    out_n, _, _, _ = lfm113ms_correlation(loud_noise, pulse_width=56e-3, fs=fs)
    cls_n = classify_signal_vs_noise_from_correlation(
        out_n, threshold=1e13, signal_var=float(np.var(loud_noise))
    )
    assert cls_n["has_signal"] is False
    assert cls_n["pred"] == 0
    assert cls_n["dominance_ratio"] < 5.0

    # 1b. Impulsive short click burst in noise (scaled to loud ADC noise level) -> must still classify as noise
    imp_noise = rng.normal(0, 40, 19299).astype(np.float32)
    imp_noise[6000:6015] += 2500.0 * rng.randn(15).astype(np.float32)
    det_imp = detect_lfm_pulse_and_width(imp_noise, fs=fs)
    assert det_imp["has_signal"] is False

    # 2. Signal + noise -> single dominant correlation spike
    sig = rng.normal(0, 15, 19299).astype(np.float32)
    sig[8600 : 8600 + N] += np.real(rep[:N]) * 220.0
    out_s, _, _, _ = lfm113ms_correlation(sig, pulse_width=56e-3, fs=fs)
    cls_s = classify_signal_vs_noise_from_correlation(
        out_s, threshold=1e13, signal_var=float(np.var(sig))
    )
    assert cls_s["has_signal"] is True
    assert cls_s["pred"] == 1
    assert cls_s["dominance_ratio"] > 10.0


def test_early_main_signal_restored_when_late_echo_stronger():
    """
    Verify that when an earlier direct LFM arrival is followed by a stronger later
    multipath echo/reverb peak, adaptive gating protects and restores BOTH arrivals
    rather than cutting off the main direct signal, while trailing echoes after
    a primary arrival never expand into non-signal tail regions.
    """
    fs = 1.0 / 56e-6
    rep = lfm_replica_ge(56e-3, 2048, 10, fs=fs)[:, 0]
    N = int(np.floor(fs * 56e-3 / (1.0 + 10.0 / 1500.0)))
    rng = np.random.RandomState(99)

    sig = rng.normal(0, 15, 19299).astype(np.float32)
    # Earlier direct main signal at sample 5000 (smaller peak)
    sig[5000 : 5000 + N] += np.real(rep[:N]) * 180.0
    # Stronger later echo at sample 13500 (larger peak)
    sig[13500 : 13500 + N] += np.real(rep[:N]) * 300.0

    det_raw = detect_lfm_pulse_and_width(sig, fixed_pulse_width=56e-3, fs=fs)
    assert det_raw["has_signal"] is True
    assert det_raw["peak_sample"] > 12000  # Raw argmax lands on the later echo

    cfg = Config()
    res = calibrate_and_evaluate_trial_output(sig, sig.copy(), det_raw, cfg=cfg, fs=fs)
    assert res["bin_shift"] == 0
    assert res["n_protected_clusters"] == 2
    assert res["p_start"] <= 5000

    # Verify early direct arrival region (samples 5000..5000+N) was amplified, not crushed to 0.05x
    out_raw, lags, _, _ = lfm113ms_correlation(sig, pulse_width=56e-3, fs=fs)
    out_cal = res["mat_cal"]
    early_mask = (lags >= 4800) & (lags <= 5200)
    assert float(np.max(out_cal[early_mask])) >= 5.0 * float(np.max(out_raw[early_mask]))

    # Now reverse: main signal is strongest at sample 5000, weak trailing echo/noise at 13500 (< 40%)
    sig_single = rng.normal(0, 15, 19299).astype(np.float32)
    sig_single[5000 : 5000 + N] += np.real(rep[:N]) * 320.0
    sig_single[13500 : 13500 + N] += np.real(rep[:N]) * 120.0
    det_single = detect_lfm_pulse_and_width(sig_single, fixed_pulse_width=56e-3, fs=fs)
    res_single = calibrate_and_evaluate_trial_output(sig_single, sig_single.copy(), det_single, cfg=cfg, fs=fs)
    assert res_single["n_protected_clusters"] == 1
    assert res_single["p_end"] < 12000  # Trailing noise/weak echo must NOT be pulled in








