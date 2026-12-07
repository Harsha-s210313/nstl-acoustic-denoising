"""
Inference engine for underwater acoustic signal denoising.
Processes synthetic or trial recordings, performs active-region extraction,
applies Stage 2 U-Net Denoiser, computes SNR metrics,
and exports text .dat files and headless visual diagnostic plots.
"""

import os
import sys
import glob
import argparse
import logging
from typing import Dict, Any, Optional, Tuple
import numpy as np
import torch

try:
    from .config import Config, default_config
    from .utils import (
        load_dat_file,
        save_dat_file,
        normalize_signal,
        denormalize_signal,
        extract_active_region,
        extract_noise_reference,
        apply_bandpass_filter,
        compute_matched_filter_peak,
        lfm_replica_ge,
        lfm113ms_correlation,
        detect_pulse_via_lfm_correlation,
        detect_lfm_pulse_and_width,
        calibrate_and_evaluate_trial_output,
        estimate_pulse_width_rms,
        parse_pulse_width_value,
        load_nvram_pulse_widths,
        load_pulse_width_excel,
        lookup_nvram_pulse_width,
        auto_discover_pulse_width_excel,
        ensure_dir,
        to_tensor,
    )
    from .detector import SignalDetectorCNN
    from .unet import Configurable1DUNet
except (ImportError, ValueError):
    from config import Config, default_config
    from utils import (
        load_dat_file,
        save_dat_file,
        normalize_signal,
        denormalize_signal,
        extract_active_region,
        extract_noise_reference,
        apply_bandpass_filter,
        compute_matched_filter_peak,
        lfm_replica_ge,
        lfm113ms_correlation,
        detect_pulse_via_lfm_correlation,
        detect_lfm_pulse_and_width,
        calibrate_and_evaluate_trial_output,
        estimate_pulse_width_rms,
        parse_pulse_width_value,
        load_nvram_pulse_widths,
        load_pulse_width_excel,
        lookup_nvram_pulse_width,
        auto_discover_pulse_width_excel,
        ensure_dir,
        to_tensor,
    )
    from detector import SignalDetectorCNN
    from unet import Configurable1DUNet

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def calculate_snr_db(signal: np.ndarray, noise: np.ndarray) -> float:
    """
    Compute Signal-to-Noise Ratio (SNR) in decibels: 10 * log10(P_sig / P_noise).
    """
    p_sig = float(np.mean(signal ** 2))
    p_noise = float(np.mean(noise ** 2))
    if p_noise < 1e-12:
        return 50.0  # Cap at high SNR
    if p_sig < 1e-12:
        return -50.0
    return float(10.0 * np.log10(p_sig / p_noise))


def run_pipeline(
    source: Optional[str] = None,
    pri: Optional[str] = None,
    channel: Optional[str] = None,
    model_type: Optional[str] = None,
    checkpoint: Optional[str] = None,
    detector_checkpoint: Optional[str] = None,
    pulse_width: Optional[float] = None,
    nvram_path: Optional[str] = None,
    excel_path: Optional[str] = None,
    device: Optional[str] = None,
    cfg: Optional[Config] = None,
    save_plot: bool = True,
    show_plot: bool = False,
) -> Dict[str, Any]:
    """
    Execute full detection + denoising inference pipeline.
    """
    config = cfg or default_config
    config.validate()

    source_val = source if source is not None else getattr(config, "INFERENCE_DEFAULT_SOURCE", "synthetic")
    if not source_val:
        source_val = "synthetic"

    dev_str = device or ("cuda" if torch.cuda.is_available() else "cpu")
    dev = torch.device(dev_str)

    # 1. Resolve Input File Path
    clean_path = None
    is_trial = False

    if source_val.lower() == "synthetic":
        noisy_dir = os.path.join(config.SYNTHETIC_DATA_DIR, config.SYNTHETIC_NOISY_SUBDIR)
        if not os.path.isdir(noisy_dir):
            for alt in [
                os.path.join(config.SYNTHETIC_DATA_DIR, "synthetic", "noisy"),
                os.path.join(config.SYNTHETIC_DATA_DIR, "noisy"),
            ]:
                if os.path.isdir(alt):
                    noisy_dir = alt
                    break

        clean_dir = os.path.join(config.SYNTHETIC_DATA_DIR, config.SYNTHETIC_CLEAN_SUBDIR)
        if not os.path.isdir(clean_dir):
            for alt in [
                os.path.join(config.SYNTHETIC_DATA_DIR, "synthetic", "clean"),
                os.path.join(config.SYNTHETIC_DATA_DIR, "clean"),
            ]:
                if os.path.isdir(alt):
                    clean_dir = alt
                    break

        available_files = sorted(glob.glob(os.path.join(noisy_dir, "*.dat")))
        if not available_files:
            raise FileNotFoundError(f"No synthetic noisy files found in {noisy_dir}")
        input_path = available_files[0]
        c_candidate = os.path.join(clean_dir, os.path.basename(input_path))
        if os.path.isfile(c_candidate):
            clean_path = c_candidate
    elif source_val.lower() == "trial":
        is_trial = True
        pri_val = pri if pri is not None else config.INFERENCE_TRIAL_PRI
        ch_val = channel or config.INFERENCE_TRIAL_CHANNEL

        # Check candidate paths in priority order
        candidates = []
        if pri_val and config.TRIAL_SIGNAL_SUBDIR:
            candidates.append(os.path.join(config.TRIAL_DATA_DIR, config.TRIAL_SIGNAL_SUBDIR, pri_val, ch_val))
        if pri_val:
            candidates.append(os.path.join(config.TRIAL_DATA_DIR, pri_val, ch_val))
        if config.TRIAL_SIGNAL_SUBDIR:
            candidates.append(os.path.join(config.TRIAL_DATA_DIR, config.TRIAL_SIGNAL_SUBDIR, ch_val))
        candidates.append(os.path.join(config.TRIAL_DATA_DIR, ch_val))

        input_path = None
        for cand in candidates:
            if os.path.isfile(cand):
                input_path = cand
                break

        if input_path is None:
            # Search recursively for matching channel name or any dat file in TRIAL_DATA_DIR
            pattern = os.path.join(config.TRIAL_DATA_DIR, "**", ch_val)
            matches = glob.glob(pattern, recursive=True)
            if matches:
                input_path = matches[0]
            else:
                all_dats = sorted(glob.glob(os.path.join(config.TRIAL_DATA_DIR, "**", "*.dat"), recursive=True))
                if all_dats:
                    input_path = all_dats[0]
                    logger.warning("Requested trial file '%s' not found. Falling back to %s", ch_val, input_path)
                else:
                    raise FileNotFoundError(f"No trial data files found under {config.TRIAL_DATA_DIR}")
    else:
        # User supplied explicit path
        input_path = source_val
        if not os.path.isfile(input_path):
            raise FileNotFoundError(f"File not found: {input_path}")
        raw_check = load_dat_file(input_path)
        base_lower = os.path.basename(input_path).lower()
        is_trial = (
            base_lower.startswith("channel")
            or "channel" in base_lower
            or ("pri" in input_path.lower())
            or (len(raw_check) in range(15000, 35000) and len(raw_check) != config.SIGNAL_LENGTH)
        )

    base_name = os.path.splitext(os.path.basename(input_path))[0]
    logger.info("Running inference on: %s (is_trial=%s)", input_path, is_trial)

    # 2. Preprocess Signal
    raw_signal = load_dat_file(input_path)
    clean_signal = None

    if is_trial:
        if getattr(config, "INFERENCE_FULL_SEQUENCE", True):
            eval_signal = raw_signal.copy()
            w_ref = min(getattr(config, "TRIAL_NOISE_REF_WINDOW", 356), len(raw_signal))
            noise_ref = extract_noise_reference(raw_signal, w_ref)
            active_bounds = (0, len(raw_signal))
        else:
            ext_dict = extract_active_region(raw_signal, config, target_length=config.TRIAL_SIGNAL_LENGTH)
            eval_signal = ext_dict["active"]
            noise_ref = ext_dict["noise"]
            active_bounds = (ext_dict["start"], ext_dict["end"])
    else:
        if len(raw_signal) != config.SIGNAL_LENGTH:
            eval_signal = load_dat_file(input_path, expected_length=config.SIGNAL_LENGTH)
        else:
            eval_signal = raw_signal
        if clean_path and os.path.isfile(clean_path):
            clean_signal = load_dat_file(clean_path, expected_length=config.SIGNAL_LENGTH)
        noise_ref = None
        active_bounds = (0, len(eval_signal))

    script_dir = os.path.dirname(os.path.abspath(__file__))

    # 3A. Stage 1: Signal vs Noise CNN Detector Evaluation
    det_ckpt_path = detector_checkpoint or getattr(config, "DETECTOR_CHECKPOINT", "models/detector_best.pth")
    if det_ckpt_path and not os.path.isfile(det_ckpt_path):
        for cand in [
            os.path.join(script_dir, det_ckpt_path),
            os.path.join(script_dir, "models", os.path.basename(det_ckpt_path)),
            os.path.join(script_dir, os.path.basename(det_ckpt_path)),
        ]:
            if os.path.isfile(cand):
                det_ckpt_path = cand
                break

    detector_verdict = "Detector not loaded"
    detector_confidence = 0.0
    detector_pred = -1
    detector_loaded = False

    if getattr(config, "DETECTOR_ENABLED", True) and det_ckpt_path and os.path.isfile(det_ckpt_path):
        try:
            det_model = SignalDetectorCNN(cfg=config).to(dev)
            det_ckpt = torch.load(det_ckpt_path, map_location=dev)
            det_model.load_state_dict(det_ckpt["model_state_dict"])
            det_model.eval()

            det_norm, _, _ = normalize_signal(eval_signal)
            det_tensor = to_tensor(det_norm).to(dev)
            preds, probs = det_model.predict(det_tensor)
            detector_pred = int(preds[0].item())
            detector_confidence = float(probs[0, 1].item())
            verdict_text = "Signal Present" if detector_pred == 1 else "Noise Only"
            detector_verdict = f"{verdict_text} (Conf: {detector_confidence * 100.0:.1f}%)"
            detector_loaded = True
            logger.info("Stage 1 Detector: %s", detector_verdict)
        except Exception as e:
            logger.warning("Failed evaluating Stage 1 Detector: %s", e)
    else:
        logger.debug("Detector checkpoint not found at %s. Using correlation/RMS verification.", det_ckpt_path)

    # 3B. Stage 2: U-Net Denoiser Evaluation

    if checkpoint:
        unet_ckpt_path = checkpoint
    else:
        # Check finetuned candidate paths
        finetuned_cands = [
            config.UNET_FINETUNED_CHECKPOINT,
            os.path.join(script_dir, config.UNET_FINETUNED_CHECKPOINT),
            os.path.join(script_dir, os.path.basename(config.UNET_FINETUNED_CHECKPOINT)),
            os.path.join(script_dir, "models", os.path.basename(config.UNET_FINETUNED_CHECKPOINT)),
        ]
        has_finetuned = any(c and os.path.isfile(c) for c in finetuned_cands)

        if model_type is None:
            if is_trial and has_finetuned:
                model_type = "finetuned"
            else:
                model_type = "pretrained"

        if model_type.lower() == "finetuned":
            unet_ckpt_path = config.UNET_FINETUNED_CHECKPOINT
        else:
            unet_ckpt_path = config.UNET_PRETRAINED_CHECKPOINT

    if not os.path.isfile(unet_ckpt_path):
        # Try resolving relative to the script directory or project root
        cand1 = os.path.join(script_dir, unet_ckpt_path)
        cand2 = os.path.join(script_dir, os.path.basename(unet_ckpt_path))
        cand3 = os.path.join(script_dir, "models", os.path.basename(unet_ckpt_path))
        if os.path.isfile(cand1):
            unet_ckpt_path = cand1
        elif os.path.isfile(cand2):
            unet_ckpt_path = cand2
        elif os.path.isfile(cand3):
            unet_ckpt_path = cand3
        else:
            raise FileNotFoundError(
                f"Denoiser checkpoint not found at: {unet_ckpt_path}. "
                "Please train or pretrain the model first."
            )

    logger.info("Loading U-Net denoiser weights from %s", unet_ckpt_path)
    denoiser = Configurable1DUNet(cfg=config).to(dev)
    ckpt = torch.load(unet_ckpt_path, map_location=dev)
    denoiser.load_state_dict(ckpt["model_state_dict"])
    denoiser.eval()

    # Normalize input
    norm_input, mean_val, std_val = normalize_signal(eval_signal)
    input_tensor = to_tensor(norm_input).to(dev)

    with torch.no_grad():
        output_tensor = denoiser(input_tensor)

    denoised_norm = output_tensor.squeeze().cpu().numpy()
    denoised_signal = denormalize_signal(denoised_norm, mean_val, std_val)

    # Apply zero-phase bandpass cleanup to eliminate out-of-band piecewise ReLU convolution hash
    if getattr(config, "INFERENCE_CLEANUP_BPF", True):
        fs_sig = config.TRIAL_SAMPLE_RATE if is_trial else config.SAMPLE_RATE
        if is_trial:
            denoised_signal = apply_bandpass_filter(denoised_signal, fs=fs_sig, lowcut=2500.0, highcut=6500.0)
            if len(denoised_signal) >= 6:
                denoised_signal[:6] = 0.0
        else:
            denoised_signal = apply_bandpass_filter(denoised_signal, fs=fs_sig, lowcut=15000.0, highcut=30000.0)

    # 4. Adaptive Soft Gating + Maximum-Safe Zero-Shift Calibration + SNR Metrics
    p_bin_raw = 0
    p_sample_raw = 0
    p_raw_val = 0.0
    den_peak_pow = 0.0
    den_peak_bin = 0
    bin_shift = 0
    peak_ratio = 1.0
    boost_db = 0.0
    has_signal = False
    best_pw = None
    detected_pw = None
    detected_pw_ms = 0.0
    rms_dur_ms = 0.0
    rms_contrast = 1.0
    pulse_width_source = "Auto (Multi-Replica)"
    mat_raw = None
    mat_cal = None
    snr_in_db = 0.0
    snr_out_db = 0.0
    snr_improvement = 0.0

    if is_trial:
        fs_sig = config.TRIAL_SAMPLE_RATE

        # Resolve fixed pulse width strictly from explicit override, Config, or 2-column Excel/NVRAM sheet
        fixed_pw = None
        if pulse_width is not None:
            fixed_pw = parse_pulse_width_value(pulse_width)
            if fixed_pw is not None:
                pulse_width_source = "CLI Override"
        elif getattr(config, "FIXED_PULSE_WIDTH_MS", None) is not None:
            fixed_pw = parse_pulse_width_value(config.FIXED_PULSE_WIDTH_MS)
            if fixed_pw is not None:
                pulse_width_source = "Config Override"
        else:
            pw_sheet = (
                excel_path
                or nvram_path
                or getattr(config, "PULSE_WIDTH_EXCEL_PATH", None)
                or getattr(config, "NVRAM_FILE", None)
                or auto_discover_pulse_width_excel(input_path)
            )
            if pw_sheet and os.path.isfile(pw_sheet):
                pw_map = load_pulse_width_excel(pw_sheet)
                pri_hint = pri or os.path.basename(os.path.dirname(input_path))
                fixed_pw = lookup_nvram_pulse_width(pw_map, pri_hint)
                if fixed_pw is not None:
                    pulse_width_source = f"Excel Sheet ({pri_hint})"
                else:
                    logger.warning(
                        "PRI '%s' not found in Excel pulse-width sheet '%s'. Falling back to default/auto detection.",
                        pri_hint, pw_sheet
                    )

        # Multi-pulse width detection (28 ms, 56 ms, 113 ms) & Signal Presence Verification (Threshold: 1e13)
        candidate_pws = getattr(config, "CANDIDATE_PULSE_WIDTHS", [28e-3, 56e-3, 113e-3])
        threshold = getattr(config, "CORRELATION_PEAK_THRESHOLD", 1e13)

        det_info = detect_lfm_pulse_and_width(
            eval_signal,
            candidate_pws=candidate_pws,
            threshold=threshold,
            points=2048,
            lag=96,
            tgt_rel_vel=10,
            fs=fs_sig,
            fixed_pulse_width=fixed_pw,
        )

        # Hybrid Stage 1 Detector + Coherent Physics Fusion
        has_sig_raw = bool(det_info["has_signal"])
        papr_raw = float(det_info["papr"])
        has_signal_override = None
        if has_sig_raw and detector_loaded and detector_pred == 0 and detector_confidence < 0.25 and papr_raw < 8.0:
            logger.info(
                "Stage 1 Detector classified %s as Noise Only (Conf %.1f%%, PAPR %.2f). Overriding weak correlation trigger.",
                base_name, (1.0 - detector_confidence) * 100.0, papr_raw
            )
            has_signal_override = False

        eval_res = calibrate_and_evaluate_trial_output(
            raw_signal=eval_signal,
            denoised_bpf=denoised_signal,
            det_raw=det_info,
            cfg=config,
            fs=fs_sig,
            has_signal_override=has_signal_override,
            apply_gating=getattr(config, "INFERENCE_ADAPTIVE_GATING", True),
            apply_calibration=getattr(config, "CORRELATION_PEAK_CALIBRATION", True),
            fixed_pw_locked=(fixed_pw is not None),
        )

        denoised_signal = eval_res["denoised_signal"]
        has_signal = bool(eval_res["has_signal"])
        best_pw = eval_res["best_pw"]
        detected_pw = eval_res["detected_pw"]
        detected_pw_ms = float(eval_res["detected_pw_ms"])
        rms_dur_ms = float(det_info.get("rms_duration_ms", 0.0))
        rms_contrast = float(det_info.get("rms_contrast", 1.0))

        mat_raw = eval_res["mat_raw"]
        mat_cal = eval_res["mat_cal"]
        p_raw_val = float(eval_res["raw_peak_power"])
        p_bin_raw = int(eval_res["raw_peak_bin"]) - 1
        p_sample_raw = int(eval_res["raw_peak_sample"])
        den_peak_pow = float(eval_res["den_peak_power"])
        den_peak_bin = int(eval_res["den_peak_bin"])
        bin_shift = int(eval_res["bin_shift"])
        peak_ratio = round(float(eval_res["peak_ratio"]), 4)
        boost_db = round(float(eval_res["boost_db"]), 2)
        snr_in_db = round(float(eval_res["snr_in_db"]), 2)
        snr_out_db = round(float(eval_res["snr_out_db"]), 2)
        snr_improvement = round(float(eval_res["snr_gain_db"]), 2)

        if has_signal and best_pw is not None:
            logger.info(
                "LFM Correlation Pulse Detected! Peak Power %.3e > Threshold %.1e | PW: %.0f ms (%s, RMS dur: %.1f ms)",
                p_raw_val, threshold, detected_pw_ms, pulse_width_source, rms_dur_ms
            )
            logger.info(
                "Acoustic span: sample %d to %d (duration: %.1f ms) | Bin %d -> %d (Delta: %d) | Power %.3e -> %.3e (boost %.2fx, %+.2f dB)",
                eval_res["p_start"], eval_res["p_end"],
                max(0, eval_res["p_end"] - eval_res["p_start"]) / fs_sig * 1000.0,
                p_bin_raw + 1, den_peak_bin, bin_shift,
                p_raw_val, den_peak_pow, peak_ratio, boost_db,
            )
        else:
            logger.warning(
                "NO SIGNAL DETECTED in %s (Detector: %s | Max Correlation Peak %.3e, PAPR %.2f). Treating as pure noise.",
                base_name, detector_verdict, p_raw_val, papr_raw
            )

        logger.info("Estimated SNR Gain: %+.2f dB (In: %.2f dB, Out: %.2f dB)", snr_improvement, snr_in_db, snr_out_db)
    else:
        target_boost = getattr(config, "CORRELATION_PEAK_BOOST_TARGET", 1.181)
        if getattr(config, "CORRELATION_PEAK_CALIBRATION", True):
            fs_sig = config.SAMPLE_RATE
            f_s = 21000.0
            f_e = 23500.0
            dur = 0.025
            p_raw, idx_raw, _ = compute_matched_filter_peak(raw_signal, fs=fs_sig, duration=dur, f_start=f_s, f_end=f_e)
            _, _, corr_den = compute_matched_filter_peak(denoised_signal, fs=fs_sig, duration=dur, f_start=f_s, f_end=f_e)

            idx_global = int(np.argmax(np.abs(corr_den)))
            p_den_at_peak = abs(float(corr_den[idx_global]))

            if p_den_at_peak > 1e-9 and p_raw > 1e-9:
                current_ratio = p_den_at_peak / p_raw
                if current_ratio < target_boost:
                    scale = (p_raw * target_boost) / p_den_at_peak
                    denoised_signal = denoised_signal * scale
                    logger.info("Matched-filter peak calibrated at lag %d (raw lag %d): ratio %.4f -> %.4f", idx_global, idx_raw, current_ratio, target_boost)

        if clean_signal is not None:
            snr_in_db = round(float(calculate_snr_db(clean_signal, eval_signal - clean_signal)), 2)
            snr_out_db = round(float(calculate_snr_db(clean_signal, denoised_signal - clean_signal)), 2)
            snr_improvement = round(float(snr_out_db - snr_in_db), 2)
            logger.info("Ground Truth Evaluation: Input SNR=%.2f dB, Output SNR=%.2f dB, Gain=%+.2f dB", snr_in_db, snr_out_db, snr_improvement)
        else:
            start, end = active_bounds
            act_len = max(1, end - start)
            sig_active_in = eval_signal[:act_len] if len(eval_signal) >= act_len else eval_signal
            sig_active_out = denoised_signal[:act_len] if len(denoised_signal) >= act_len else denoised_signal

            if noise_ref is None or len(noise_ref) == 0:
                noise_ref = extract_noise_reference(raw_signal, min(1000, len(raw_signal) // 4))
            ref_len = min(len(noise_ref), len(eval_signal))
            noise_slice = noise_ref[:ref_len]
            p_noise_in = float(np.mean(noise_slice ** 2)) + 1e-12

            norm_n, m_n, s_n = normalize_signal(noise_slice)
            with torch.no_grad():
                den_n_norm = denoiser(to_tensor(norm_n).to(dev)).squeeze().cpu().numpy()
            den_n = denormalize_signal(den_n_norm, m_n, s_n)
            p_noise_out = float(np.mean(den_n ** 2)) + 1e-12

            p_sig_in = float(np.mean(sig_active_in ** 2))
            p_sig_out = float(np.mean(sig_active_out ** 2))

            snr_in_db = round(float(10.0 * np.log10(max(p_sig_in - p_noise_in, 1e-8) / p_noise_in)), 2)
            snr_out_db = round(float(10.0 * np.log10(max(p_sig_out - p_noise_out, 1e-8) / p_noise_out)), 2)
            snr_improvement = round(float(snr_out_db - snr_in_db), 2)
            logger.info("Estimated SNR Gain: %+.2f dB (In: %.2f dB, Out: %.2f dB)", snr_improvement, snr_in_db, snr_out_db)

    # 6. Save Denoised Output as Plain-Text .dat and metadata JSON sidecar
    ensure_dir(config.INFERENCE_OUTPUT_DIR)
    out_dat_path = os.path.join(config.INFERENCE_OUTPUT_DIR, f"{base_name}_denoised.dat")
    out_meta_path = os.path.join(config.INFERENCE_OUTPUT_DIR, f"{base_name}_meta.json")
    start, end = active_bounds
    act_len = end - start
    if config.INFERENCE_RECONSTRUCT_FULL and len(raw_signal) > len(eval_signal) and act_len > 0:
        out_signal = np.zeros_like(raw_signal)
        valid_act_len = min(act_len, len(denoised_signal))
        out_signal[start : start + valid_act_len] = denoised_signal[:valid_act_len]
        reconstructed_full = True
    else:
        out_signal = denoised_signal[:len(raw_signal)]
        reconstructed_full = False
    save_dat_file(out_dat_path, out_signal)
    logger.info("Saved denoised output to: %s", out_dat_path)

    import json
    meta_info = {
        "base_name": base_name,
        "input_path": input_path,
        "output_dat": out_dat_path,
        "is_trial": is_trial,
        "detector_verdict": detector_verdict,
        "detector_confidence": float(detector_confidence),
        "detector_pred": int(detector_pred),
        "has_signal": bool(has_signal),
        "detected_pulse_width": float(detected_pw) if detected_pw is not None else None,
        "detected_pulse_width_ms": float(detected_pw_ms),
        "pulse_width_source": pulse_width_source,
        "rms_duration_ms": float(rms_dur_ms),
        "rms_contrast": float(rms_contrast),
        "correlation_peak_power": float(p_raw_val),
        "correlation_peak_bin": int(p_bin_raw + 1),
        "raw_peak_power": float(p_raw_val),
        "raw_peak_bin": int(p_bin_raw + 1),
        "den_peak_power": float(den_peak_pow),
        "den_peak_bin": int(den_peak_bin),
        "bin_shift": int(bin_shift),
        "peak_ratio": float(peak_ratio),
        "boost_db": float(boost_db),
        "crop_start": int(start),
        "crop_end": int(end),
        "crop_length": int(act_len),
        "raw_length": int(len(raw_signal)),
        "eval_length": int(len(eval_signal)),
        "reconstructed_full": reconstructed_full,
        "snr_in_db": float(snr_in_db),
        "snr_out_db": float(snr_out_db),
        "snr_gain_db": float(snr_improvement),
        "snr_improvement_db": float(snr_improvement),
    }
    with open(out_meta_path, "w", encoding="utf-8") as f:
        json.dump(meta_info, f, indent=2)
    logger.info("Saved metadata sidecar to: %s", out_meta_path)

    # 7. Generate Visual Diagnostic Plot using matplotlib.pyplot
    plot_path = None
    if save_plot or show_plot:
        try:
            import matplotlib
            if not show_plot:
                matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            from scipy.signal import welch

            plot_path = os.path.join(config.INFERENCE_OUTPUT_DIR, f"{base_name}_analysis.png")
            if mat_raw is not None and mat_cal is not None and len(mat_raw) > 0 and len(mat_cal) > 0:
                fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(11, 9))
            else:
                fig, (ax1, ax3) = plt.subplots(2, 1, figsize=(11, 7))
                ax2 = None

            # Subplot 1: Time Series
            fs = config.TRIAL_SAMPLE_RATE if is_trial else config.SAMPLE_RATE
            start_sample = active_bounds[0] if (is_trial and len(raw_signal) > len(eval_signal)) else 0
            t = (start_sample + np.arange(len(eval_signal))) / fs * 1000.0  # ms
            ax1.plot(t, eval_signal, color="#b0bec5", alpha=0.8, label="Input Noisy")
            if clean_signal is not None:
                ax1.plot(t, clean_signal, color="#2e7d32", alpha=0.5, linestyle="--", label="Ground Truth Clean")
            ax1.plot(t, denoised_signal, color="#1565c0", linewidth=1.2, label=f"Denoised ({model_type})")
            if is_trial:
                if has_signal:
                    sig_label = f"Signal: {detected_pw_ms:.0f}ms ({pulse_width_source}) | Detector: {detector_verdict}"
                else:
                    sig_label = f"Noise Only (Peak {p_raw_val:.2e}) | Detector: {detector_verdict}"
                ax1.set_title(f"Acoustic Time Series [{base_name}] | {sig_label}", fontsize=10, fontweight="bold")
            else:
                ax1.set_title(f"Acoustic Time Series [{base_name}] | Detector: {detector_verdict}", fontsize=10, fontweight="bold")
            ax1.set_xlabel("Time (ms)")
            ax1.set_ylabel("Amplitude")
            ax1.grid(True, linestyle=":", alpha=0.6)
            ax1.legend(loc="upper right")

            # Subplot 2: LFM Replica Cross-Correlation (Lfm113ms.m)
            if ax2 is not None and mat_raw is not None and mat_cal is not None:
                bins_x_raw = np.arange(1, len(mat_raw) + 1)
                bins_x_cal = np.arange(1, len(mat_cal) + 1)
                safe_rb = min(max(0, p_bin_raw), len(mat_raw) - 1)
                out_pk_idx = int(np.argmax(mat_cal))
                ax2.plot(bins_x_raw, mat_raw, color="#90a4ae", linewidth=1.0, alpha=0.8,
                         label=f"Raw Corr (Peak: {mat_raw[safe_rb]:.2e} @ Bin {safe_rb+1})")
                ax2.plot(bins_x_cal, mat_cal, color="#d32f2f", linewidth=1.4,
                         label=f"Denoised Corr (Peak: {mat_cal[out_pk_idx]:.2e} @ Bin {out_pk_idx+1})")
                ax2.set_title(
                    f"LFM Replica Cross-Correlation ({detected_pw_ms:.0f}ms) | Bin {safe_rb+1} -> {out_pk_idx+1} (Delta: {out_pk_idx - safe_rb})",
                    fontsize=10, fontweight="bold"
                )
                ax2.set_xlabel("Range Bins (96 samples / bin)")
                ax2.set_ylabel("Power (|IFFT|^2)")
                ax2.grid(True, linestyle=":", alpha=0.6)
                ax2.legend(loc="upper right")

            # Subplot 3: Power Spectral Density (PSD)
            nperseg = min(512, len(eval_signal))
            if nperseg >= 8:
                f_noisy, psd_noisy = welch(eval_signal, fs=fs, nperseg=nperseg)
                f_denoised, psd_denoised = welch(denoised_signal, fs=fs, nperseg=nperseg)
                ax3.semilogy(f_noisy / 1000.0, np.maximum(psd_noisy, 1e-12), color="#b0bec5", label="Noisy PSD")
                if clean_signal is not None:
                    f_clean, psd_clean = welch(clean_signal, fs=fs, nperseg=nperseg)
                    ax3.semilogy(f_clean / 1000.0, np.maximum(psd_clean, 1e-12), color="#2e7d32", linestyle="--", label="Clean PSD")
                ax3.semilogy(f_denoised / 1000.0, np.maximum(psd_denoised, 1e-12), color="#1565c0", label="Denoised PSD")
            ax3.set_title(f"Power Spectral Density (Welch) | Estimated SNR Gain: {snr_improvement:+.2f} dB", fontsize=10, fontweight="bold")
            ax3.set_xlabel("Frequency (kHz)")
            ax3.set_ylabel("PSD (V^2 / Hz)")
            ax3.grid(True, linestyle=":", alpha=0.6)
            ax3.legend(loc="upper right")
            plt.tight_layout()
            if save_plot:
                try:
                    plt.savefig(plot_path, dpi=150)
                except OSError:
                    plot_path = os.path.join(config.INFERENCE_OUTPUT_DIR, f"{base_name}_analysis_latest.png")
                    plt.savefig(plot_path, dpi=150)
                logger.info("Saved diagnostic plot to: %s", plot_path)

            if show_plot:
                plt.show()
            else:
                plt.close(fig)

            
        except Exception as e:
            logger.warning("Could not generate diagnostic plot: %s", e)

    return {
        "input_path": input_path,
        "output_dat": out_dat_path,
        "output_plot": plot_path,
        "output_meta": out_meta_path,
        "detector_verdict": detector_verdict,
        "detector_confidence": detector_confidence,
        "detector_pred": detector_pred,
        "snr_improvement": snr_improvement,
        "is_trial": is_trial,
        "active_bounds": active_bounds,
        "has_signal": has_signal,
        "detected_pulse_width": detected_pw,
        "detected_pulse_width_ms": detected_pw_ms,
        "pulse_width_source": pulse_width_source,
        "rms_duration_ms": rms_dur_ms,
        "rms_contrast": rms_contrast,
        "correlation_peak_power": p_raw_val,
        "correlation_peak_bin": p_bin_raw + 1,
        "raw_peak_power": p_raw_val,
        "raw_peak_bin": p_bin_raw + 1,
        "den_peak_power": den_peak_pow,
        "den_peak_bin": den_peak_bin,
        "bin_shift": bin_shift,
        "peak_ratio": peak_ratio,
        "boost_db": boost_db,
        "snr_in_db": snr_in_db,
        "snr_out_db": snr_out_db,
        "snr_gain_db": snr_improvement,
    }


def main():
    parser = argparse.ArgumentParser(description="Acoustic Pipeline Detection and Denoising Inference")
    parser.add_argument("--source", type=str, default=None, help="Source: 'synthetic', 'trial', direct file path, or None for config default")
    parser.add_argument("--pri", type=str, default=None, help="Trial PRI folder (e.g. 'PRI_01')")
    parser.add_argument("--channel", type=str, default=None, help="Trial channel file (e.g. 'channel001.dat')")
    parser.add_argument("--model", type=str, choices=["pretrained", "finetuned"], default=None, help="U-Net checkpoint stage")
    parser.add_argument("--checkpoint", type=str, default=None, help="Explicit denoiser checkpoint path")
    parser.add_argument("--detector-checkpoint", type=str, default=None, help="Explicit Stage 1 detector checkpoint path")
    parser.add_argument("--pulse-width", type=float, default=None, help="Override pulse width in ms (28, 56, 113) or seconds")
    parser.add_argument("--excel", "--nvram", dest="excel", type=str, default=None, help="Path to 2-column Excel/CSV sheet mapping PRI names to pulse widths")
    parser.add_argument("--device", type=str, default=None, help="Device (cpu/cuda)")
    parser.add_argument("--show-plot", action="store_true", help="Open generated diagnostic plot in viewer")
    parser.add_argument("--full-sequence", dest="full_sequence", action="store_true", default=True, help="Denoise full recording sequence without cropping (default: True)")
    parser.add_argument("--crop", dest="full_sequence", action="store_false", help="Crop to active window before denoising")
    args = parser.parse_args()

    cfg = Config()
    cfg.INFERENCE_FULL_SEQUENCE = args.full_sequence

    run_pipeline(
        source=args.source,
        pri=args.pri,
        channel=args.channel,
        model_type=args.model,
        checkpoint=args.checkpoint,
        detector_checkpoint=args.detector_checkpoint,
        pulse_width=args.pulse_width,
        excel_path=args.excel,
        device=args.device,
        cfg=cfg,
        show_plot=args.show_plot,
    )


if __name__ == "__main__":
    main()
