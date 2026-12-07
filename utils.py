"""
Stateless, import-safe utility functions for signal processing, file I/O,
envelope detection, and tensor conversions.
"""

import os
import random
import logging
from typing import Tuple, Dict, Any, Optional, Union, List, Sequence
import numpy as np
import torch

try:
    from .config import Config
except (ImportError, ValueError):
    from config import Config

logger = logging.getLogger(__name__)


def set_seed(seed: int = 42, deterministic: bool = False) -> None:
    """
    Set seeds across Python, NumPy, and PyTorch for reproducible runs.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def ensure_dir(path: str) -> None:
    """
    Ensure directory exists on disk.
    If path has a file extension or is a file path, creates its parent directory.
    """
    if os.path.splitext(path)[1]:
        dir_path = os.path.dirname(path)
    else:
        dir_path = path
    if dir_path:
        os.makedirs(dir_path, exist_ok=True)


def load_dat_file(
    path: str,
    expected_length: Optional[int] = None,
    verbose: bool = False,
) -> np.ndarray:
    """
    Robustly parse plain-text .dat files (one float per line).
    - Skips blank lines and lines starting with '#'
    - Tolerates CRLF (\\r\\n) and LF (\\n) line endings
    - Tracks and counts parse errors
    - Raises ValueError if no valid floats could be parsed
    - Zero-pads or truncates to expected_length with a logged warning if specified
    - Returns a 1D float32 numpy array
    """
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Data file not found: {path}")

    values = []
    parse_errors = 0

    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line_num, line in enumerate(f, start=1):
            cleaned = line.strip()
            if not cleaned or cleaned.startswith("#"):
                continue
            try:
                val = float(cleaned)
                values.append(val)
            except ValueError:
                parse_errors += 1
                if verbose:
                    logger.warning("Parse error at line %d in %s: '%s'", line_num, path, cleaned)

    if parse_errors > 0:
        logger.warning("Encountered %d unparseable lines in %s", parse_errors, path)

    if len(values) == 0:
        raise ValueError(f"No valid numeric data found in file: {path}")

    arr = np.asarray(values, dtype=np.float32)

    if expected_length is not None:
        curr_len = len(arr)
        if curr_len < expected_length:
            logger.warning(
                "File %s has length %d < expected %d. Zero-padding.",
                path, curr_len, expected_length
            )
            pad_width = expected_length - curr_len
            arr = np.pad(arr, (0, pad_width), mode="constant", constant_values=0.0)
        elif curr_len > expected_length:
            logger.warning(
                "File %s has length %d > expected %d. Truncating.",
                path, curr_len, expected_length
            )
            arr = arr[:expected_length]

    return arr


def save_dat_file(path: str, signal: Union[np.ndarray, torch.Tensor], decimal_places: int = 6) -> None:
    """
    Save 1D signal to a plain-text .dat file formatted with Windows CRLF (\\r\\n), one float per line (%.6f).
    """
    ensure_dir(path)
    if isinstance(signal, torch.Tensor):
        signal = signal.detach().cpu().squeeze().numpy()
    signal = np.asarray(signal, dtype=np.float64).ravel()
    fmt = f"%.{decimal_places}f\r\n"

    with open(path, "wb") as f:
        content = "".join(fmt % val for val in signal).encode("ascii")
        f.write(content)


def compute_rms_envelope(signal: np.ndarray, window: int) -> np.ndarray:
    """
    Compute moving RMS envelope in O(N) time using cumulative sums with edge padding.
    Output has identical length to input signal.
    """
    signal = np.asarray(signal, dtype=np.float64)
    n = len(signal)
    if n == 0:
        return np.array([], dtype=np.float32)
    if window <= 1:
        return np.abs(signal).astype(np.float32)

    window = min(window, n)
    sq = signal ** 2

    # Symmetrical edge padding
    pad_left = window // 2
    pad_right = window - 1 - pad_left
    sq_padded = np.pad(sq, (pad_left, pad_right), mode="edge")

    # Cumulative sum for O(N) moving window calculation
    cumsum = np.cumsum(np.concatenate(([0.0], sq_padded)))
    window_sum = cumsum[window: window + n] - cumsum[:n]
    mean_sq = np.maximum(window_sum / float(window), 0.0)
    rms = np.sqrt(mean_sq)
    return rms.astype(np.float32)


def estimate_noise_floor(rms: np.ndarray, percentile: float = 20.0) -> float:
    """
    Estimate background noise floor as a low percentile of the RMS envelope.
    """
    if len(rms) == 0:
        return 0.0
    return float(np.percentile(rms, percentile))


def detect_active_region(
    rms: np.ndarray,
    noise_floor: float,
    threshold_factor: float,
    pad_samples: int,
    signal_length: int,
    max_len: Optional[int] = None,
) -> Tuple[int, int]:
    """
    Identify (start, end) index bounds of active pulse region.
    Uses peak energy detection and contiguous expansion above threshold to avoid
    turn-on transients or spurious noise spikes triggering false bounds.
    Pads detected region and clamps within [0, signal_length].
    If max_len is specified and padded bounds exceed max_len, centers a max_len
    window covering the pulse.
    Falls back to (0, signal_length) with a warning if no samples exceed threshold.
    """
    threshold = noise_floor * threshold_factor
    if len(rms) == 0:
        return 0, signal_length

    peak_idx = int(np.argmax(rms))
    if rms[peak_idx] <= threshold:
        logger.warning(
            "No samples exceeded threshold (factor=%.2f, floor=%.4e). "
            "Falling back to entire signal length.",
            threshold_factor, noise_floor
        )
        return 0, signal_length

    # Contiguous expansion from highest energy peak
    left = peak_idx
    while left > 0 and rms[left - 1] > threshold:
        left -= 1
    right = peak_idx + 1
    while right < signal_length and rms[right] > threshold:
        right += 1

    start = max(0, left - pad_samples)
    end = min(signal_length, right + pad_samples)

    if max_len is not None and (end - start) > max_len:
        span = right - left
        if span <= max_len:
            slack = max_len - span
            lead = min(pad_samples, slack // 3)
            start = max(0, left - lead)
            end = min(signal_length, start + max_len)
            if (end - start) < max_len and start > 0:
                start = max(0, end - max_len)
        else:
            start = max(0, peak_idx - max_len // 3)
            end = min(signal_length, start + max_len)
            if (end - start) < max_len and start > 0:
                start = max(0, end - max_len)

    return start, end


def extract_active_region(
    signal: np.ndarray,
    cfg: Config,
    target_length: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Extract active region and noise segment from a raw recording.
    Automatically selects trial vs synthetic parameters based on signal length
    or configuration if not explicitly provided.
    Preserves exact sample alignment when input signal length <= target_length.
    Returns:
        dict with keys:
            'active': np.ndarray padded/truncated to target_length
            'noise': np.ndarray concatenated segments outside active window
            'start': int start index
            'end': int end index
            'noise_floor': float
            'threshold': float
    """
    signal = np.asarray(signal, dtype=np.float32)
    sig_len = len(signal)

    # Determine parameter set (trial data is ~19.3k samples or sampled at 17.8 kHz)
    is_trial = (sig_len < 22000) or (sig_len in range(15000, 35000) and sig_len != cfg.SIGNAL_LENGTH)
    rms_window = cfg.TRIAL_RMS_WINDOW if is_trial else cfg.EXTRACTION_RMS_WINDOW
    pad_samples = cfg.TRIAL_PAD_SAMPLES if is_trial else cfg.EXTRACTION_PAD_SAMPLES
    out_length = target_length or (cfg.TRIAL_SIGNAL_LENGTH if is_trial else cfg.SIGNAL_LENGTH)
    threshold_factor = cfg.EXTRACTION_THRESHOLD_FACTOR
    noise_percentile = cfg.EXTRACTION_NOISE_PERCENTILE

    rms = compute_rms_envelope(signal, rms_window)
    noise_floor = estimate_noise_floor(rms, noise_percentile)
    threshold = noise_floor * threshold_factor

    # If the input signal is already within target_length, maintain exact sample alignment (0 shift)
    if sig_len <= out_length:
        start = 0
        end = sig_len
        if sig_len < out_length:
            active = np.pad(signal, (0, out_length - sig_len), mode="constant", constant_values=0.0)
        else:
            active = signal.copy()
        w_ref = cfg.TRIAL_NOISE_REF_WINDOW if is_trial else cfg.NOISE_REF_WINDOW
        noise_seg = extract_noise_reference(signal, min(w_ref, sig_len))
        return {
            "active": active.astype(np.float32),
            "noise": noise_seg.astype(np.float32),
            "start": start,
            "end": end,
            "noise_floor": float(noise_floor),
            "threshold": float(threshold),
        }

    start, end = detect_active_region(
        rms,
        noise_floor,
        threshold_factor,
        pad_samples,
        sig_len,
        max_len=out_length,
    )

    # Coherent LFM Replica localization for low / negative SNR conditions:
    # Under negative SNR, RMS can trigger on ambient ocean noise bursts rather than the chirp.
    # We verify / localize the true pulse onset using the guide's MATLAB replica correlation algorithm.
    if is_trial and sig_len > out_length:
        p_onset, p_pow, p_papr = detect_pulse_via_lfm_correlation(signal, fs=cfg.TRIAL_SAMPLE_RATE)
        # If the replica correlation identifies a distinct peak (PAPR >= 2.5) and RMS either missed it
        # or fell back to the whole signal:
        if p_papr >= 2.5 and (not (start <= p_onset <= end) or (start == 0 and end == sig_len)):
            logger.info(
                "Negative/Low SNR detected (PAPR=%.2f): Overriding RMS bounds [%d, %d] "
                "with LFM replica correlation onset at sample %d.",
                p_papr, start, end, p_onset
            )
            start = max(0, p_onset - pad_samples)
            end = min(sig_len, start + out_length)
            if (end - start) < out_length and start > 0:
                start = max(0, end - out_length)
    elif (start == 0 and end == sig_len) and sig_len > out_length:
        fs_sig = cfg.SAMPLE_RATE
        p_onset = find_pulse_via_matched_filter(signal, fs=fs_sig, duration=0.025, f_start=21000.0, f_end=23500.0)
        logger.info("Low-SNR detected: matched-filter replica localized pulse onset at sample %d", p_onset)
        start = max(0, p_onset - pad_samples)
        end = min(sig_len, start + out_length)
        if (end - start) < out_length and start > 0:
            start = max(0, end - out_length)

    active_raw = signal[start:end].copy()
    act_len = len(active_raw)

    if act_len < out_length:
        # Smooth cosine taper on the tail to avoid sharp step-edge Gibbs ringing
        taper_len = min(50, act_len // 4)
        if taper_len > 0:
            taper = 0.5 * (1.0 + np.cos(np.linspace(0, np.pi, taper_len, dtype=np.float32)))
            active_raw[-taper_len:] *= taper
        active = np.pad(active_raw, (0, out_length - act_len), mode="constant", constant_values=0.0)
    elif act_len > out_length:
        active = active_raw[:out_length]
    else:
        active = active_raw

    # Concatenate inactive segments outside [start, end]
    noise_parts = []
    if start > 0:
        noise_parts.append(signal[:start])
    if end < sig_len:
        noise_parts.append(signal[end:])

    if noise_parts:
        noise_seg = np.concatenate(noise_parts)
    else:
        noise_seg = signal.copy()

    return {
        "active": active.astype(np.float32),
        "noise": noise_seg.astype(np.float32),
        "start": start,
        "end": end,
        "noise_floor": float(noise_floor),
        "threshold": float(threshold),
    }


def extract_noise_reference(signal: np.ndarray, window_len: int) -> np.ndarray:
    """
    Extract lowest-energy sliding window of length window_len in O(N) time.
    Used as robust fallback when inactive regions are constrained.
    """
    signal = np.asarray(signal, dtype=np.float32)
    n = len(signal)
    if n <= window_len:
        return np.pad(signal, (0, max(0, window_len - n)), mode="constant")

    sq = (signal.astype(np.float64)) ** 2
    cumsum = np.cumsum(np.concatenate(([0.0], sq)))
    win_energy = cumsum[window_len:] - cumsum[:-window_len]
    min_idx = int(np.argmin(win_energy))
    return signal[min_idx: min_idx + window_len].astype(np.float32)


def lfm_replica_ge(
    pulse_width: float = 56e-3,
    points: int = 2048,
    tgt_rel_vel: Union[float, int, List[float], np.ndarray] = 10,
    c: float = 1500.0,
    f0_start: float = 21.0e3,
    f1_end: float = 23.5e3,
    fs: float = 1.0 / 56e-6,
) -> np.ndarray:
    """
    Generate Doppler-adjusted analytical LFM replica array matching the MATLAB LfmReplicaGe implementation.

    Parameters:
        pulse_width: Pulse duration in seconds (e.g. 56e-3, 113e-3).
        points: Total FFT block length (e.g. 2048).
        tgt_rel_vel: Relative velocity or velocities (knots scale, default 10).
        c: Velocity of sound in water (m/s, default 1500).
        f0_start: LFM carrier start frequency (Hz, default 21.0 kHz).
        f1_end: LFM carrier end frequency (Hz, default 23.5 kHz).
        fs: Sampling frequency (Hz, default 1 / 56 us ~ 17857.14 Hz).

    Returns:
        replica: (points, n_replica) complex64 numpy array of analytical replicas.
    """
    vel = np.atleast_1d(tgt_rel_vel).astype(np.float64)
    n_replica = len(vel)
    replica = np.zeros((points, n_replica), dtype=np.complex64)

    for i in range(n_replica):
        alpha = float(vel[i] / c)
        f0 = (1.0 + alpha) * f0_start - fs
        f1 = (1.0 + alpha) * f1_end - fs
        n_pts = int(np.floor(fs * pulse_width / (1.0 + alpha)))
        n_pts = min(n_pts, points)
        if n_pts <= 0:
            continue
        mu = (f1 - f0) * fs / float(n_pts)
        t = np.arange(1, n_pts + 1, dtype=np.float64) / fs
        phase = 2.0 * np.pi * (f0 * t + 0.5 * mu * t * t)
        replica[:n_pts, i] = np.cos(phase) + 1j * np.sin(phase)

    return replica


def precompute_lfm_replica_fft(
    pulse_width: float = 56e-3,
    points: int = 2048,
    tgt_rel_vel: Union[float, int] = 10,
    c: float = 1500.0,
    f0_start: float = 21.0e3,
    f1_end: float = 23.5e3,
    fs: float = 1.0 / 56e-6,
) -> np.ndarray:
    """Precompute and return the conjugated FFT of the analytical LFM replica."""
    effective_points = 4096 if (pulse_width > 70e-3 or points > 2048) else 2048
    rep = lfm_replica_ge(
        pulse_width=pulse_width,
        points=effective_points,
        tgt_rel_vel=tgt_rel_vel,
        c=c,
        f0_start=f0_start,
        f1_end=f1_end,
        fs=fs,
    )
    return np.conj(np.fft.fft(rep[:, 0], n=effective_points))


def estimate_pulse_width_rms(
    signal: np.ndarray,
    fs: float = 1.0 / 56e-6,
    window_ms: float = 5.0,
    center_sample: Optional[int] = None,
) -> Tuple[Optional[float], float, float, int, int]:
    """
    Estimate acoustic pulse width by evaluating the RMS active energy window length.
    Index-error safe on empty, short, or flat/noise-only signals.

    1. Zero-phase bandpass filter to LFM transmission band (2.5 - 6.5 kHz).
    2. Compute sliding RMS energy envelope over 5 ms window (~89 samples).
    3. Determine background noise floor and peak envelope value.
    4. If center_sample is given, anchor local peak search within [center_sample - 500, center_sample + 140ms]
       to avoid isolated pre-arrival noise spikes hijacking the duration estimate.
    5. Measure the contiguous pulse duration where RMS envelope exceeds adaptive threshold.

    Returns:
        estimated_pw: Best matching pulse width in seconds (28e-3, 56e-3, 113e-3),
                      or None if pure noise / insufficient contrast / invalid length.
        duration_ms: Measured active pulse envelope duration in milliseconds.
        contrast: Peak-to-Noise-Floor ratio of the envelope.
        start_sample: Estimated onset sample index (clamped in [0, N-1]).
        end_sample: Estimated offset sample index (clamped in [0, N-1]).
    """
    sig = np.asarray(signal, dtype=np.float32).ravel()
    n_sig = len(sig)
    if n_sig < 16 or fs <= 0:
        return None, 0.0, 1.0, 0, max(0, n_sig - 1)

    bpf = apply_bandpass_filter(sig, fs=fs, lowcut=2500.0, highcut=6500.0)
    w_len = max(8, min(n_sig, int(round(window_ms * 1e-3 * fs))))
    rms = compute_rms_envelope(bpf, window=w_len)
    if len(rms) == 0:
        return None, 0.0, 1.0, 0, max(0, n_sig - 1)

    floor = float(np.percentile(rms, 25.0))
    if center_sample is not None and 0 <= center_sample < len(rms):
        win_start = max(0, int(center_sample) - int(round(0.030 * fs)))
        win_end = min(len(rms), int(center_sample) + int(round(0.140 * fs)))
        if win_end > win_start:
            local_rel = int(np.argmax(rms[win_start:win_end]))
            pk_idx = win_start + local_rel
            peak = float(rms[pk_idx])
        else:
            pk_idx = int(np.argmax(rms))
            peak = float(rms[pk_idx])
    else:
        pk_idx = int(np.argmax(rms))
        peak = float(rms[pk_idx])

    contrast = peak / (floor + 1e-12)
    if contrast < 1.8 or peak <= 1e-9:
        return None, 0.0, contrast, 0, 0

    thresh = floor + 0.15 * (peak - floor)

    l = pk_idx
    while l > 0 and rms[l - 1] > thresh:
        l -= 1
    r = pk_idx
    while r < len(rms) - 1 and rms[r + 1] > thresh:
        r += 1

    span_samples = r - l + 1
    duration_ms = span_samples / fs * 1000.0

    if duration_ms >= 105.0:
        pw_est = 113e-3
    elif duration_ms <= 38.0:
        pw_est = 28e-3
    else:
        pw_est = 56e-3

    return pw_est, duration_ms, contrast, int(l), int(r)


def lfm113ms_correlation(
    signal: np.ndarray,
    pulse_width: float = 56e-3,
    points: int = 2048,
    lag: int = 96,
    tgt_rel_vel: Union[float, int, List[float], np.ndarray] = 10,
    c: float = 1500.0,
    f0_start: float = 21.0e3,
    f1_end: float = 23.5e3,
    fs: float = 1.0 / 56e-6,
    c_rep_fft: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, int, int]:
    """
    Block-FFT cross-correlation algorithm faithful to MATLAB Lfm113ms.m.
    Processes the raw recording in overlapping blocks and computes matched-filter power
    binned into range bins of width `lag` samples.
    Supports multi-pulse widths (28ms, 56ms, 113ms) with zero circular aliasing
    and unified range bin delay mapping (step=960 samples, range_bins=11), ensuring
    identical bin counts across 28ms, 56ms, and 113ms to prevent IndexError.

    Returns:
        out_powers: 1D float32 array of peak squared powers across range bins.
        bin_sample_indices: 1D int32 array of corresponding sample indices in signal.
        peak_bin_idx: Index of bin with maximum power (0-indexed; MATLAB bin is peak_bin_idx + 1).
        peak_sample_idx: Approximate sample index of the true coherent pulse arrival in signal.
    """
    signal = np.asarray(signal, dtype=np.float32).ravel()
    orig_len = len(signal)
    if orig_len == 0:
        return np.array([0.0], dtype=np.float32), np.array([0], dtype=np.int32), 0, 0

    if pulse_width is None:
        pulse_width = 56e-3

    # For pulses longer than 70ms (e.g. 113ms, ~2004 samples), use 4096-point FFT to eliminate
    # circular time aliasing, while keeping range_bins=11 and step=960 for exact bin alignment.
    effective_points = 4096 if (pulse_width > 70e-3 or points > 2048) else 2048
    base_points = 2048
    n_smp = orig_len
    if n_smp < effective_points:
        pad_w = effective_points - n_smp
        signal = np.pad(signal, (0, pad_w), mode="constant")
        n_smp = len(signal)

    range_bins = 11
    step = lag * (range_bins - 1)  # 960 samples

    if c_rep_fft is None or len(c_rep_fft) != effective_points:
        rep = lfm_replica_ge(
            pulse_width=pulse_width,
            points=effective_points,
            tgt_rel_vel=tgt_rel_vel,
            c=c,
            f0_start=f0_start,
            f1_end=f1_end,
            fs=fs,
        )
        c_rep_fft = np.conj(np.fft.fft(rep[:, 0], n=effective_points))

    # Scale factor to align FFT power scale to standard 2048 points
    scale_factor = (2048.0 / float(effective_points)) ** 2

    out_list = []
    bin_centers = []

    # Iterate over the unified 2048-point block grid so all pulse widths produce
    # identical bin counts and cover signals right up to the end of the file.
    loop_limit = max(1, n_smp - base_points + 1)
    for i in range(0, loop_limit, step):
        x = signal[i : i + effective_points]
        if len(x) < effective_points:
            x = np.pad(x, (0, effective_points - len(x)), mode="constant")
        y = np.fft.fft(x, n=effective_points)
        mul = y * c_rep_fft
        # In MATLAB: iff = abs(ifft(mul) * points).^2
        iff = np.abs(np.fft.ifft(mul) * effective_points) ** 2
        for k in range(range_bins):
            first = k * lag
            last = min(first + lag, effective_points)
            sub_iff = iff[first:last]
            if len(sub_iff) == 0:
                continue
            max_rel = int(np.argmax(sub_iff))
            out_list.append(float(sub_iff[max_rel]) * scale_factor)
            bin_centers.append(min(int(i + first + max_rel), orig_len - 1))

    out_arr = np.array(out_list, dtype=np.float32)
    bin_arr = np.array(bin_centers, dtype=np.int32)
    if len(out_arr) == 0:
        return np.array([0.0], dtype=np.float32), np.array([0], dtype=np.int32), 0, 0

    peak_bin = int(np.argmax(out_arr))
    peak_sample = int(bin_arr[peak_bin])
    return out_arr, bin_arr, peak_bin, peak_sample


def detect_lfm_pulse_and_width(
    signal: np.ndarray,
    candidate_pws: Sequence[float] = (28e-3, 56e-3, 113e-3),
    threshold: float = 1e13,
    points: int = 2048,
    lag: int = 96,
    tgt_rel_vel: Union[float, int] = 10,
    fs: float = 1.0 / 56e-6,
    precomputed_ffts: Optional[Dict[float, np.ndarray]] = None,
    fixed_pulse_width: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Evaluate LFM replica cross-correlations across candidate pulse widths
    (28 ms, 56 ms, 113 ms) — or using a fixed NVRAM/PRI pulse width if supplied —
    and determine if a valid acoustic signal is present based on peak threshold (>= 10^13)
    and coherent PAPR contrast. Anchors RMS active-window estimation at the coherent peak.
    """
    signal = np.asarray(signal, dtype=np.float32).ravel()
    if len(signal) == 0:
        empty_arr = np.array([0.0], dtype=np.float32)
        return {
            "has_signal": False,
            "pulse_width": None,
            "pulse_width_ms": 0.0,
            "best_candidate_pw": fixed_pulse_width or (56e-3 if 56e-3 in candidate_pws else candidate_pws[0]),
            "peak_power": 0.0,
            "peak_bin": 0,
            "peak_sample": 0,
            "papr": 1.0,
            "correlation_output": empty_arr,
            "lags": np.array([0], dtype=np.int32),
            "rms_pw": None,
            "rms_duration_ms": 0.0,
            "rms_contrast": 1.0,
            "rms_bounds": (0, 0),
            "pw_results": {},
        }

    eval_pws = [fixed_pulse_width] if (fixed_pulse_width is not None) else list(candidate_pws)
    pw_results = {}

    for pw in eval_pws:
        c_fft = precomputed_ffts.get(pw) if precomputed_ffts is not None else None
        out, lags, p_bin, p_smp = lfm113ms_correlation(
            signal,
            pulse_width=pw,
            points=points,
            lag=lag,
            tgt_rel_vel=tgt_rel_vel,
            fs=fs,
            c_rep_fft=c_fft,
        )
        pk_pow = float(out[p_bin]) if len(out) > 0 and p_bin < len(out) else 0.0
        med_pow = float(np.median(out)) if len(out) > 0 else 1e-12
        papr = pk_pow / (med_pow + 1e-12)
        n_pts = int(np.floor(fs * pw))
        norm_score = pk_pow / max(1.0, float(n_pts))

        pw_results[pw] = {
            "peak_power": pk_pow,
            "peak_bin": p_bin,
            "peak_sample": p_smp,
            "papr": papr,
            "norm_score": norm_score,
            "out": out,
            "lags": lags,
        }

    # Evaluate signal presence: check if correlation peak exceeds threshold (1e13)
    # and demonstrates coherent contrast (PAPR >= 3.5)
    max_pk_overall = max((pw_results[pw]["peak_power"] for pw in eval_pws), default=0.0)
    max_papr_overall = max((pw_results[pw]["papr"] for pw in eval_pws), default=1.0)
    has_signal = bool(max_pk_overall > threshold and max_papr_overall >= 3.5)

    if not has_signal:
        ref_pw = fixed_pulse_width if fixed_pulse_width is not None else (56e-3 if 56e-3 in eval_pws else eval_pws[0])
        ref = pw_results[ref_pw]
        rms_pw, rms_dur_ms, rms_contrast, l_rms, r_rms = estimate_pulse_width_rms(signal, fs=fs)
        return {
            "has_signal": False,
            "pulse_width": None,
            "pulse_width_ms": 0.0,
            "best_candidate_pw": ref_pw,
            "peak_power": max_pk_overall,
            "peak_bin": ref["peak_bin"],
            "peak_sample": ref["peak_sample"],
            "papr": ref["papr"],
            "correlation_output": ref["out"],
            "lags": ref["lags"],
            "rms_pw": rms_pw,
            "rms_duration_ms": rms_dur_ms,
            "rms_contrast": rms_contrast,
            "rms_bounds": (l_rms, r_rms),
            "pw_results": pw_results,
        }

    # Signal presence confirmed (> 10^13).
    if fixed_pulse_width is not None:
        best_pw = fixed_pulse_width
    else:
        # Coherent Multi-Pulse Width Decision Fusion based on matched-filter physics:
        # True LFM pulse width matches the replica chirp rate mu = B / T, producing huge coherent
        # power AND PAPR advantage over mismatched pulse widths, avoiding false RMS duration overrides
        # caused by fading (< 38ms) or reverberation tails (> 105ms) on 56ms trials.
        pk56 = pw_results[56e-3]["peak_power"] if 56e-3 in pw_results else 0.0
        pk28 = pw_results[28e-3]["peak_power"] if 28e-3 in pw_results else 0.0
        pk113 = pw_results[113e-3]["peak_power"] if 113e-3 in pw_results else 0.0

        papr56 = pw_results[56e-3]["papr"] if 56e-3 in pw_results else 1.0
        papr28 = pw_results[28e-3]["papr"] if 28e-3 in pw_results else 1.0
        papr113 = pw_results[113e-3]["papr"] if 113e-3 in pw_results else 1.0

        if 113e-3 in eval_pws and ((pk113 > 3.5 * pk56 and papr113 > 1.2 * papr56) or (pk113 > 5.0 * pk56)):
            best_pw = 113e-3
        elif 28e-3 in eval_pws and ((pk28 > 1.5 * pk56 and papr28 > 1.3 * papr56) or (pk28 > 2.2 * pk56)):
            best_pw = 28e-3
        elif 56e-3 in eval_pws:
            best_pw = 56e-3
        else:
            best_pw = max(eval_pws, key=lambda p: pw_results[p]["papr"])

    chosen = pw_results[best_pw]
    best_bin = chosen["peak_bin"]
    best_sample = chosen["peak_sample"]
    best_peak_pow = chosen["peak_power"]
    best_papr = chosen["papr"]
    best_out = chosen["out"]
    best_lags = chosen["lags"]

    # Anchor RMS active-window measurement at coherent peak arrival
    rms_pw, rms_dur_ms, rms_contrast, l_rms, r_rms = estimate_pulse_width_rms(
        signal, fs=fs, center_sample=best_sample
    )

    return {
        "has_signal": True,
        "pulse_width": best_pw,
        "pulse_width_ms": best_pw * 1000.0,
        "best_candidate_pw": best_pw,
        "peak_power": best_peak_pow,
        "peak_bin": best_bin,
        "peak_sample": best_sample,
        "papr": best_papr,
        "correlation_output": best_out,
        "lags": best_lags,
        "rms_pw": rms_pw,
        "rms_duration_ms": rms_dur_ms,
        "rms_contrast": rms_contrast,
        "rms_bounds": (l_rms, r_rms),
        "pw_results": pw_results,
    }


def detect_pulse_via_lfm_correlation(
    signal: np.ndarray,
    fs: float = 1.0 / 56e-6,
    pulse_width: Optional[float] = None,
    candidate_pws: Sequence[float] = (28e-3, 56e-3, 113e-3),
    threshold: float = 1e13,
    tgt_rel_vel: Union[float, int] = 10,
) -> Tuple[int, float, float]:
    """
    Locate pulse onset sample index and evaluate Peak-to-Average Power Ratio (PAPR)
    using the MATLAB Lfm113ms matched-filter algorithm. Supports auto pulse-width adaptation.

    Returns:
        peak_sample: Estimated onset sample index.
        peak_power: Peak correlation power.
        papr: Peak-to-Average Power Ratio (coherent contrast against noise floor).
    """
    if pulse_width is not None:
        out, bins, peak_bin, peak_sample = lfm113ms_correlation(
            signal=signal,
            pulse_width=pulse_width,
            tgt_rel_vel=tgt_rel_vel,
            fs=fs,
        )
        peak_pow = float(out[peak_bin]) if len(out) > 0 else 0.0
        mean_pow = float(np.mean(out)) if len(out) > 0 else 1e-12
        papr = peak_pow / (mean_pow + 1e-12)
        return peak_sample, peak_pow, papr
    else:
        det = detect_lfm_pulse_and_width(
            signal=signal,
            candidate_pws=candidate_pws,
            threshold=threshold,
            tgt_rel_vel=tgt_rel_vel,
            fs=fs,
        )
        return det["peak_sample"], det["peak_power"], det["papr"]


def find_pulse_via_matched_filter(
    signal: np.ndarray,
    fs: float,
    duration: float = 0.113,
    f_start: float = 3200.0,
    f_end: float = 5700.0,
) -> int:
    """
    Locate pulse onset via matched filtering against known LFM replica.
    Provides ~+24.5 dB processing gain, allowing pulse detection down to -15 dB SNR.
    """
    p_len = int(duration * fs)
    if len(signal) < p_len:
        return 0
    t = np.arange(p_len, dtype=np.float32) / fs
    k = (f_end - f_start) / duration
    replica = (np.sin(2 * np.pi * (f_start * t + 0.5 * k * t**2)) * np.hanning(p_len)).astype(np.float32)
    rep_norm = replica / (np.sqrt(np.sum(replica ** 2)) + 1e-12)
    corr = np.correlate(signal, rep_norm, mode="full")
    peak_idx = int(np.argmax(corr)) - (len(replica) - 1)
    return max(0, min(peak_idx, len(signal) - p_len))


def compute_matched_filter_peak(
    signal: np.ndarray,
    fs: float,
    duration: float = 0.113,
    f_start: float = 3200.0,
    f_end: float = 5700.0,
) -> Tuple[float, int, np.ndarray]:
    """
    Compute matched-filter cross-correlation peak magnitude, sample lag, and full correlation array.
    """
    p_len = int(round(duration * fs))
    if len(signal) < p_len:
        return 0.0, 0, np.array([], dtype=np.float32)
    t = np.arange(p_len, dtype=np.float32) / fs
    k = (f_end - f_start) / max(duration, 1e-6)
    replica = (np.sin(2 * np.pi * (f_start * t + 0.5 * k * (t ** 2))) * np.hanning(p_len)).astype(np.float32)
    rep_norm = replica / (np.sqrt(np.sum(replica ** 2)) + 1e-12)
    corr = np.correlate(signal, rep_norm, mode="valid")
    peak_idx = int(np.argmax(np.abs(corr)))
    return float(np.abs(corr[peak_idx])), peak_idx, corr


def apply_bandpass_filter(
    signal: np.ndarray,
    fs: float,
    lowcut: float,
    highcut: float,
    order: int = 4,
) -> np.ndarray:
    """
    Zero-phase Butterworth bandpass filter.
    Processes forward and reverse (filtfilt) to ensure zero phase distortion and zero delay.
    Removes out-of-band piecewise ReLU convolution hash and sensor DC drift.
    """
    try:
        from scipy.signal import butter, filtfilt
        arr = np.asarray(signal, dtype=np.float32)
        nyq = 0.5 * fs
        low = max(0.001, lowcut / nyq)
        high = min(0.999, highcut / nyq)
        if low >= high or len(arr) < 3 * (order * 2 + 1):
            return arr
        b, a = butter(order, [low, high], btype="bandpass")
        filtered = filtfilt(b, a, arr)
        return filtered.astype(np.float32)
    except Exception as e:
        logger.debug("Bandpass filtering fallback (skipped): %s", e)
        return np.asarray(signal, dtype=np.float32)


def normalize_signal(signal: np.ndarray, eps: float = 1e-8) -> Tuple[np.ndarray, float, float]:
    """
    Z-score normalize a 1-D signal: (x - mean) / (std + eps).
    Returns (normalized_signal, mean, std).
    """
    mean = float(np.mean(signal))
    std = float(np.std(signal))
    norm = (signal - mean) / (std + eps)
    return norm.astype(np.float32), mean, std


def denormalize_signal(normalized: Union[np.ndarray, torch.Tensor], mean: float, std: float) -> np.ndarray:
    """
    Reverse z-score normalization: x * std + mean.
    """
    if isinstance(normalized, torch.Tensor):
        normalized = normalized.detach().cpu().squeeze().numpy()
    return (normalized * std + mean).astype(np.float32)


def to_tensor(signal: Union[np.ndarray, list], dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """
    Convert 1-D numpy array or list to PyTorch 2-D tensor of shape (1, N).
    """
    arr = np.asarray(signal, dtype=np.float32)
    t = torch.from_numpy(arr).to(dtype=dtype)
    if t.ndim == 1:
        t = t.unsqueeze(0)
    return t


def parse_pulse_width_value(val: Any) -> Optional[float]:
    """
    Parse a pulse width specification (e.g. 56, '56ms', '56 ms', 0.056, '113ms', '28ms')
    and return duration in seconds (0.028, 0.056, or 0.113), or None if unparseable.
    """
    if val is None:
        return None
    if isinstance(val, (int, float)):
        v = float(val)
    else:
        import re
        s = str(val).strip().lower()
        if not s:
            return None
        m = re.search(r"([0-9]+(?:\.[0-9]+)?)", s)
        if not m:
            return None
        v = float(m.group(1))
        if "ms" in s and v < 1.0:
            v = v * 1e-3
            return v if v > 0 else None

    if v <= 0:
        return None
    # If specified in milliseconds (e.g. 28, 56, 113)
    if v >= 1.0:
        v = v * 1e-3

    # Snap cleanly if within 3ms of standard naval candidate pulse widths
    for std_pw in (28e-3, 56e-3, 113e-3):
        if abs(v - std_pw) <= 0.003:
            return std_pw
    return v


def _normalize_pri_key(name: str) -> str:
    """Normalize PRI identifier (e.g., 'PRI_01', 'pri 1', '1', '1.0' -> 'pri_1')."""
    import re
    s = os.path.basename(str(name).strip().rstrip("/\\")).lower()
    m = re.search(r"pri[_\-\s]*0*(\d+)", s)
    if m:
        return f"pri_{int(m.group(1))}"
    m_num = re.fullmatch(r"0*(\d+)(?:\.0+)?", s)
    if m_num:
        return f"pri_{int(m_num.group(1))}"
    return re.sub(r"[^a-z0-9]+", "_", s).strip("_")


def load_pulse_width_excel(excel_path: Optional[str]) -> Dict[str, float]:
    """
    Load a two-column Excel/CSV/TXT sheet mapping PRI folder names (col 1) to
    transmitted pulse widths (col 2), with a header row on top.
    Supports .xlsx, .xlsm, .xls, .csv, .tsv, .txt, and .json files.
    """
    mapping: Dict[str, float] = {}
    if not excel_path or not os.path.isfile(excel_path):
        return mapping

    ext = os.path.splitext(excel_path)[1].lower()
    rows: List[List[str]] = []

    try:
        if ext == ".json":
            import json
            with open(excel_path, "r", encoding="utf-8") as f:
                obj = json.load(f)
            if isinstance(obj, dict):
                for k, v in obj.items():
                    pw = parse_pulse_width_value(v)
                    if pw is not None:
                        mapping[str(k).strip().lower()] = pw
                        mapping[_normalize_pri_key(str(k))] = pw
            elif isinstance(obj, list):
                for item in obj:
                    if isinstance(item, dict):
                        pri_v = item.get("pri") or item.get("PRI") or item.get("pri_folder") or item.get("folder")
                        pw_v = item.get("pulse_width") or item.get("pw") or item.get("pulse_width_ms") or item.get("duration")
                        pw = parse_pulse_width_value(pw_v)
                        if pri_v is not None and pw is not None:
                            mapping[str(pri_v).strip().lower()] = pw
                            mapping[_normalize_pri_key(str(pri_v))] = pw
            return mapping

        elif ext in (".xlsx", ".xlsm"):
            import openpyxl
            wb = openpyxl.load_workbook(excel_path, data_only=True, read_only=True)
            try:
                for ws in wb.worksheets:
                    for row in ws.iter_rows(values_only=True):
                        if row and any(c is not None and str(c).strip() != "" for c in row):
                            rows.append(["" if c is None else str(c).strip() for c in row])
                    if rows:
                        break  # Read the primary active sheet with PRI->PW columns
            finally:
                wb.close()
        elif ext == ".xls":
            try:
                import pandas as pd
                df = pd.read_excel(excel_path, header=None)
                for _, r in df.iterrows():
                    vals = ["" if (v is None or (isinstance(v, float) and np.isnan(v))) else str(v).strip() for v in r.tolist()]
                    if any(vals):
                        rows.append(vals)
            except Exception as exc:
                logger.warning("Failed reading legacy .xls file '%s': %s", excel_path, exc)
                return mapping
        else:
            import csv
            with open(excel_path, "r", encoding="utf-8-sig", errors="replace") as f:
                sample = f.read(4096)
                f.seek(0)
                if "," in sample or "\t" in sample:
                    delim = "\t" if ("\t" in sample and "," not in sample) else ","
                    reader = csv.reader(f, delimiter=delim)
                    rows = [[c.strip() for c in r] for r in reader if r and any(c.strip() for c in r)]
                else:
                    for line in f:
                        cleaned = line.strip()
                        if not cleaned or cleaned.startswith("#"):
                            continue
                        parts = cleaned.replace(":", " ").replace("=", " ").split()
                        if parts:
                            rows.append(parts)
    except Exception as e:
        logger.warning("Failed parsing Pulse-Width Excel/table file '%s': %s", excel_path, e)
        return mapping

    if not rows:
        return mapping

    # Default for standard 2-column sheet: Col 0 = PRI Name, Col 1 = Pulse Width, Row 0 = Header
    pri_col = 0
    pw_col = 1 if len(rows[0]) > 1 else 0
    start_row = 0

    header_lower = [c.lower() for c in rows[0]]
    # Row 0 is treated as a header if column pw_col does not already parse as a valid pulse width
    # OR if any header token explicitly names a column.
    row0_pw_valid = (len(rows[0]) > pw_col) and (parse_pulse_width_value(rows[0][pw_col]) is not None)
    has_header_tokens = any(
        any(tok in h for tok in ("pri", "folder", "name", "pulse", "pw", "width", "dur", "ms"))
        for h in header_lower
    )

    if (not row0_pw_valid) or has_header_tokens:
        start_row = 1
        found_pri = False
        found_pw = False
        for idx, h in enumerate(header_lower):
            if not found_pri and (h == "id" or h.endswith("_id") or any(tok in h for tok in ("pri", "folder", "name"))):
                pri_col = idx
                found_pri = True
            elif not found_pw and any(tok in h for tok in ("pw", "pulse", "width", "dur")):
                pw_col = idx
                found_pw = True
        # Ensure pri_col and pw_col never collide on a 2-column sheet
        if pri_col == pw_col and len(rows[0]) >= 2:
            pri_col, pw_col = 0, 1

    loaded_entries = 0
    for row in rows[start_row:]:
        if len(row) <= max(pri_col, pw_col):
            continue
        pri_raw = row[pri_col].strip()
        pw = parse_pulse_width_value(row[pw_col])
        if pri_raw and pw is not None:
            mapping[pri_raw.lower()] = pw
            mapping[_normalize_pri_key(pri_raw)] = pw
            loaded_entries += 1

    if mapping:
        logger.info("Loaded Pulse-Width mappings for %d PRIs from %s", loaded_entries, excel_path)
    return mapping


def load_nvram_pulse_widths(nvram_path: Optional[str]) -> Dict[str, float]:
    """Backward-compatible alias for load_pulse_width_excel."""
    return load_pulse_width_excel(nvram_path)


def lookup_nvram_pulse_width(nvram_map: Optional[Dict[str, float]], pri_name: str) -> Optional[float]:
    """Look up Excel/NVRAM pulse width for a PRI folder or path."""
    if not nvram_map or not pri_name:
        return None
    raw_lower = pri_name.strip().lower()
    if raw_lower in nvram_map:
        return nvram_map[raw_lower]
    leaf = os.path.basename(pri_name.strip().rstrip("/\\")).lower()
    if leaf in nvram_map:
        return nvram_map[leaf]
    norm_key = _normalize_pri_key(pri_name)
    if norm_key in nvram_map:
        return nvram_map[norm_key]
    return None


def auto_discover_pulse_width_excel(search_root: str) -> Optional[str]:
    """
    Auto-discover a user-supplied two-column Excel/CSV pulse-width sheet inside search_root
    or its parent folder, ignoring generated output workbooks.
    """
    if not search_root or not os.path.exists(search_root):
        return None
    abs_root = os.path.abspath(search_root)
    base_dir = abs_root if os.path.isdir(abs_root) else os.path.dirname(abs_root)
    search_dirs = [base_dir, os.path.dirname(base_dir)]

    excluded_prefixes = (
        "pri_correlation_analysis",
        "pri_correlation_all_channels",
        "pri_correlation_folder_summary",
    )
    preferred_tokens = ("nvram", "pulse", "pw", "width", "pri_list", "metadata")
    exts = (".xlsx", ".xlsm", ".xls", ".csv")

    preferred_cands: List[str] = []
    fallback_cands: List[str] = []

    for d in search_dirs:
        if not d or not os.path.isdir(d):
            continue
        try:
            for fname in sorted(os.listdir(d)):
                low = fname.lower()
                if not low.endswith(exts) or low.startswith("~$"):
                    continue
                if any(low.startswith(pref) for pref in excluded_prefixes):
                    continue
                full_p = os.path.join(d, fname)
                if not os.path.isfile(full_p):
                    continue
                if any(tok in low for tok in preferred_tokens):
                    preferred_cands.append(full_p)
                elif low.endswith((".xlsx", ".xlsm", ".xls")):
                    fallback_cands.append(full_p)
        except OSError:
            continue

    for cand in preferred_cands + fallback_cands:
        if load_pulse_width_excel(cand):
            return cand
    return None


def resolve_pri_pulse_width_consensus(
    det_records: Sequence[Dict[str, Any]],
    candidate_pws: Sequence[float] = (28e-3, 56e-3, 113e-3),
) -> Optional[float]:
    """
    Determine the unified transmitted pulse width across all signal channels in a PRI folder.
    Since all channels recorded during the same PRI share one transmitted pulse width,
    pooling matched-filter power ratios and PAPRs across the folder eliminates single-channel errors.
    """
    sig_recs = [r for r in det_records if r.get("has_signal", False) and r.get("pw_results")]
    if not sig_recs:
        return None

    # Gather median power & PAPR ratios across all active channels in the PRI
    agg_pk = {pw: [] for pw in candidate_pws}
    agg_papr = {pw: [] for pw in candidate_pws}
    votes = {pw: 0 for pw in candidate_pws}

    for r in sig_recs:
        bpw = r.get("best_candidate_pw")
        if bpw in votes:
            votes[bpw] += 1
        pwr = r["pw_results"]
        for pw in candidate_pws:
            if pw in pwr:
                agg_pk[pw].append(float(pwr[pw]["peak_power"]))
                agg_papr[pw].append(float(pwr[pw]["papr"]))

    med_pk = {pw: float(np.median(vals)) if vals else 0.0 for pw, vals in agg_pk.items()}
    med_papr = {pw: float(np.median(vals)) if vals else 1.0 for pw, vals in agg_papr.items()}

    pk56 = med_pk.get(56e-3, 0.0)
    pk28 = med_pk.get(28e-3, 0.0)
    pk113 = med_pk.get(113e-3, 0.0)
    papr56 = med_papr.get(56e-3, 1.0)
    papr28 = med_papr.get(28e-3, 1.0)
    papr113 = med_papr.get(113e-3, 1.0)

    # Global PRI physics ratio decision
    if 113e-3 in candidate_pws and ((pk113 > 3.5 * pk56 and papr113 > 1.2 * papr56) or (pk113 > 5.0 * pk56)):
        return 113e-3
    if 28e-3 in candidate_pws and ((pk28 > 1.5 * pk56 and papr28 > 1.3 * papr56) or (pk28 > 2.2 * pk56)):
        return 28e-3
    if 56e-3 in candidate_pws:
        return 56e-3

    return max(votes, key=lambda k: votes[k])

