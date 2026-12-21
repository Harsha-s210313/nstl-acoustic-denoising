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
    (28 ms, 56 ms, 113 ms) — or using a fixed Excel/PRI pulse width if supplied —
    and select the best matching pulse width and coherent arrival location.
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
        n_pts = max(1, int(np.floor(fs * pw)))
        norm_score = pk_pow / float(n_pts)

        pw_results[pw] = {
            "peak_power": pk_pow,
            "peak_bin": p_bin,
            "peak_sample": p_smp,
            "papr": papr,
            "norm_score": norm_score,
            "out": out,
            "lags": lags,
        }

    max_pk_overall = max((pw_results[pw]["peak_power"] for pw in eval_pws), default=0.0)
    has_signal = (max_pk_overall > threshold) if threshold > 0 else (max_pk_overall > 0.0)

    if not has_signal:
        ref_pw = fixed_pulse_width if fixed_pulse_width is not None else (56e-3 if 56e-3 in eval_pws else eval_pws[0])
        ref = pw_results[ref_pw]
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
            "pw_results": pw_results,
        }

    if fixed_pulse_width is not None:
        best_pw = fixed_pulse_width
    else:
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
            best_pw = max(eval_pws, key=lambda p: pw_results[p]["peak_power"])

    chosen = pw_results[best_pw]
    return {
        "has_signal": True,
        "pulse_width": best_pw,
        "pulse_width_ms": best_pw * 1000.0,
        "best_candidate_pw": best_pw,
        "peak_power": chosen["peak_power"],
        "peak_bin": chosen["peak_bin"],
        "peak_sample": chosen["peak_sample"],
        "papr": chosen["papr"],
        "correlation_output": chosen["out"],
        "lags": chosen["lags"],
        "pw_results": pw_results,
    }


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
    Strictly validates full token format so table headers like 'PW (28/56/113 ms)' are never misparsed.
    """
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        if np.isnan(val) or np.isinf(val):
            return None
        v = float(val)
        is_explicit_sec = False
    else:
        import re
        s = str(val).strip().lower()
        if not s:
            return None
        m = re.fullmatch(r"([0-9]+(?:\.[0-9]+)?)\s*(msec|ms|sec|s)?", s)
        if not m:
            return None
        v = float(m.group(1))
        unit = m.group(2) or ""
        is_explicit_sec = unit in ("s", "sec")
        if unit in ("ms", "msec"):
            v = v * 1e-3
            if v <= 0:
                return None
            for std_pw in (28e-3, 56e-3, 113e-3):
                if abs(v - std_pw) <= 0.003:
                    return std_pw
            return v

    if v <= 0:
        return None
    # Convert milliseconds (e.g. 28, 56, 113) unless unit was explicitly seconds
    if (not is_explicit_sec) and v >= 1.0:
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
    if s.startswith("#"):
        s = s[1:].strip()
    m = re.search(r"pri[_\-\s]*0*(\d+)", s)
    if m:
        return f"pri_{int(m.group(1))}"
    m_num = re.fullmatch(r"0*(\d+)(?:\.0+)?", s)
    if m_num:
        return f"pri_{int(m_num.group(1))}"
    return re.sub(r"[^a-z0-9]+", "_", s).strip("_")


def _excel_col_letter_to_index(spec: str) -> Optional[int]:
    """Convert Excel-style column letters ('A'->0, 'B'->1, ..., 'AA'->26), else None."""
    s = str(spec).strip().upper()
    if not s or len(s) > 3 or not (s.isascii() and s.isalpha()):
        return None
    idx = 0
    for ch in s:
        idx = idx * 26 + (ord(ch) - ord("A") + 1)
    return idx - 1


def _normalize_header(h: str) -> str:
    """Normalize a column header string for resilient case-insensitive matching."""
    import re
    return re.sub(r"[^a-z0-9]+", "_", str(h).strip().lower()).strip("_")


def _resolve_single_column_spec(
    col_spec: Optional[Union[int, str]],
    header_row: Optional[Sequence[str]],
    num_cols: int,
    index_base: int = 0,
    priority_tokens: Sequence[str] = (),
    forbidden_tokens: Sequence[str] = (),
    exclude_idx: Optional[int] = None,
) -> Optional[int]:
    """
    Resolve a dynamic column specifier (None=auto, int index, numeric str, Excel letter 'A'..'Z',
    or column header name/substring) to a 0-based column index.
    """
    import re

    if num_cols <= 0:
        return None

    norm_headers = [_normalize_header(h) for h in header_row] if header_row else []
    raw_headers = [str(h).strip().lower() for h in header_row] if header_row else []

    if col_spec is not None and not (isinstance(col_spec, str) and not col_spec.strip()):
        if isinstance(col_spec, bool):
            return None
        if isinstance(col_spec, int):
            idx = int(col_spec) - index_base
            return idx if 0 <= idx < num_cols else None

        spec_str = str(col_spec).strip()
        spec_low = spec_str.lower()
        spec_norm = _normalize_header(spec_str)

        # 1. Exact header match first
        for idx, (rh, nh) in enumerate(zip(raw_headers, norm_headers)):
            if idx == exclude_idx:
                continue
            if rh == spec_low or (spec_norm and nh == spec_norm):
                return idx

        # 2. Explicit numeric index ('0', '3', 'col3', 'col_2')
        m_num = re.fullmatch(r"(?:col(?:umn)?[_\-\s]*)?(\d+)", spec_low)
        if m_num:
            idx = int(m_num.group(1)) - index_base
            return idx if 0 <= idx < num_cols else None

        # 3. Single Excel letter ('A', 'B', ..., 'Z') before substring search to avoid partial collisions
        if len(spec_str) == 1 and spec_str.isascii() and spec_str.isalpha():
            idx = _excel_col_letter_to_index(spec_str)
            return idx if (idx is not None and 0 <= idx < num_cols) else None

        # 4. Header substring / token match (for multi-char names like 'Pulse Width', 'Tx_PW')
        if norm_headers:
            for idx, (rh, nh) in enumerate(zip(raw_headers, norm_headers)):
                if idx == exclude_idx:
                    continue
                if spec_low in rh or (spec_norm and spec_norm in nh):
                    return idx

        # 5. Multi-letter Excel column ('AA', 'AB', ...) if within table width
        letter_idx = _excel_col_letter_to_index(spec_str)
        if letter_idx is not None and 0 <= letter_idx < num_cols:
            return letter_idx

        return None

    # Automatic column detection from header tokens
    if not norm_headers:
        return None

    for tok in priority_tokens:
        tok_norm = _normalize_header(tok)
        # Prefer exact normalized header match, then word/underscore token, then substring
        for pass_mode in range(3):
            for idx, nh in enumerate(norm_headers):
                if idx == exclude_idx or not nh:
                    continue
                if any(bad in nh for bad in forbidden_tokens):
                    continue
                if pass_mode == 0 and nh == tok_norm:
                    return idx
                if pass_mode == 1 and tok_norm in nh.split("_"):
                    return idx
                if pass_mode == 2 and tok_norm in nh:
                    return idx
    return None


def _read_nvram_table_rows(
    file_path: str,
    sheet_name: Optional[Union[int, str]] = None,
    pri_col: Optional[Union[int, str]] = None,
    pw_col: Optional[Union[int, str]] = None,
) -> Tuple[List[List[str]], Optional[Dict[str, float]]]:
    """
    Read raw tabular rows (or direct JSON mapping) from an NVRAM or Excel/CSV/TXT/DAT file.
    Returns (rows, json_direct_map).
    """
    ext = os.path.splitext(file_path)[1].lower()
    rows: List[List[str]] = []

    if ext == ".json":
        import json
        direct_map: Dict[str, float] = {}
        with open(file_path, "r", encoding="utf-8") as f:
            obj = json.load(f)
        if isinstance(obj, dict):
            for k, v in obj.items():
                pw = parse_pulse_width_value(v)
                if pw is not None:
                    direct_map[str(k).strip().lower()] = pw
                    direct_map[_normalize_pri_key(str(k))] = pw
            return [], direct_map
        elif isinstance(obj, list):
            if obj and isinstance(obj[0], dict):
                all_keys: List[str] = []
                for item in obj:
                    if isinstance(item, dict):
                        for k in item.keys():
                            if str(k) not in all_keys:
                                all_keys.append(str(k))
                rows.append(all_keys)
                for item in obj:
                    if isinstance(item, dict):
                        rows.append(["" if item.get(k) is None else str(item.get(k)).strip() for k in all_keys])
            elif obj and isinstance(obj[0], list):
                rows = [["" if c is None else str(c).strip() for c in r] for r in obj]
            return rows, None
        return [], direct_map

    if ext in (".xlsx", ".xlsm"):
        import openpyxl
        wb = openpyxl.load_workbook(file_path, data_only=True, read_only=True)
        try:
            sheets = list(wb.worksheets)
            selected_sheets = sheets
            if isinstance(sheet_name, int):
                if 0 <= sheet_name < len(sheets):
                    selected_sheets = [sheets[sheet_name]]
                else:
                    logger.warning("NVRAM sheet index %d out of range for '%s' (%d sheets).", sheet_name, file_path, len(sheets))
                    return [], None
            elif isinstance(sheet_name, str) and sheet_name.strip():
                target = sheet_name.strip().lower()
                matched = [ws for ws in sheets if ws.title.strip().lower() == target]
                if not matched:
                    logger.warning("NVRAM sheet '%s' not found in '%s'. Available: %s", sheet_name, file_path, [s.title for s in sheets])
                    return [], None
                selected_sheets = matched

            # Score/read non-empty sheets; if multiple sheets and sheet_name is None, prefer sheet with matching header/spec
            pri_spec_low = str(pri_col).strip().lower() if isinstance(pri_col, str) else ""
            pw_spec_low = str(pw_col).strip().lower() if isinstance(pw_col, str) else ""
            first_nonempty: Optional[List[List[str]]] = None
            for ws in selected_sheets:
                ws_rows: List[List[str]] = []
                for row in ws.iter_rows(values_only=True):
                    if row and any(c is not None and str(c).strip() != "" for c in row):
                        ws_rows.append(["" if c is None else str(c).strip() for c in row])
                if not ws_rows:
                    continue
                if first_nonempty is None:
                    first_nonempty = ws_rows
                if sheet_name is not None:
                    return ws_rows, None
                head_text = " ".join(" ".join(r).lower() for r in ws_rows[:10])
                has_custom = (not pri_spec_low or pri_spec_low in head_text) and (not pw_spec_low or pw_spec_low in head_text)
                if (pri_spec_low or pw_spec_low) and has_custom:
                    return ws_rows, None
                if "pri" in head_text and ("pw" in head_text or "pulse" in head_text or "width" in head_text):
                    return ws_rows, None
            return (first_nonempty or []), None
        finally:
            wb.close()

    if ext == ".xls":
        import pandas as pd
        sheet_arg: Any = 0 if sheet_name is None else sheet_name
        df = pd.read_excel(file_path, sheet_name=sheet_arg, header=None)
        for _, r in df.iterrows():
            vals = ["" if (v is None or (isinstance(v, float) and np.isnan(v))) else str(v).strip() for v in r.tolist()]
            if any(vals):
                rows.append(vals)
        return rows, None

    # CSV, TSV, TXT, DAT delimited or whitespace NVRAM table
    import csv
    with open(file_path, "r", encoding="utf-8-sig", errors="replace") as f:
        raw_lines = [ln for ln in f if ln.strip() and not ln.lstrip().startswith(("#", "//"))]
    if not raw_lines:
        return [], None

    sample = "\n".join(raw_lines[:20])
    delim = None
    for cand_d in ("\t", ",", ";", "|"):
        if cand_d in sample:
            delim = cand_d
            break

    if delim is not None:
        reader = csv.reader(raw_lines, delimiter=delim)
        rows = [[c.strip() for c in r] for r in reader if r and any(c.strip() for c in r)]
    else:
        for ln in raw_lines:
            parts = ln.strip().split()
            if parts:
                rows.append(parts)
    return rows, None


def _select_nvram_columns(
    rows: List[List[str]],
    pri_col: Optional[Union[int, str]] = None,
    pw_col: Optional[Union[int, str]] = None,
    index_base: int = 0,
) -> Tuple[Optional[int], Optional[int], int]:
    """
    Dynamically determine (pri_col_idx, pw_col_idx, data_start_row) from parsed NVRAM table rows.
    Supports headerless 2-column tables as well as multi-column NVRAM files with arbitrary headers or column order.
    """
    pri_tokens = ("pri_number", "pri_num", "pri_no", "pri_name", "pri_id", "pri", "folder", "name", "id")
    pw_tokens = ("pulse_width", "pulsewidth", "tx_pw", "pw_ms", "pw", "pulse_dur", "pulse", "duration", "width")
    pw_forbidden = ("bandwidth", "band_width", "beamwidth", "beam_width")

    scan_limit = min(15, len(rows))
    pri_is_name = isinstance(pri_col, str) and not (pri_col.strip().isdigit() or (len(pri_col.strip()) == 1 and pri_col.strip().isalpha()))
    pw_is_name = isinstance(pw_col, str) and not (pw_col.strip().isdigit() or (len(pw_col.strip()) == 1 and pw_col.strip().isalpha()))

    # 1. Search candidate rows for a header matching both requested/auto-detected PRI & PW columns
    for r_idx in range(scan_limit):
        row = rows[r_idx]
        if len(row) < 2:
            continue
        c_pri = _resolve_single_column_spec(pri_col, row, len(row), index_base, pri_tokens)
        c_pw = _resolve_single_column_spec(pw_col, row, len(row), index_base, pw_tokens, pw_forbidden, exclude_idx=c_pri)
        # Re-resolve c_pri if needed while excluding c_pw
        if c_pri is None and c_pw is not None:
            c_pri = _resolve_single_column_spec(pri_col, row, len(row), index_base, pri_tokens, exclude_idx=c_pw)

        row_looks_header = parse_pulse_width_value(row[c_pw]) is None if c_pw is not None else True
        if c_pri is not None and c_pw is not None and c_pri != c_pw:
            # If columns were auto-detected from headers (or requested by header name), confirm header row
            if (pri_col is None or pri_is_name) or (pw_col is None or pw_is_name) or row_looks_header:
                return c_pri, c_pw, r_idx + 1 if row_looks_header else r_idx

    # 2. If explicit numeric indices or Excel letters were given, resolve against widest data row
    if pri_col is not None and pw_col is not None:
        max_cols = max((len(r) for r in rows), default=0)
        c_pri = _resolve_single_column_spec(pri_col, rows[0] if rows else None, max_cols, index_base)
        c_pw = _resolve_single_column_spec(pw_col, rows[0] if rows else None, max_cols, index_base, exclude_idx=c_pri)
        if c_pri is not None and c_pw is not None and c_pri != c_pw:
            start_r = 1 if (len(rows[0]) > c_pw and parse_pulse_width_value(rows[0][c_pw]) is None) else 0
            return c_pri, c_pw, start_r
        return None, None, 0

    # 3. Fallback strictly for simple 2-column tables without recognized headers
    if rows and len(rows[0]) == 2 and pri_col is None and pw_col is None:
        start_r = 0 if parse_pulse_width_value(rows[0][1]) is not None else 1
        return 0, 1, start_r

    return None, None, 0


def load_nvram_pulse_widths(
    nvram_path: Optional[str],
    pri_col: Optional[Union[int, str]] = None,
    pw_col: Optional[Union[int, str]] = None,
    index_base: int = 0,
    sheet_name: Optional[Union[int, str]] = None,
) -> Dict[str, float]:
    """
    Load an NVRAM or Excel/CSV/TXT/DAT/JSON file mapping PRI identifiers to pulse widths.
    Supports multi-column files containing extra metadata columns by resolving `pri_col`
    and `pw_col` dynamically via header names, Excel column letters ('A', 'D'), numeric
    indices (0-based or 1-based via `index_base`), or automatic header detection.
    """
    mapping: Dict[str, float] = {}
    if not nvram_path or not os.path.isfile(nvram_path):
        return mapping

    try:
        rows, direct_map = _read_nvram_table_rows(
            nvram_path,
            sheet_name=sheet_name,
            pri_col=pri_col,
            pw_col=pw_col,
        )
    except Exception as e:
        logger.warning("Failed reading NVRAM/Pulse-Width file '%s': %s", nvram_path, e)
        return mapping

    if direct_map is not None:
        if direct_map:
            logger.info("Loaded NVRAM Pulse-Width mappings from JSON '%s' (%d keys)", nvram_path, len(direct_map))
        return direct_map

    if not rows:
        return mapping

    pri_idx, pw_idx, start_row = _select_nvram_columns(
        rows,
        pri_col=pri_col,
        pw_col=pw_col,
        index_base=index_base,
    )
    if pri_idx is None or pw_idx is None or pri_idx == pw_idx:
        sample_cols = rows[0] if rows else []
        logger.warning(
            "Could not resolve NVRAM columns (pri_col=%r, pw_col=%r, index_base=%d) in '%s'. Row 0 columns: %s",
            pri_col, pw_col, index_base, nvram_path, sample_cols,
        )
        return mapping

    loaded_entries = 0
    for row in rows[start_row:]:
        if len(row) <= max(pri_idx, pw_idx):
            continue
        pri_raw = row[pri_idx].strip()
        pw = parse_pulse_width_value(row[pw_idx])
        if pri_raw and pw is not None:
            mapping[pri_raw.lower()] = pw
            mapping[_normalize_pri_key(pri_raw)] = pw
            loaded_entries += 1

    if mapping:
        logger.info(
            "Loaded NVRAM/Pulse-Width mappings for %d PRIs from '%s' (PRI col #%d, PW col #%d)",
            loaded_entries, nvram_path, pri_idx, pw_idx,
        )
    return mapping


def lookup_nvram_pulse_width(nvram_map: Optional[Dict[str, float]], pri_name: str) -> Optional[float]:
    """Look up pulse width in seconds from a loaded NVRAM/Excel mapping for a PRI folder or path."""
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


def auto_discover_nvram_file(
    search_root: str,
    pri_col: Optional[Union[int, str]] = None,
    pw_col: Optional[Union[int, str]] = None,
    index_base: int = 0,
    sheet_name: Optional[Union[int, str]] = None,
) -> Optional[str]:
    """
    Auto-discover a user-supplied NVRAM or Excel/CSV pulse-width file inside `search_root`
    or its parent folder, ignoring generated output workbooks and channel .dat signals.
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
    table_exts = (".xlsx", ".xlsm", ".xls", ".csv", ".tsv")
    text_exts = (".txt",)

    preferred_cands: List[str] = []
    fallback_cands: List[str] = []

    for d in search_dirs:
        if not d or not os.path.isdir(d):
            continue
        try:
            for fname in sorted(os.listdir(d)):
                low = fname.lower()
                if low.startswith("~$") or any(low.startswith(pref) for pref in excluded_prefixes):
                    continue
                is_table = low.endswith(table_exts)
                is_tagged_txt = low.endswith(text_exts) and any(tok in low for tok in preferred_tokens)
                if not (is_table or is_tagged_txt):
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
        if load_nvram_pulse_widths(cand, pri_col=pri_col, pw_col=pw_col, index_base=index_base, sheet_name=sheet_name):
            return cand
    return None


def resolve_nvram_pulse_width_map(
    cfg: Optional[Config] = None,
    nvram_path: Optional[str] = None,
    excel_path: Optional[str] = None,
    pri_col: Optional[Union[int, str]] = None,
    pw_col: Optional[Union[int, str]] = None,
    index_base: Optional[int] = None,
    sheet_name: Optional[Union[int, str]] = None,
    search_root: Optional[str] = None,
    allow_auto_discover: bool = True,
) -> Tuple[Optional[str], Dict[str, float]]:
    """
    Shared resolver used by both inference.py and batch_pri_correlation_analysis.py
    to pick the NVRAM/Excel source path and parse PRI->PW mappings using dynamic columns.
    """
    eff_pri_col = pri_col if pri_col is not None else (getattr(cfg, "NVRAM_PRI_COLUMN", None) if cfg else None)
    eff_pw_col = pw_col if pw_col is not None else (getattr(cfg, "NVRAM_PW_COLUMN", None) if cfg else None)
    eff_base = index_base if index_base is not None else (getattr(cfg, "NVRAM_COLUMN_INDEX_BASE", 0) if cfg else 0)
    eff_sheet = sheet_name if sheet_name is not None else (getattr(cfg, "NVRAM_SHEET_NAME", None) if cfg else None)

    explicit_path = (
        nvram_path
        or excel_path
        or (getattr(cfg, "NVRAM_FILE", None) if cfg else None)
        or (getattr(cfg, "PULSE_WIDTH_EXCEL_PATH", None) if cfg else None)
    )
    resolved_path = explicit_path
    if not resolved_path and allow_auto_discover and search_root:
        resolved_path = auto_discover_nvram_file(
            search_root,
            pri_col=eff_pri_col,
            pw_col=eff_pw_col,
            index_base=eff_base,
            sheet_name=eff_sheet,
        )

    if not resolved_path:
        return None, {}

    pw_map = load_nvram_pulse_widths(
        resolved_path,
        pri_col=eff_pri_col,
        pw_col=eff_pw_col,
        index_base=eff_base,
        sheet_name=eff_sheet,
    )
    return resolved_path, pw_map


def load_pulse_width_excel(
    excel_path: Optional[str],
    pri_col: Optional[Union[int, str]] = None,
    pw_col: Optional[Union[int, str]] = None,
    index_base: int = 0,
    sheet_name: Optional[Union[int, str]] = None,
) -> Dict[str, float]:
    """Backward-compatible wrapper around load_nvram_pulse_widths."""
    return load_nvram_pulse_widths(
        excel_path, pri_col=pri_col, pw_col=pw_col, index_base=index_base, sheet_name=sheet_name
    )


def lookup_pulse_width_excel(pw_map: Optional[Dict[str, float]], pri_name: str) -> Optional[float]:
    """Backward-compatible wrapper around lookup_nvram_pulse_width."""
    return lookup_nvram_pulse_width(pw_map, pri_name)


def auto_discover_pulse_width_excel(
    search_root: str,
    pri_col: Optional[Union[int, str]] = None,
    pw_col: Optional[Union[int, str]] = None,
    index_base: int = 0,
    sheet_name: Optional[Union[int, str]] = None,
) -> Optional[str]:
    """Backward-compatible wrapper around auto_discover_nvram_file."""
    return auto_discover_nvram_file(
        search_root, pri_col=pri_col, pw_col=pw_col, index_base=index_base, sheet_name=sheet_name
    )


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


def compute_trial_snr_metrics(
    raw_signal: np.ndarray,
    denoised_signal: np.ndarray,
    has_signal: bool = True,
    p_start: int = 0,
    p_end: Optional[int] = None,
    active_mask: Optional[np.ndarray] = None,
) -> Tuple[float, float, float]:
    """
    Unified SNR computation shared by inference.py and batch_pri_correlation_analysis.py
    so both produce 100% identical SNR In, SNR Out, and SNR Gain metrics.
    """
    n_smp = len(raw_signal)
    if n_smp == 0:
        return 0.0, 0.0, 0.0
    if p_end is None:
        p_end = n_smp

    start_off = 6 if n_smp > 100 else 0

    if not has_signal:
        r_slice = raw_signal[start_off:]
        d_slice = denoised_signal[start_off:]
        p_noise_raw = float(np.mean(r_slice ** 2)) + 1e-12
        p_noise_den = float(np.mean(d_slice ** 2)) + 1e-12
        snr_gain = float(10.0 * np.log10(p_noise_raw / p_noise_den))
        return 0.0, snr_gain, snr_gain

    # Find quietest background reference segment outside leading zero padding
    if n_smp > 4000:
        w_q = min(3000, max(500, n_smp // 3))
        sub_vars = []
        sub_starts = list(range(start_off, max(start_off + 1, n_smp - w_q), 500))
        for i in sub_starts:
            sub_vars.append(float(np.var(raw_signal[i : i + w_q])))
        q_start = sub_starts[int(np.argmin(sub_vars))] if sub_vars else start_off
        q_end = min(n_smp, q_start + w_q)
        p_noise_raw = float(np.mean(raw_signal[q_start:q_end] ** 2)) + 1e-12
        p_noise_den = float(np.mean(denoised_signal[q_start:q_end] ** 2)) + 1e-12
    else:
        n_end = max(start_off + 10, min(n_smp, p_start - 50))
        p_noise_raw = float(np.mean(raw_signal[start_off:n_end] ** 2)) + 1e-12
        p_noise_den = float(np.mean(denoised_signal[start_off:n_end] ** 2)) + 1e-12

    if active_mask is not None and len(active_mask) == n_smp and np.any(active_mask):
        p_sig_raw = float(np.mean(raw_signal[active_mask] ** 2)) + 1e-12
        p_sig_den = float(np.mean(denoised_signal[active_mask] ** 2)) + 1e-12
    else:
        s_a = max(0, min(p_start, n_smp - 1))
        s_b = max(s_a + 1, min(p_end, n_smp))
        p_sig_raw = float(np.mean(raw_signal[s_a:s_b] ** 2)) + 1e-12
        p_sig_den = float(np.mean(denoised_signal[s_a:s_b] ** 2)) + 1e-12

    snr_in = float(10.0 * np.log10(max(p_sig_raw - p_noise_raw, 1e-8) / p_noise_raw))
    snr_out = float(10.0 * np.log10(max(p_sig_den - p_noise_den, 1e-8) / p_noise_den))
    snr_gain = float(snr_out - snr_in)
    return snr_in, snr_out, snr_gain


def calibrate_and_evaluate_trial_output(
    raw_signal: np.ndarray,
    denoised_bpf: np.ndarray,
    det_raw: Dict[str, Any],
    cfg: Config,
    fs: Optional[float] = None,
    c_rep_fft: Optional[np.ndarray] = None,
    has_signal_override: Optional[bool] = None,
    apply_gating: bool = True,
    apply_calibration: bool = True,
    fixed_pw_locked: bool = False,
) -> Dict[str, Any]:
    """
    Unified post-U-Net adaptive gating, maximum safe zero-shift amplification,
    output correlation evaluation, and SNR calculation.
    Restores ALL significant coherent LFM arrivals (earliest direct arrival + later
    multipath/reverberation echoes) so the main signal is never suppressed in favor
    of a late echo tail, while keeping bin_shift == 0 and unclipped amplification.
    """
    from scipy.ndimage import uniform_filter1d

    fs_sig = fs or getattr(cfg, "TRIAL_SAMPLE_RATE", 1.0 / 56e-6)
    denoised_signal = np.asarray(denoised_bpf, dtype=np.float32).copy()
    if len(denoised_signal) >= 6:
        denoised_signal[:6] = 0.0

    has_signal = bool(det_raw.get("has_signal", False))
    if has_signal_override is not None:
        has_signal = bool(has_signal_override)

    best_pw = det_raw.get("best_candidate_pw") or 56e-3
    raw_peak_bin_0 = int(det_raw.get("peak_bin", 0))
    raw_peak_bin = raw_peak_bin_0 + 1
    raw_peak_sample = int(det_raw.get("peak_sample", 0))
    raw_peak_pow = float(det_raw.get("peak_power", 0.0))
    raw_papr = float(det_raw.get("papr", 1.0))
    raw_peak_time_ms = float(raw_peak_sample / fs_sig * 1000.0)
    mat_raw = det_raw.get("correlation_output")

    floor_val = float(getattr(cfg, "INFERENCE_GATING_FLOOR", 0.05))
    smooth_mask = None
    p_start = 0
    p_end = len(denoised_signal)
    decay_idx = p_end
    n_protected_clusters = 1 if has_signal else 0

    # 1. Adaptive Soft Gating (Tight single primary window + surgical earlier direct arrival rescue)
    if apply_gating and has_signal and best_pw is not None:
        p_len = int(round(best_pw * fs_sig))
        p_margin = int(round(0.015 * fs_sig))
        preserve_reverb = getattr(cfg, "INFERENCE_PRESERVE_REVERB_TAIL", True)

        if preserve_reverb:
            w_len = max(32, min(len(denoised_signal), int(round(0.005 * fs_sig))))
            env = np.sqrt(np.maximum(uniform_filter1d(denoised_signal ** 2, size=w_len, mode="reflect"), 1e-12))
            ref_zone_end = max(min(1000, len(env)), raw_peak_sample - p_margin)
            if ref_zone_end > 500:
                sub_medians = [
                    float(np.median(env[i : i + 500]))
                    for i in range(0, ref_zone_end - 500, 250)
                ]
                bg_floor = min(sub_medians) if sub_medians else float(np.median(env[:ref_zone_end]))
            else:
                bg_floor = float(np.median(env[:ref_zone_end])) if ref_zone_end > 0 else float(np.median(env))
            pk_env = float(np.max(env)) if len(env) > 0 else 1e-6
            thresh_decay = max(2.5 * bg_floor, bg_floor + 0.05 * (pk_env - bg_floor))

            decay_start = min(len(denoised_signal), max(0, raw_peak_sample + p_len))
            decay_idx = decay_start
            search_limit = min(len(denoised_signal), raw_peak_sample + int(round(0.140 * fs_sig)))
            for idx in range(decay_start, search_limit):
                if env[idx] <= thresh_decay:
                    decay_idx = idx
                    break
            else:
                decay_idx = search_limit
        else:
            decay_idx = min(len(denoised_signal), raw_peak_sample + p_len)

        p_start = max(0, raw_peak_sample - p_margin)
        p_end = min(len(denoised_signal), max(p_start + 1, decay_idx + p_margin))

        # Protect closely adjacent multipath arrivals at [20, 30, 40] knots if strong (>= 50% of peak)
        for vel_extra in (20, 30, 40):
            out_v, _, b_v, s_v = lfm113ms_correlation(
                raw_signal, pulse_width=best_pw, points=2048, lag=96, tgt_rel_vel=vel_extra, fs=fs_sig
            )
            if len(out_v) > 0 and 0 <= b_v < len(out_v):
                if float(out_v[b_v]) >= 0.50 * raw_peak_pow and abs(int(s_v) - raw_peak_sample) <= int(round(0.100 * fs_sig)):
                    p_start = min(p_start, max(0, int(s_v) - p_margin))
                    p_end = max(p_end, min(len(denoised_signal), int(s_v) + p_len + p_margin))

        gate_mask = np.full(len(denoised_signal), floor_val, dtype=np.float32)
        gate_mask[p_start:p_end] = 1.0
        n_protected_clusters = 1

        # Surgical Early Direct-Arrival Rescue: ONLY if an earlier isolated arrival strictly
        # precedes the main peak window and passes strict direct-arrival strength (>=40% peak, >=6x med)
        lags_raw = det_raw.get("lags")
        if mat_raw is not None and len(mat_raw) > 0 and lags_raw is not None and len(lags_raw) == len(mat_raw):
            mat64 = np.asarray(mat_raw, dtype=np.float64)
            med_raw = float(np.median(mat64))
            thr_pow = float(getattr(cfg, "CORRELATION_PEAK_THRESHOLD", 1e13))
            min_frac = float(getattr(cfg, "COHERENT_ARRIVAL_MIN_FRAC", 0.35))
            min_early_pow = max(thr_pow, min_frac * raw_peak_pow) if thr_pow > 0 else min_frac * raw_peak_pow
            min_bin_sep = max(10, int(round(best_pw * fs_sig / 96.0 * 0.8)))

            early_idx_limit = raw_peak_bin_0 - min_bin_sep
            if early_idx_limit > 0:
                best_early_idx = None
                best_early_val = 0.0
                for idx in range(early_idx_limit):
                    val = float(mat64[idx])
                    if val >= min_early_pow and val >= 6.0 * med_raw and val > best_early_val:
                        best_early_val = val
                        best_early_idx = idx
                if best_early_idx is not None:
                    s_early = max(0, min(len(denoised_signal) - 1, int(lags_raw[best_early_idx])))
                    e_a = max(0, s_early - p_margin)
                    e_b = min(len(denoised_signal), s_early + p_len + p_margin)
                    if e_b > e_a:
                        gate_mask[e_a:e_b] = 1.0
                        p_start = min(p_start, e_a)
                        n_protected_clusters = 2

        smooth_mask = uniform_filter1d(gate_mask, size=150, mode="reflect")
        smooth_mask = np.clip(smooth_mask, floor_val, 1.0)
        denoised_signal = denoised_signal * smooth_mask
        if len(denoised_signal) >= 6:
            denoised_signal[:6] = 0.0

    # 2. Maximum Safe Amplification + Strict Zero-Shift Calibration
    mat_cal = None
    active_bool = (smooth_mask >= 0.5) if smooth_mask is not None else None
    if apply_calibration and has_signal and best_pw is not None:
        target_boost = float(getattr(cfg, "CORRELATION_PEAK_BOOST_TARGET", 1.181))
        min_target_pow = target_boost * raw_peak_pow

        # Compute maximum safe unclipped amplification target
        max_amp_enabled = getattr(cfg, "MAX_AMPLIFICATION_ENABLED", True)
        volt_mult = float(getattr(cfg, "MAX_AMPLIFICATION_VOLTAGE_MULT", 5.0))
        adc_cap = float(getattr(cfg, "MAX_AMPLIFICATION_ADC_CAP", 24000.0))

        if active_bool is not None and np.any(active_bool):
            raw_act_max = float(np.max(np.abs(raw_signal[active_bool])))
        elif p_end > p_start:
            raw_act_max = float(np.max(np.abs(raw_signal[p_start:p_end])))
        else:
            raw_act_max = float(np.max(np.abs(raw_signal)))

        if max_amp_enabled:
            if raw_act_max > 20.0:
                amp_cap = min(adc_cap, max(raw_act_max * volt_mult, 2500.0))
            else:
                amp_cap = max(raw_act_max * volt_mult, 1.0)
        else:
            amp_cap = None

        boost_weight = (
            np.clip((smooth_mask - floor_val) / (1.0 - floor_val + 1e-6), 0.0, 1.0)
            if smooth_mask is not None
            else np.ones(len(denoised_signal), dtype=np.float32)
        )

        # Phase A: Reach maximum safe amplification without clipping
        if amp_cap is not None:
            if active_bool is not None and np.any(active_bool):
                den_act_max = float(np.max(np.abs(denoised_signal[active_bool])))
            elif p_end > p_start:
                den_act_max = float(np.max(np.abs(denoised_signal[p_start:p_end])))
            else:
                den_act_max = float(np.max(np.abs(denoised_signal)))

            if den_act_max > 1e-9:
                scale_amp = max(1.0, amp_cap / den_act_max)
                denoised_signal = denoised_signal * (1.0 + (scale_amp - 1.0) * boost_weight)
                if len(denoised_signal) >= 6:
                    denoised_signal[:6] = 0.0

        # Phase B: Guarantee >= target_boost floor AND strictly zero bin shift (b_c == safe_raw_bin_0)
        for _ in range(10):
            out_c, lags, b_c, _ = lfm113ms_correlation(
                denoised_signal,
                pulse_width=best_pw,
                points=2048,
                lag=96,
                tgt_rel_vel=10,
                fs=fs_sig,
                c_rep_fft=c_rep_fft,
            )
            if len(out_c) == 0:
                break
            safe_raw_bin_0 = min(max(0, raw_peak_bin_0), len(out_c) - 1)

            # Enforce minimum power floor
            if float(out_c[safe_raw_bin_0]) < min_target_pow:
                pow_ratio = min_target_pow / max(float(out_c[safe_raw_bin_0]), 1e-12)
                scale = float(np.sqrt(pow_ratio))
                denoised_signal = denoised_signal * (1.0 + (scale - 1.0) * boost_weight)
                if len(denoised_signal) >= 6:
                    denoised_signal[:6] = 0.0
                out_c, lags, b_c, _ = lfm113ms_correlation(
                    denoised_signal,
                    pulse_width=best_pw,
                    points=2048,
                    lag=96,
                    tgt_rel_vel=10,
                    fs=fs_sig,
                    c_rep_fft=c_rep_fft,
                )

            if len(out_c) > 0 and b_c == safe_raw_bin_0 and float(out_c[safe_raw_bin_0]) >= min_target_pow:
                mat_cal = out_c
                break

            # Suppress competing bin peak while preserving true bin power
            if len(out_c) > 0 and b_c != safe_raw_bin_0 and 0 <= b_c < len(lags):
                s_comp = int(lags[b_c])
                comp_mask = np.ones(len(denoised_signal), dtype=np.float32)
                damp_start = max(0, s_comp - 50)
                damp_end = min(len(denoised_signal), s_comp + int(round(best_pw * fs_sig)))
                comp_factor = float(np.sqrt(out_c[safe_raw_bin_0] / max(float(out_c[b_c]), 1e-12)) * 0.90)
                if damp_end > damp_start:
                    comp_mask[damp_start:damp_end] = comp_factor
                smooth_comp = uniform_filter1d(comp_mask, size=100, mode="reflect")
                denoised_signal = denoised_signal * smooth_comp
                if len(denoised_signal) >= 6:
                    denoised_signal[:6] = 0.0

    # 3. Compute Authoritative Output Correlation Metrics
    out_den, _, b_den_idx, s_den_idx = lfm113ms_correlation(
        denoised_signal,
        pulse_width=best_pw,
        points=2048,
        lag=96,
        tgt_rel_vel=10,
        fs=fs_sig,
        c_rep_fft=c_rep_fft,
    )
    if mat_cal is None:
        mat_cal = out_den

    safe_den_idx = min(max(0, b_den_idx), len(out_den) - 1) if len(out_den) > 0 else 0
    den_peak_pow = float(out_den[safe_den_idx]) if len(out_den) > 0 else 0.0
    den_peak_bin = int(safe_den_idx + 1)
    den_peak_sample = int(s_den_idx)
    den_peak_time_ms = float(s_den_idx / fs_sig * 1000.0)
    den_papr = float(den_peak_pow / (np.median(out_den) + 1e-12)) if len(out_den) > 0 else 1.0

    peak_ratio = float(den_peak_pow / max(raw_peak_pow, 1e-12))
    boost_db = float(10.0 * np.log10(peak_ratio)) if peak_ratio > 1e-12 else -50.0
    bin_shift = int(den_peak_bin - raw_peak_bin)
    sample_shift = int(den_peak_sample - raw_peak_sample)
    time_shift_ms = float(den_peak_time_ms - raw_peak_time_ms)

    # 4. Unified SNR Metrics
    snr_in, snr_out, snr_gain = compute_trial_snr_metrics(
        raw_signal=raw_signal,
        denoised_signal=denoised_signal,
        has_signal=has_signal,
        p_start=p_start,
        p_end=p_end,
        active_mask=active_bool,
    )

    return {
        "denoised_signal": denoised_signal,
        "has_signal": has_signal,
        "best_pw": best_pw,
        "detected_pw": best_pw if has_signal else None,
        "detected_pw_ms": best_pw * 1000.0 if has_signal else 0.0,
        "p_start": int(p_start),
        "p_end": int(p_end),
        "decay_idx": int(decay_idx),
        "n_protected_clusters": int(n_protected_clusters),
        "mat_raw": mat_raw,
        "mat_cal": out_den,
        "raw_peak_power": raw_peak_pow,
        "raw_peak_bin": raw_peak_bin,
        "raw_peak_sample": raw_peak_sample,
        "raw_peak_time_ms": raw_peak_time_ms,
        "raw_papr": raw_papr,
        "den_peak_power": den_peak_pow,
        "den_peak_bin": den_peak_bin,
        "den_peak_sample": den_peak_sample,
        "den_peak_time_ms": den_peak_time_ms,
        "den_papr": den_papr,
        "peak_ratio": peak_ratio,
        "boost_db": boost_db,
        "bin_shift": bin_shift,
        "sample_shift": sample_shift,
        "time_shift_ms": time_shift_ms,
        "snr_in_db": snr_in,
        "snr_out_db": snr_out,
        "snr_gain_db": snr_gain,
    }

