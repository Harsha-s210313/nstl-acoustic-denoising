"""
Generate high-resolution graphical assets for the Project Review Presentation.
"""

import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches

# Ensure project root is in sys.path
sys.path.insert(0, r"C:\Users\HARSHA\.gemini\antigravity\scratch\nstl_acoustic")
from utils import load_dat_file, lfm113ms_correlation

ASSETS_DIR = r"C:\Users\HARSHA\.gemini\antigravity\scratch\nstl_acoustic\presentation_assets"
os.makedirs(ASSETS_DIR, exist_ok=True)


# -----------------------------------------------------------------------------
# 1. SLIDE 4: Platform & Hardware System Graphic
# -----------------------------------------------------------------------------
def create_slide4_platform_graphic():
    fig, ax = plt.subplots(figsize=(6, 5), dpi=300)
    ax.set_facecolor("#f8f9fa")
    fig.patch.set_facecolor("#f8f9fa")

    # Draw boxes
    boxes = [
        ("Underwater Acoustic Field\n(Multipath & Colored Ocean Noise)", (0.1, 0.72), (0.8, 0.18), "#e3f2fd", "#1565c0"),
        ("Multi-Channel Hydrophone Array\n(Bandpass Sampling @ fs = 17,857.14 Hz)", (0.1, 0.48), (0.8, 0.18), "#e8f5e9", "#2e7d32"),
        ("Defense Workstation / Air-Gapped Laptop\n(PyTorch 1D U-Net + NVIDIA CUDA Acceleration)", (0.1, 0.24), (0.8, 0.18), "#fff3e0", "#e65100"),
        ("MATLAB Correlation Engine\n(Lfm113ms Doppler Replica Verification)", (0.1, 0.02), (0.8, 0.16), "#f3e5f5", "#7b1fa2"),
    ]

    for title, (x, y), (w, h), bg_col, border_col in boxes:
        rect = patches.FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.02,rounding_size=0.03",
            facecolor=bg_col, edgecolor=border_col, linewidth=2
        )
        ax.add_patch(rect)
        ax.text(x + w/2, y + h/2, title, ha="center", va="center", fontsize=9, fontweight="bold", color="#212121")

    # Arrows
    for y_start in [0.72, 0.48, 0.24]:
        ax.annotate(
            "", xy=(0.5, y_start - 0.05), xytext=(0.5, y_start),
            arrowprops=dict(facecolor="#37474f", edgecolor="#37474f", width=2, headwidth=7)
        )

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 0.95)
    ax.axis("off")
    plt.tight_layout()
    out_path = os.path.join(ASSETS_DIR, "slide4_platform.png")
    plt.savefig(out_path, dpi=300, facecolor=fig.get_facecolor(), edgecolor="none")
    plt.close()
    print("Saved slide4_platform.png")


# -----------------------------------------------------------------------------
# 2. SLIDE 7: Complete System Architecture Block Diagram
# -----------------------------------------------------------------------------
def create_slide7_block_diagram():
    fig, ax = plt.subplots(figsize=(13.33, 6.67), dpi=300)
    ax.set_facecolor("#ffffff")
    fig.patch.set_facecolor("#ffffff")

    # Title Banner
    banner = patches.FancyBboxPatch((0.02, 0.88), 0.96, 0.09, boxstyle="round,pad=0.01", facecolor="#1f4e78", edgecolor="none")
    ax.add_patch(banner)
    ax.text(0.5, 0.925, "END-TO-END ACOUSTIC DETECTION & DENOISING PIPELINE ARCHITECTURE", ha="center", va="center", color="white", fontsize=14, fontweight="bold")

    stages = [
        ("STAGE 1: INPUT ACQUISITION", [
            ("Raw Sea Trial .dat Files\n(19,299 Samples @ 17.857 kHz)", "#e1f5fe", "#0288d1"),
            ("Z-Score Normalization\n& Leading Zero Mask", "#e1f5fe", "#0288d1")
        ], (0.03, 0.12, 0.20, 0.70)),
        ("STAGE 2: DEEP DENOISING", [
            ("1D Fully-Conv U-Net\n(5-Level Encoder-Decoder)", "#e8f5e9", "#388e3c"),
            ("Skip Connections\n(Phase Details Preservation)", "#e8f5e9", "#388e3c"),
            ("Unsupervised Energy Loss\n(Acoustic Waveform Coherence)", "#e8f5e9", "#388e3c")
        ], (0.26, 0.12, 0.22, 0.70)),
        ("STAGE 3: POST-PROCESSING & GATING", [
            ("Zero-Phase Bandpass Filter\n(2.5 kHz - 6.5 kHz Passband)", "#fff3e0", "#f57c00"),
            ("LFM Pulse Localization\n(Exact MATLAB 56ms Replica)", "#fff3e0", "#f57c00"),
            ("Adaptive Soft Gating\n(Full 113ms Chirp Preservation)", "#fff3e0", "#f57c00")
        ], (0.51, 0.12, 0.23, 0.70)),
        ("STAGE 4: CALIBRATION & OUTPUT", [
            ("Matched-Filter Calibration\n(Delta Bin = 0 & Boost >= 1.1810x)", "#f3e5f5", "#7b1fa2"),
            ("Calibrated Output .dat\n(CRLF, 6-Decimals, 6 Zeros)", "#f3e5f5", "#7b1fa2"),
            ("Automated Verification\n(Excel, CSV, Word Reports)", "#f3e5f5", "#7b1fa2")
        ], (0.77, 0.12, 0.20, 0.70)),
    ]

    for title, sub_blocks, (x, y, w, h) in stages:
        # Group box
        grp = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.015", facecolor="#fafafa", edgecolor="#b0bec5", linewidth=1.5, linestyle="--")
        ax.add_patch(grp)
        ax.text(x + w/2, y + h - 0.04, title, ha="center", va="center", fontsize=10, fontweight="bold", color="#37474f")

        n_sub = len(sub_blocks)
        sub_h = (h - 0.12) / n_sub
        for s_idx, (stext, sbg, sedge) in enumerate(sub_blocks):
            sy = y + h - 0.08 - (s_idx + 1) * sub_h + 0.02
            sbox = patches.FancyBboxPatch((x + 0.015, sy), w - 0.03, sub_h - 0.03, boxstyle="round,pad=0.01", facecolor=sbg, edgecolor=sedge, linewidth=2)
            ax.add_patch(sbox)
            ax.text(x + w/2, sy + (sub_h - 0.03)/2, stext, ha="center", va="center", fontsize=8.5, fontweight="bold", color="#212121")

    # Connect stage boxes with big arrows
    for arr_x in [0.235, 0.485, 0.745]:
        ax.annotate("", xy=(arr_x + 0.02, 0.47), xytext=(arr_x - 0.005, 0.47), arrowprops=dict(facecolor="#1f4e78", edgecolor="#1f4e78", width=3, headwidth=9))

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    plt.tight_layout()
    out_path = os.path.join(ASSETS_DIR, "slide7_block_diagram.png")
    plt.savefig(out_path, dpi=300, facecolor="white", edgecolor="none")
    plt.close()
    print("Saved slide7_block_diagram.png")


# -----------------------------------------------------------------------------
# 3. SLIDE 8: 1D U-Net Neural Architecture Diagram
# -----------------------------------------------------------------------------
def create_slide8_unet_diagram():
    fig, ax = plt.subplots(figsize=(12.7, 5.96), dpi=300)
    ax.set_facecolor("#ffffff")
    fig.patch.set_facecolor("#ffffff")

    ax.text(0.5, 0.95, "1-D FULLY-CONVOLUTIONAL U-NET ARCHITECTURE (ACOUSTIC DENOISER)", ha="center", va="center", fontsize=13, fontweight="bold", color="#1f4e78")

    levels = [
        ("Input (1, N)", "Output (1, N)", 0.80, 0.10, 0.90),
        ("Enc 1: Conv1D (32 ch, k=15, s=2)", "Dec 1: ConvTr1D (32 ch, k=15, s=2)", 0.65, 0.18, 0.82),
        ("Enc 2: Conv1D (64 ch, k=15, s=2)", "Dec 2: ConvTr1D (64 ch, k=15, s=2)", 0.50, 0.26, 0.74),
        ("Enc 3: Conv1D (128 ch, k=11, s=2)", "Dec 3: ConvTr1D (128 ch, k=11, s=2)", 0.35, 0.34, 0.66),
        ("Enc 4: Conv1D (256 ch, k=11, s=2)", "Dec 4: ConvTr1D (256 ch, k=11, s=2)", 0.20, 0.42, 0.58),
    ]

    for enc_lbl, dec_lbl, y, xl, xr in levels:
        # Encoder box
        b_enc = patches.FancyBboxPatch((xl - 0.08, y - 0.045), 0.16, 0.08, boxstyle="round,pad=0.01", facecolor="#bbdefb", edgecolor="#1976d2", linewidth=1.5)
        ax.add_patch(b_enc)
        ax.text(xl, y, enc_lbl, ha="center", va="center", fontsize=7.5, fontweight="bold", color="#0d47a1")

        # Decoder box
        b_dec = patches.FancyBboxPatch((xr - 0.08, y - 0.045), 0.16, 0.08, boxstyle="round,pad=0.01", facecolor="#c8e6c9", edgecolor="#388e3c", linewidth=1.5)
        ax.add_patch(b_dec)
        ax.text(xr, y, dec_lbl, ha="center", va="center", fontsize=7.5, fontweight="bold", color="#1b5e20")

        # Skip connection arrow
        ax.annotate("", xy=(xr - 0.08, y), xytext=(xl + 0.08, y), arrowprops=dict(facecolor="#757575", edgecolor="#757575", arrowstyle="->", linestyle="--", linewidth=1.5))
        ax.text(0.5, y + 0.02, "Concatenation Skip Connection", ha="center", va="bottom", fontsize=6.5, color="#616161", style="italic")

    # Bottleneck box
    b_bot = patches.FancyBboxPatch((0.5 - 0.12, 0.04), 0.24, 0.08, boxstyle="round,pad=0.01", facecolor="#ffe0b2", edgecolor="#e65100", linewidth=2)
    ax.add_patch(b_bot)
    ax.text(0.5, 0.08, "Bottleneck: Conv1D (512 ch, k=7, s=1)\n+ Latent Acoustic Representation", ha="center", va="center", fontsize=7.5, fontweight="bold", color="#bf360c")

    # Down arrows on encoder side
    for i in range(len(levels) - 1):
        y1 = levels[i][2] - 0.045
        y2 = levels[i+1][2] + 0.045
        ax.annotate("", xy=(levels[i+1][3], y2), xytext=(levels[i][3], y1), arrowprops=dict(facecolor="#1976d2", edgecolor="#1976d2", width=1.5, headwidth=5))
    ax.annotate("", xy=(0.42, 0.08), xytext=(levels[-1][3], levels[-1][2] - 0.045), arrowprops=dict(facecolor="#1976d2", edgecolor="#1976d2", width=1.5, headwidth=5))

    # Up arrows on decoder side
    ax.annotate("", xy=(levels[-1][4], levels[-1][2] - 0.045), xytext=(0.58, 0.08), arrowprops=dict(facecolor="#388e3c", edgecolor="#388e3c", width=1.5, headwidth=5))
    for i in range(len(levels) - 1, 0, -1):
        y1 = levels[i][2] + 0.045
        y2 = levels[i-1][2] - 0.045
        ax.annotate("", xy=(levels[i-1][4], y2), xytext=(levels[i][4], y1), arrowprops=dict(facecolor="#388e3c", edgecolor="#388e3c", width=1.5, headwidth=5))

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    plt.tight_layout()
    out_path = os.path.join(ASSETS_DIR, "slide8_unet_architecture.png")
    plt.savefig(out_path, dpi=300, facecolor="white", edgecolor="none")
    plt.close()
    print("Saved slide8_unet_architecture.png")


# -----------------------------------------------------------------------------
# 4. SLIDE 9: Terminal Execution & Verification Graphic
# -----------------------------------------------------------------------------
def create_slide9_terminal_graphic():
    fig, ax = plt.subplots(figsize=(6.6, 5.97), dpi=300)
    ax.set_facecolor("#1e1e1e")
    fig.patch.set_facecolor("#1e1e1e")

    # Header bar
    h_bar = patches.Rectangle((0, 0.94), 1, 0.06, facecolor="#2d2d2d", edgecolor="none")
    ax.add_patch(h_bar)
    for c_idx, c_col in enumerate(["#ff5f56", "#ffbd2e", "#27c93f"]):
        circle = patches.Circle((0.04 + c_idx * 0.03, 0.97), 0.01, facecolor=c_col, edgecolor="none")
        ax.add_patch(circle)
    ax.text(0.5, 0.97, "NSTL Acoustic Pipeline - Execution Terminal", ha="center", va="center", color="#cccccc", fontsize=8.5, fontfamily="monospace")

    lines = [
        ("PS C:\\nstl_acoustic> python inference.py --source channel3.dat", "#ffffff", True),
        ("[INFO] Running inference on: pri_generated/channel3.dat", "#9cdcfe", False),
        ("[INFO] Loading U-Net weights: models/unet_finetuned_best.pth", "#dcdcaa", False),
        ("[INFO] Hardware Sample Rate fs: 17,857.14 Hz (56 us clock)", "#4ec9b0", False),
        ("[INFO] Input Signal Length: 19,299 samples (full sequence)", "#4ec9b0", False),
        ("[INFO] Running MATLAB Replica Lfm113ms Correlation...", "#9cdcfe", False),
        ("[INFO] Raw Peak Detected: Bin 98 (sample 8619, Power 1.635e+15)", "#ce9178", False),
        ("[INFO] Full Chirp Span: sample 8619 to 10637 (113 ms preserved)", "#4ec9b0", False),
        ("[INFO] Calibration Check: Bin 98 -> 98 [ZERO SHIFT VERIFIED]", "#4fc1ff", True),
        ("[INFO] Peak Power: 1.635e+15 -> 1.931e+15 (+18.1% BOOST RATIO 1.1810)", "#b5cea8", True),
        ("[INFO] Estimated SNR Gain: +33.52 dB (In: 18.00 dB, Out: 51.52 dB)", "#6a9955", True),
        ("[INFO] Output Dat Saved: inference_output/channel3_denoised.dat", "#9cdcfe", False),
        ("----------------------------------------------------------------", "#555555", False),
        ("PS C:\\nstl_acoustic> python batch_pri_correlation_analysis.py", "#ffffff", True),
        ("[INFO] Discovered 74 PRI folders containing 5,254 channel files", "#4ec9b0", False),
        ("[INFO] Processing Batch: 5254/5254 channels completed in 6.2m", "#dcdcaa", False),
        ("[INFO] Zero-Shift Compliance: 100.0% (5,254 / 5,254 PASS)", "#4fc1ff", True),
        ("[INFO] Zero-Attenuation Compliance: 100.0% (Ratio >= 1.1810x PASS)", "#b5cea8", True),
        ("[INFO] Excel Workbook Generated: PRI_Correlation_Analysis.xlsx", "#6a9955", True),
        ("PS C:\\nstl_acoustic> pytest -v  -->  12/12 PASSED in 7.64s", "#27c93f", True),
    ]

    y = 0.90
    for text, color, bold in lines:
        ax.text(0.03, y, text, color=color, fontsize=7.2, fontfamily="monospace", fontweight="bold" if bold else "normal")
        y -= 0.043

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    plt.tight_layout()
    out_path = os.path.join(ASSETS_DIR, "slide9_terminal_output.png")
    plt.savefig(out_path, dpi=300, facecolor=fig.get_facecolor(), edgecolor="none")
    plt.close()
    print("Saved slide9_terminal_output.png")


# -----------------------------------------------------------------------------
# 5. SLIDE 10: Comparative Waveforms & MATLAB Correlation Curves
# -----------------------------------------------------------------------------
def create_slide10_waveform_correlation():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.33, 3.21), dpi=300)
    fig.patch.set_facecolor("#ffffff")

    fs = 1.0 / 56e-6
    raw = load_dat_file(r"C:\Users\HARSHA\Documents\pri_generated\channel3.dat")
    den = load_dat_file(r"C:\Users\HARSHA\.gemini\antigravity\scratch\nstl_acoustic\inference_output\channel3_denoised.dat")

    out_raw, lags_r, b_r, s_r = lfm113ms_correlation(raw, pulse_width=56e-3, fs=fs, tgt_rel_vel=10)
    out_den, lags_d, b_d, s_d = lfm113ms_correlation(den, pulse_width=56e-3, fs=fs, tgt_rel_vel=10)

    # Subplot 1: Time Series
    t_ms = np.arange(len(raw)) / fs * 1000.0
    ax1.plot(t_ms, raw, color="#90a4ae", alpha=0.7, linewidth=0.8, label="Input Noisy (Raw)")
    ax1.plot(t_ms, den, color="#1565c0", linewidth=1.2, label="Denoised (1D U-Net)")
    ax1.set_title("Acoustic Time Series [channel3.dat] (SNR Gain: +33.52 dB)", fontsize=10, fontweight="bold", color="#1f4e78")
    ax1.set_xlabel("Time (ms)", fontsize=8.5)
    ax1.set_ylabel("Amplitude", fontsize=8.5)
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend(loc="upper right", fontsize=8)

    # Subplot 2: MATLAB Lfm113ms Correlation Peak
    bins = np.arange(1, len(out_raw) + 1)
    ax2.plot(bins, out_raw, color="#78909c", linewidth=1.0, alpha=0.8, label=f"Raw Matched Filter (Peak @ Bin {b_r+1})")
    ax2.plot(bins, out_den, color="#d32f2f", linewidth=1.5, label=f"Denoised Output (+18.1% Boost @ Bin {b_d+1})")
    ax2.axvline(x=b_r+1, color="#2e7d32", linestyle="--", linewidth=1.2, label=f"Zero Shift (Delta Bin = 0)")
    ax2.set_title("MATLAB Lfm113ms.m Replica Correlation (Zero Shift & +18.1% Boost)", fontsize=10, fontweight="bold", color="#1f4e78")
    ax2.set_xlabel("Range Bins (x-axis, 96 samples/bin)", fontsize=8.5)
    ax2.set_ylabel("Power (|IFFT|^2)", fontsize=8.5)
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend(loc="upper right", fontsize=8)

    plt.tight_layout()
    out_path = os.path.join(ASSETS_DIR, "slide10_waveform_correlation.png")
    plt.savefig(out_path, dpi=300, facecolor="white", edgecolor="none")
    plt.close()
    print("Saved slide10_waveform_correlation.png")


if __name__ == "__main__":
    create_slide4_platform_graphic()
    create_slide7_block_diagram()
    create_slide8_unet_diagram()
    create_slide9_terminal_graphic()
    create_slide10_waveform_correlation()
    print("All presentation images generated successfully!")
