"""
IDLE F5 Wrapper for Inference.
Run directly by pressing F5 in Python IDLE without any command line arguments.
Evaluates default dataset according to config.INFERENCE_DEFAULT_SOURCE.
"""

import sys
import os

# Add package directory to sys.path for direct execution
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

try:
    from .config import Config
    from .inference import run_pipeline
except ImportError:
    from config import Config
    from inference import run_pipeline


def run() -> None:
    print("=" * 70)
    print("Launching Acoustic Pipeline Inference (F5 IDLE Mode)...")
    print("=" * 70)
    cfg = Config()

    res = run_pipeline(
        source=cfg.INFERENCE_DEFAULT_SOURCE,
        pri=cfg.INFERENCE_TRIAL_PRI,
        channel=cfg.INFERENCE_TRIAL_CHANNEL,
        model_type="finetuned",
        nvram_path=cfg.NVRAM_FILE or cfg.PULSE_WIDTH_EXCEL_PATH,
        nvram_pri_col=cfg.NVRAM_PRI_COLUMN,
        nvram_pw_col=cfg.NVRAM_PW_COLUMN,
        nvram_col_base=cfg.NVRAM_COLUMN_INDEX_BASE,
        nvram_sheet=cfg.NVRAM_SHEET_NAME,
        cfg=cfg,
        show_plot=True,
    )
    print("\nInference Complete:")
    print(f"  Input:            {res['input_path']}")
    print(f"  Pulse Width:      {res['detected_pulse_width_ms']:.0f} ms ({res.get('pulse_width_source', 'Auto')})")
    print(f"  Denoised Output:  {res['output_dat']}")
    print(f"  Diagnostic Plot:  {res['output_plot']}")
    print(f"  SNR Improvement:  {res['snr_improvement']:+.2f} dB")


if __name__ == "__main__":
    run()
