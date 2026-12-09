"""
Configuration module for underwater acoustic denoising pipeline.
Single source of truth for all parameters, hyperparameters, and relative file paths.
"""

from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional
import os


@dataclass
class Config:
    # --------------------------------------------------------------------------
    # Reproducibility
    # --------------------------------------------------------------------------
    RANDOM_SEED: int = 42
    DETERMINISTIC: bool = False

    # --------------------------------------------------------------------------
    # Synthetic Data Parameters (100 kHz)
    # --------------------------------------------------------------------------
    SIGNAL_LENGTH: int = 25000  # Model input length for synthetic stage
    SAMPLE_RATE: float = 100_000.0  # Hz (4 s recordings, 25000 sample model window)
    SYNTHETIC_IS_COMPLEX: bool = False

    # --------------------------------------------------------------------------
    # Extraction Parameters (Synthetic 100 kHz)
    # --------------------------------------------------------------------------
    EXTRACTION_RMS_WINDOW: int = 1000
    EXTRACTION_THRESHOLD_FACTOR: float = 2.0
    EXTRACTION_PAD_SAMPLES: int = 5000
    EXTRACTION_NOISE_PERCENTILE: float = 20.0
    NOISE_REF_WINDOW: int = 2000

    # --------------------------------------------------------------------------
    # Trial Data Parameters (17.857 kHz hardware bandpass-sampled, 56us period)
    # --------------------------------------------------------------------------
    TRIAL_SAMPLE_RATE: float = 1.0 / 56e-06  # Exact 17857.14 Hz, matching MATLAB Lfm113ms.m
    TRIAL_SIGNAL_LENGTH: int = 5000  # Model input length for trial stage
    TRIAL_RMS_WINDOW: int = 179  # 10 ms at 17.857 kHz
    TRIAL_PAD_SAMPLES: int = 893  # 50 ms at 17.857 kHz
    TRIAL_NOISE_REF_WINDOW: int = 357  # 20 ms at 17.857 kHz
    TRIAL_IS_COMPLEX: bool = False

    # --------------------------------------------------------------------------
    # Directory & Checkpoint Paths
    # --------------------------------------------------------------------------
    SYNTHETIC_DATA_DIR: str = r"C:\Users\HARSHA\.gemini\antigravity\scratch\nstl_acoustic\data"
    SYNTHETIC_CLEAN_SUBDIR: str = "synthetic/clean"
    SYNTHETIC_NOISY_SUBDIR: str = "synthetic/noisy"

    TRIAL_DATA_DIR: str = r"C:\Users\HARSHA\Downloads\TransferNow-202611045ka7yBlH"
    TRIAL_SIGNAL_SUBDIR: str = ""
    TRIAL_NOISE_SUBDIR: str = ""  # Optional, may not exist

    DETECTOR_DATA_DIR: str = r"C:\Users\HARSHA\.gemini\antigravity\scratch\nstl_acoustic\data\detector"
    MODELS_DIR: str = "models"
    DETECTOR_CHECKPOINT: str = "models/detector_best.pth"
    UNET_PRETRAINED_CHECKPOINT: str = "models/unet_pretrained_best.pth"
    UNET_FINETUNED_CHECKPOINT: str = "models/unet_finetuned_best.pth"

    INFERENCE_OUTPUT_DIR: str = "inference_output"
    INFERENCE_DEFAULT_SOURCE: str = r"C:\Users\HARSHA\Documents\pri_generated\channel3.dat"
    INFERENCE_TRIAL_PRI: str = ""
    INFERENCE_TRIAL_CHANNEL: str = "channel0.dat"
    INFERENCE_RECONSTRUCT_FULL: bool = True
    INFERENCE_FULL_SEQUENCE: bool = True
    INFERENCE_CLEANUP_BPF: bool = True
    INFERENCE_ADAPTIVE_GATING: bool = True
    INFERENCE_PRESERVE_REVERB_TAIL: bool = True
    INFERENCE_GATING_FLOOR: float = 0.05
    INFERENCE_GATING_ALPHA: float = 0.15
    INFERENCE_GATING_THRESHOLD_FACTOR: float = 2.0
    CORRELATION_PEAK_CALIBRATION: bool = True
    CORRELATION_PEAK_BOOST_TARGET: float = 1.181  # Minimum guaranteed peak boost floor
    MAX_AMPLIFICATION_ENABLED: bool = True  # Amplify active pulse safely up to unclipped headroom with zero bin shift
    MAX_AMPLIFICATION_VOLTAGE_MULT: float = 5.0  # Safe voltage gain multiplier (up to 25x correlation power boost)
    MAX_AMPLIFICATION_ADC_CAP: float = 24000.0  # Safe 16-bit integer headroom (< 32,767 max ADC count)
    CORRELATION_PEAK_THRESHOLD: float = 1e13  # Minimum correlation peak power to consider signal present (>= 10^13)
    SPIKE_CLASSIFIER_MIN_DOMINANCE: float = 5.0  # Min Peak / Median(local spikes) ratio for signal vs noise
    SPIKE_CLASSIFIER_MIN_PAPR: float = 7.5  # Min Peak / Median(correlation floor)
    SPIKE_CLASSIFIER_HIGH_BAND_RATIO: float = 0.30  # Amplitude band >= 30% of peak used to measure noise-spike crowding
    SPIKE_CLASSIFIER_MAX_HIGH_BAND_FRAC: float = 0.38  # Max fraction of spikes allowed in upper amplitude band
    SPIKE_CLASSIFIER_MIN_COH_GAIN: float = 48000.0  # Scale-invariant local-window matched-filter coherence floor
    COHERENT_ARRIVAL_MIN_FRAC: float = 0.35  # Rescue at most 1 strong earlier direct arrival >= 35% of peak & >= 6x floor
    AUTO_DETECT_PULSE_WIDTH: bool = True  # Fallback auto-detection when no Excel sheet is provided
    CANDIDATE_PULSE_WIDTHS: List[float] = field(default_factory=lambda: [28e-3, 56e-3, 113e-3])
    PULSE_WIDTH_EXCEL_PATH: Optional[str] = None  # Two-column Excel/CSV sheet (PRI Name, Pulse Width) with header row
    NVRAM_FILE: Optional[str] = None  # Alias for PULSE_WIDTH_EXCEL_PATH
    FIXED_PULSE_WIDTH_MS: Optional[float] = None  # Optional explicit override (28.0, 56.0, or 113.0)
    DETECTOR_ENABLED: bool = False  # Legacy 1D CNN disabled; correlation-spike classifier is used instead

    # --------------------------------------------------------------------------
    # Stage 1: Detector Hyperparameters
    # --------------------------------------------------------------------------
    DETECTOR_FEATURES: List[int] = field(default_factory=lambda: [16, 32, 64])
    DETECTOR_KERNEL_SIZE: int = 7
    DETECTOR_DROPOUT: float = 0.3
    DETECTOR_FC_HIDDEN: int = 128
    DETECTOR_EPOCHS: int = 40
    DETECTOR_BATCH_SIZE: int = 16
    DETECTOR_LR: float = 1e-3
    DETECTOR_WEIGHT_DECAY: float = 1e-4
    DETECTOR_VAL_SPLIT: float = 0.2
    DETECTOR_PATIENCE: int = 12

    # --------------------------------------------------------------------------
    # U-Net Architecture Configuration
    # --------------------------------------------------------------------------
    UNET_CONFIG: Dict[str, Any] = field(default_factory=lambda: {
        "features": [16, 32, 64, 128],
        "kernel_size": 7,
        "dropout": 0.1,
        "in_channels": 1,
        "out_channels": 1,
    })

    # --------------------------------------------------------------------------
    # Stage 2A: Pretraining Hyperparameters (Supervised Synthetic Clean/Noisy)
    # --------------------------------------------------------------------------
    PRETRAIN_EPOCHS: int = 100
    PRETRAIN_BATCH_SIZE: int = 8
    PRETRAIN_LR: float = 1e-3
    PRETRAIN_WEIGHT_DECAY: float = 1e-4
    PRETRAIN_VAL_SPLIT: float = 0.15
    PRETRAIN_PATIENCE: int = 20
    PRETRAIN_SAVE_BEST: bool = True
    PRETRAIN_LR_FACTOR: float = 0.5
    PRETRAIN_LR_PATIENCE: int = 10
    PRETRAIN_LR_MIN: float = 1e-6

    # Exact field names from prompt specifications
    EPOCHS: int = 100
    BATCH: int = 8
    LR: float = 1e-3
    WEIGHT_DECAY: float = 1e-4
    VAL_SPLIT: float = 0.15
    PATIENCE: int = 20
    SAVE_BEST: bool = True
    LR_FACTOR: float = 0.5
    LR_PATIENCE: int = 10
    LR_MIN: float = 1e-6

    # --------------------------------------------------------------------------
    # Data Augmentation (Pretraining)
    # --------------------------------------------------------------------------
    AUG_ENABLED: bool = True
    AUG_TIME_SHIFT_MAX: int = 50
    AUG_AMPLITUDE_JITTER: float = 0.1
    AUG_NOISE_STD_MAX: float = 0.05
    AUG_FLIP_PROB: float = 0.0

    # --------------------------------------------------------------------------
    # Stage 2B: Fine-Tuning Hyperparameters (Unsupervised Noise Adaptation)
    # --------------------------------------------------------------------------
    FINETUNE_EPOCHS: int = 30
    FINETUNE_BATCH_SIZE: int = 4
    FINETUNE_LR: float = 1e-4
    FINETUNE_WEIGHT_DECAY: float = 1e-4
    FINETUNE_PATIENCE: int = 10
    FINETUNE_LR_FACTOR: float = 0.5
    FINETUNE_LR_PATIENCE: int = 5
    FINETUNE_LR_MIN: float = 1e-7
    FINETUNE_NOISE_LAMBDA: float = 0.7
    FINETUNE_SMOOTH_SCALE: float = 0.05
    FINETUNE_PHASE_WEIGHT: float = 0.05

    def validate(self) -> None:
        """
        Validate all configuration settings, raising clear ValueError/TypeError on mismatches.
        """
        if self.SIGNAL_LENGTH <= 0:
            raise ValueError(f"SIGNAL_LENGTH must be positive, got {self.SIGNAL_LENGTH}")
        if self.TRIAL_SIGNAL_LENGTH <= 0:
            raise ValueError(f"TRIAL_SIGNAL_LENGTH must be positive, got {self.TRIAL_SIGNAL_LENGTH}")
        if self.SAMPLE_RATE <= 0:
            raise ValueError(f"SAMPLE_RATE must be positive, got {self.SAMPLE_RATE}")
        if self.TRIAL_SAMPLE_RATE <= 0:
            raise ValueError(f"TRIAL_SAMPLE_RATE must be positive, got {self.TRIAL_SAMPLE_RATE}")
        if self.TRIAL_RMS_WINDOW <= 0 or self.TRIAL_RMS_WINDOW > self.TRIAL_SIGNAL_LENGTH:
            raise ValueError(f"Invalid TRIAL_RMS_WINDOW: {self.TRIAL_RMS_WINDOW}")
        if self.TRIAL_NOISE_REF_WINDOW <= 0:
            raise ValueError(f"TRIAL_NOISE_REF_WINDOW must be positive, got {self.TRIAL_NOISE_REF_WINDOW}")

        # UNet config validation
        if not isinstance(self.UNET_CONFIG, dict):
            raise TypeError("UNET_CONFIG must be a dictionary")
        required_unet_keys = ["features", "kernel_size", "dropout", "in_channels", "out_channels"]
        for k in required_unet_keys:
            if k not in self.UNET_CONFIG:
                raise ValueError(f"Missing required key in UNET_CONFIG: '{k}'")

        features = self.UNET_CONFIG["features"]
        if not isinstance(features, (list, tuple)) or len(features) == 0:
            raise ValueError(f"UNET_CONFIG['features'] must be a non-empty list of integers, got {features}")
        for f in features:
            if not isinstance(f, int) or f <= 0:
                raise ValueError(f"UNET_CONFIG feature widths must be positive ints, got {f}")

        k = self.UNET_CONFIG["kernel_size"]
        if not isinstance(k, int) or k <= 0 or k % 2 == 0:
            raise ValueError(f"UNET_CONFIG['kernel_size'] must be a positive odd integer, got {k}")

        # Detector validation
        if not self.DETECTOR_FEATURES or not all(isinstance(f, int) and f > 0 for f in self.DETECTOR_FEATURES):
            raise ValueError("DETECTOR_FEATURES must be a non-empty list of positive integers")
        if self.DETECTOR_KERNEL_SIZE <= 0 or self.DETECTOR_KERNEL_SIZE % 2 == 0:
            raise ValueError(f"DETECTOR_KERNEL_SIZE must be positive odd integer, got {self.DETECTOR_KERNEL_SIZE}")

        # Splits and Lambda validation
        if not (0.0 <= self.DETECTOR_VAL_SPLIT < 1.0):
            raise ValueError(f"DETECTOR_VAL_SPLIT must be in [0, 1), got {self.DETECTOR_VAL_SPLIT}")
        if not (0.0 <= self.PRETRAIN_VAL_SPLIT < 1.0):
            raise ValueError(f"PRETRAIN_VAL_SPLIT must be in [0, 1), got {self.PRETRAIN_VAL_SPLIT}")
        if not (0.0 <= self.FINETUNE_NOISE_LAMBDA <= 1.0):
            raise ValueError(f"FINETUNE_NOISE_LAMBDA must be in [0, 1], got {self.FINETUNE_NOISE_LAMBDA}")
        if not (0.0 <= self.FINETUNE_SMOOTH_SCALE <= 1.0):
            raise ValueError(f"FINETUNE_SMOOTH_SCALE must be in [0, 1], got {self.FINETUNE_SMOOTH_SCALE}")
        if not (0.0 <= self.FINETUNE_PHASE_WEIGHT <= 1.0):
            raise ValueError(f"FINETUNE_PHASE_WEIGHT must be in [0, 1], got {self.FINETUNE_PHASE_WEIGHT}")


# Default singleton instance
default_config = Config()
