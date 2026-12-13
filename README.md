# NSTL Underwater Acoustic Signal Denoising Pipeline

A PyTorch and DSP pipeline for denoising 1-D hydrophone recordings of Linear Frequency Modulated (LFM) chirp pulses in ocean ambient and impulsive noise.

Designed for offline/air-gapped execution and edge porting.

---

## 1. Pipeline Architecture

```
Raw 1-D Acoustic Recording (.dat)
           │
           ▼
   [1-D U-Net Waveform Denoiser (unet.py)]
   - Length-preserving encoder-decoder with skip connections
   - Zero-phase Butterworth bandpass cleanup
           │
           ▼
   [Pulse Width Identification & Spike Classification (utils.py)]
   - Adaptive 2048/4096 block-FFT matched filtering (28 ms, 56 ms, 113 ms)
   - Correlation-spike signal vs. noise classification
           │
           ▼
   [Adaptive Soft Gating & Peak Calibration]
   - Preserves active pulse timing with zero range-bin shift (ΔBin = 0)
   - Outputs denoised .dat file + 3-panel diagnostic plots
```

### Model (`unet.py`)
- **`Configurable1DUNet`**: Fully-convolutional 1-D U-Net with double-convolution blocks (`Conv1d -> BatchNorm -> ReLU` × 2), automatic sequence padding/cropping for arbitrary input lengths, and encoder-to-decoder skip connections.

---

## 2. Repository Structure

```
nstl_acoustic/
├── config.py                         # Central configuration (Config dataclass)
├── utils.py                          # Signal I/O, correlation, spike classifier, calibration
├── dataset.py                        # PyTorch Datasets (Pretrain, NoiseAdaptation)
├── unet.py                           # Configurable1DUNet 1-D waveform denoiser
├── denoiser_pretrain.py              # Stage 2A supervised pretraining entry point
├── denoiser_finetune.py              # Stage 2A & 2B training implementation
├── inference.py                      # Single-file inference & diagnostic plot generator
├── batch_pri_correlation_analysis.py # Multi-channel batch analysis & reporting
├── run_pretrain.py                   # Interactive runner for supervised pretraining
├── run_finetune.py                   # Interactive runner for fine-tuning
├── run_inference.py                  # Interactive runner for single-file inference
├── report.pdf                        # Project report (PDF)
├── report.docx                       # Project report (Word)
├── requirements.txt                  # Pinned Python dependencies
├── README.md                         # Repository documentation
└── .gitignore                        # Ignores data/, models/, *.pth, inference_output/
```

---

## 3. Installation (Standard & Offline)

Install dependencies from `requirements.txt`:

```bash
pip install -r requirements.txt
```

For air-gapped environments, prepare a local wheelhouse on an internet-connected machine and install offline:

```bash
pip download -r requirements.txt -d ./wheelhouse
pip install --no-index --find-links=./wheelhouse -r requirements.txt
```

---

## 4. Usage Workflow

### Supervised Pretraining
Pretrain the 1-D U-Net on paired synthetic clean/noisy data (checkpoints saved locally to `models/`):

```bash
python denoiser_pretrain.py --epochs 60 --device cuda
```

Or run `run_pretrain.py` directly.

### Fine-Tuning
Fine-tune from a saved pretrained checkpoint:

```bash
python denoiser_finetune.py --stage finetune --epochs 25 --device cuda
```

Or run `run_finetune.py` directly.

### Single-File Inference
Denoise a recording and generate a three-panel diagnostic plot (Time Series, Cross-Correlation, Welch PSD):

```bash
python inference.py --source synthetic --show-plot
```

Or run `run_inference.py` directly.

### Batch Correlation Analysis
Process directories of recordings and summarise SNR and correlation metrics:

```bash
python batch_pri_correlation_analysis.py
```
