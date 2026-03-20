# GPU vs CPU — Audio Processing Benchmarks

Comparing CPU and GPU performance on common audio ML tasks using **PyTorch** and **torchaudio** on a consumer NVIDIA GPU.

## Results (RTX 2070 Super, CUDA 12.4)

| Benchmark | CPU | GPU | Speedup |
|-----------|-----|-----|---------|
| Matrix multiply (4096×4096) | 207.5 ms | 21.9 ms | **9.5×** |
| Mel spectrogram (128×130, single clip) | 0.59 ms | 0.49 ms | **1.2×** |
| Conv net forward pass (batch=64) | 61.9 ms | 3.2 ms | **19.3×** |

### Key takeaway

GPU advantage **scales with workload size**. On a single short audio clip, the overhead of dispatching to the GPU nearly cancels the benefit (1.2×). But on a realistic training batch of 64 spectrograms through a small conv net, the GPU is **19× faster** — and the gap widens further with larger models and bigger batches.

## What's in this repo

| File | Description |
|------|-------------|
| `gpu_test.ipynb` | Full CPU vs GPU benchmark notebook (pre-executed, viewable on GitHub) |
| `audio_exploration.ipynb` | Audio fundamentals: waveform, spectrogram, mel, MFCCs — E minor scale demo |
| `audio_demo.py` | Script version: generates and saves all plots to `output/` |
| `show_spectrogram.py` | Minimal spectrogram viewer (CLI, works on any audio file) |
| `requirements.txt` | Core audio dependencies (librosa, matplotlib, numpy, soundfile) |

## Setup

```bash
python -m venv .venv
# Windows
.\.venv\Scripts\activate
# Linux/macOS
source .venv/bin/activate

pip install -r requirements.txt

# For GPU benchmarks — install PyTorch with CUDA
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu124
pip install ipykernel
```

## Environment

- Python 3.11.8
- PyTorch 2.6.0 + CUDA 12.4
- torchaudio 2.6.0
- librosa 0.11.0
- NVIDIA GeForce RTX 2070 Super (8 GB VRAM)
