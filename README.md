# PCDD: Perception-Cognition Dual-driven Detector for Short Video Fake News Detection

Huawei Ascend NPU adaptation of [PCDD](https://github.com/SeinCore/PCDD), a three-stage framework for detecting fake news in short videos through multimodal perception-cognition dual-driven learning. The original pipeline has been fully adapted for **Huawei Ascend 910C** with CANN 9.0.0 and torch-npu 2.10.0.

## Overview

PCDD tackles short-video fake news detection through three stages:

1. **Perceptual Clue Discovery** — masked multimodal reconstruction captures cross-modal discrepancy by selectively masking one modality and reconstructing it from the other two.
2. **Cognitive Logic Reasoning** — three-stage distillation transfers LLM reasoning about commonsense violation, logical fallacy, and emotional manipulation into a lightweight text encoder.
3. **Adaptive Fusion** — gated cross-attention combines perceptual discrepancy features with cognitive reasoning features for binary classification.

## Source Code Structure

```
config.py                         # Paths, hyperparameters, defaults
requirements.txt                  # NPU dependencies
data_preprocess/
  video_preprocess.py             # Metadata → splits, frames, audio, OCR, ASR
  npu_ocr.py                      # EasyOCR NPU runtime hijacking
  deepseek_analyse.py             # Transcript → teacher annotations (DeepSeek)
distill/distill.py                # Cognitive distillation (3 stages)
reconstruct/
  reconstruct.py                  # Masked multimodal reconstruction
  reconstruction_model.py
  modeling_qwen2_5_omni.py        # Qwen2.5-Omni (NPU-adapted)
fusion/
  train_fusion.py                 # Gated fusion classifier
  fusion_model.py
run_main_pipeline.py              # Entrypoint: distill / reconstruct / fusion
NPU_ADAPTATION.md                 # Full NPU adaptation record
```

## Datasets

Due to copyright restrictions, raw videos are not included. Download them from the original sources:

| Dataset | Language | Source |
|---------|----------|--------|
| FakeSV  | Chinese  | [ICTMCG/FakeSV](https://github.com/ICTMCG/FakeSV) (AAAI 2023) |
| FakeTT  | English  | [ICTMCG/FakingRecipe](https://github.com/ICTMCG/FakingRecipe) (ACM MM 2024) |

Splits are chronological (70/15/15 train/val/test) by publish timestamp.

Place the downloaded files as follows (matching the default paths in `config.py`):

- FakeSV: `data_complete.json` and the video directory under `FAKESV_ROOT`
- FakeTT: `data.json` under `FAKETT_ROOT`, video directory under `video/` inside it

Set the root directories via environment variables:

```bash
export FAKESV_ROOT=/path/to/FakeSVDataset
export FAKETT_ROOT=/path/to/FakeTTDataset
```

## Models

Download the required models into the directory set by `PCDD_MODEL_ROOT` (defaults to `models/` under the project root):

```bash
export PCDD_MODEL_ROOT=models
# (Optional) For users in mainland China, set a mirror first:
# export HF_ENDPOINT=https://hf-mirror.com
hf download Qwen/Qwen2.5-Omni-3B --local-dir $PCDD_MODEL_ROOT/Qwen2.5-Omni-3B
hf download Qwen/Qwen3-Embedding-0.6B --local-dir $PCDD_MODEL_ROOT/Qwen3-Embedding-0.6B
hf download openai/whisper-large-v3 --local-dir $PCDD_MODEL_ROOT/whisper-large-v3
```

## Setup

- Python 3.10, CANN 9.0.0, torch-npu 2.10.0, ffmpeg

```bash
conda create -n pcdd python=3.10 -y
conda activate pcdd
pip install -r requirements.txt
```

## Preprocessing

### 1. Generate splits, frames, audio, OCR, ASR

```bash
python data_preprocess/video_preprocess.py --config config.py --dataset fakesv --stage all
python data_preprocess/video_preprocess.py --config config.py --dataset fakett --stage all
```

For OCR on NPU, EasyOCR is patched at runtime by `data_preprocess/npu_ocr.py` — no additional setup required.

### 2. Generate teacher annotations

```bash
export PCDD_DEEPSEEK_API_KEY=<your_deepseek_api_key>
python data_preprocess/deepseek_analyse.py --config config.py --dataset fakesv --mode all
python data_preprocess/deepseek_analyse.py --config config.py --dataset fakett --mode all
```

## Training and Evaluation

Each stage can be run independently, or the full pipeline at once:

```bash
# Individual stages
python run_main_pipeline.py --config config.py --dataset fakesv --stage distill
python run_main_pipeline.py --config config.py --dataset fakesv --stage reconstruct
python run_main_pipeline.py --config config.py --dataset fakesv --stage fusion

# Or the full pipeline
python run_main_pipeline.py --config config.py --dataset fakesv --stage all
```

Replace `fakesv` with `fakett` for the FakeTT dataset.

After fusion training finishes, the best checkpoint is automatically evaluated on the held-out test set — per-class precision, recall, and F1 are printed.

## NPU Adaptation

This repository is the Ascend NPU adaptation of the original [PCDD](https://github.com/SeinCore/PCDD) project. Key adaptations:

| Change | File | Details |
|--------|------|---------|
| EasyOCR NPU runtime | `data_preprocess/npu_ocr.py` | 5-layer monkey-patch: DataParallel no-op, `torch.load` redirect, `.cuda()` hijack, `.to()` redirect, CUDA API stubs |
| `argsort` dtype fix | `reconstruct/modeling_qwen2_5_omni.py` | AiCore requires float32 for `argsort`; cast `int` to `float` before argsort then back to `long` |
| Device checks | `reconstruct/modeling_qwen2_5_omni.py` | Extended `device.type` checks to include `"npu"` for attention mask paths |
| Device detection | `config.py` | Auto-detect NPU via `torch.npu.is_available()` |
| Memory config | `config.py` | Default `batch_size=1`, `accumulation_steps=16`, suggest `max_split_size_mb=128` |
| PaddleOCR removed | — | Replaced with EasyOCR due to CANN 9.0 incompatibility with `paddle-custom-npu` |

[NPU_ADAPTATION.md](NPU_ADAPTATION.md) records the full migration process with detailed error logs and fixes.

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
