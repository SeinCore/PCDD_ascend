import torch
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
RUN_ROOT = PROJECT_ROOT

# 数据集根目录 - 请根据实际环境修改
# 可通过环境变量 FAKESV_ROOT / FAKETT_ROOT 覆盖
FAKESV_ROOT = Path(os.environ.get("FAKESV_ROOT", "/workspace/user_data/dataset/FakeSVDataset"))
FAKETT_ROOT = Path(os.environ.get("FAKETT_ROOT", "/workspace/user_data/dataset/FakeTTDataset"))

# 华为昇腾 NPU 设备
def _detect_device():
    try:
        if hasattr(torch, 'npu') and torch.npu.is_available():
            return "npu", "npu:0"
    except Exception:
        pass
    return "cpu", "cpu"

_DEVICE_TYPE, _DEFAULT_DEVICE = _detect_device()

PATHS = {
    "checkpoint_root": str(RUN_ROOT / "checkpoint"),
    "data_root": str(RUN_ROOT / "data"),
    "model_root": str(RUN_ROOT / "models"),
}

# 模型根目录 - 请根据实际环境修改（或设置环境变量 PCDD_MODEL_ROOT）
MODEL_ROOT = Path(os.environ.get("PCDD_MODEL_ROOT", "/workspace/user_data/models"))

MODELS = {
    "distill": str(MODEL_ROOT / "Qwen3-Embedding-0.6B"),
    "multimodal": str(MODEL_ROOT / "Qwen2.5-Omni-3B"),
    "whisper": str(MODEL_ROOT / "whisper-large-v3"),
}

SPLIT_RATIO = (0.70, 0.15, 0.15)

DATASETS = {
    "fakesv": {
        "metadata_path": str(FAKESV_ROOT / "data_complete.json"),
        "video_dir": str(FAKESV_ROOT / "video"),
        "train_title_transcript": str(RUN_ROOT / "data/fakesv/train_title&transcript.json"),
        "val_title_transcript": str(RUN_ROOT / "data/fakesv/val_title&transcript.json"),
        "test_title_transcript": str(RUN_ROOT / "data/fakesv/test_title&transcript.json"),
        "train_analysis": str(RUN_ROOT / "data/fakesv/train_analysis.json"),
        "val_analysis": str(RUN_ROOT / "data/fakesv/val_analysis.json"),
        "test_analysis": str(RUN_ROOT / "data/fakesv/test_analysis.json"),
    },
    "fakett": {
        "metadata_path": str(FAKETT_ROOT / "data.json"),
        "video_dir": str(FAKETT_ROOT / "video"),
        "train_title_transcript": str(RUN_ROOT / "data/fakett/train_title&transcript.json"),
        "val_title_transcript": str(RUN_ROOT / "data/fakett/val_title&transcript.json"),
        "test_title_transcript": str(RUN_ROOT / "data/fakett/test_title&transcript.json"),
        "train_analysis": str(RUN_ROOT / "data/fakett/train_analysis.json"),
        "val_analysis": str(RUN_ROOT / "data/fakett/val_analysis.json"),
        "test_analysis": str(RUN_ROOT / "data/fakett/test_analysis.json"),
    },
}

PREPROCESS = {
    "output_root": str(RUN_ROOT / "checkpoint/preprocess"),
    "num_frames": 16,
    "ocr_backend": "easyocr", 
    "media_workers": max(1, (os.cpu_count() or 16) // 8),
    "ocr_workers": 4,
    "ffprobe_timeout": 30,
    "ffmpeg_timeout": 180,
    "audio_timeout": 180,
    "asr_batch_size": 16,
    "text_batch_size": 16,
}

TRAINING = {
    # ---- user-adjustable ----
    "visible_devices": "0",
    "device": _DEFAULT_DEVICE,
    "distill_stage_epochs": 15,
    "reconstruct_epochs": 2,
    "fusion_epochs": 15,
    "use_swanlab": False,
    # ---- usually leave as-is ----
    "batch_size": 1,
    "accumulation_steps": 16,
    "learning_rate": 5e-5,
    "reconstruct_num_workers": 0,
    "reconstruct_prefetch_factor": 1,
    "fusion_num_workers": 0,
    "fusion_prefetch_factor": 1,
    "prefer_preprocessed_media": True,
    "preprocessed_video_frames": 8,
}


def as_dict():
    return {
        "paths": dict(PATHS),
        "models": dict(MODELS),
        "datasets": {name: dict(value) for name, value in DATASETS.items()},
        "preprocess": dict(PREPROCESS),
        "training": dict(TRAINING),
        "split_ratio": SPLIT_RATIO,
    }
