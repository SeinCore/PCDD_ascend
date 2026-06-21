# NPU Adaptation Guide for Huawei Ascend

This document describes the NPU adaptation work for the PCDD project on Huawei Ascend 910C platform.

## Environment Requirements

- **Hardware**: Huawei Ascend 910C (32GB/64GB)
- **CANN Version**: 9.0.0
- **PyTorch NPU**: 2.10.0
- **Python**: 3.10+

## Key Adaptations

### 1. Runtime Hijacking for EasyOCR

EasyOCR is a PyTorch-based OCR engine that extensively calls CUDA-specific APIs such as `torch.cuda.*`, `tensor.cuda()`, and `module.to("cuda")`. Getting EasyOCR to run on NPU can be approached in two ways:

1. **Modify EasyOCR source code** — heavy maintenance burden, breaks upstream compatibility
2. **Runtime monkey-patching of PyTorch APIs** — leverage Python's dynamic nature to replace all CUDA entry points before EasyOCR is imported, redirecting them to NPU

We chose approach 2, implementing a 5-layer zero-intrusion monkey-patch.

#### Prerequisite: Register the NPU Backend

Before any hijacking, `import torch_npu` must be called explicitly. This single import does three things:

- Registers `torch.device("npu")` as a valid device type
- Registers all NPU operator implementations into the PyTorch dispatch table
- Enables `torch.npu.*` memory management APIs (`set_device`, `empty_cache`, etc.)

Without this step, all subsequent `.npu()` / `torch.device("npu")` calls would fail.

#### Layer 1: `torch.nn.DataParallel` → Identity

**Problem**: EasyOCR wraps its detection and recognition models in `torch.nn.DataParallel` even when only a single device is available. `DataParallel` internally manages CUDA streams for multi-GPU orchestration, which does not apply to NPU.

**Fix**: Replace `torch.nn.DataParallel` with a no-op wrapper that simply passes through `self.module`:

```python
class _NoOpDP(torch.nn.Module):
    def __init__(self, module, *a, **kw):
        super().__init__()
        self.module = module
    def forward(self, *a, **kw):
        return self.module(*a, **kw)

torch.nn.DataParallel = _NoOpDP
```

When EasyOCR later calls `DataParallel(model)`, the model passes through unchanged without any CUDA stream involvement.

#### Layer 2: `torch.load` → `map_location` Redirect

**Problem**: EasyOCR loads pretrained weights via `torch.load(..., map_location="cuda")`. NPU has no CUDA device, so `map_location="cuda"` causes an error.

**Fix**: Intercept `torch.load`. When `map_location` points to CUDA, redirect it to `"cpu"` — the weights are first loaded onto CPU, then moved to NPU by Layer 3/4:

```python
_orig_load = torch.load
def _patched_load(f, *a, **kw):
    kw.setdefault("weights_only", False)
    ml = kw.get("map_location")
    if (isinstance(ml, str) and ml == "cuda") or \
       (isinstance(ml, torch.device) and ml.type == "cuda"):
        kw["map_location"] = "cpu"
    return _orig_load(f, *a, **kw)
torch.load = _patched_load
```

#### Layer 3: `.cuda()` → `.npu()`

**Problem**: EasyOCR contains dozens of `tensor.cuda()` and `module.cuda()` calls that move models and data to GPU.

**Fix**: Hijack the `.cuda()` method and redirect to `.npu()`:

```python
torch.Tensor.cuda    = lambda self, *a, **kw: self.npu()
torch.nn.Module.cuda = lambda self, *a, **kw: self.npu()
```

#### Layer 4: `.to(device)` CUDA → NPU Redirect

**Problem**: EasyOCR may also use the more general `tensor.to("cuda")` or `tensor.to(torch.device("cuda"))` patterns for device migration.

**Fix**: Hijack `torch.Tensor.to` and `torch.nn.Module.to`. Scan arguments and replace any occurrence of `"cuda"` / `torch.device("cuda")` with `"npu"` / `torch.device("npu")`:

```python
def _redirect_device(d):
    if isinstance(d, str) and d.startswith("cuda"):
        return d.replace("cuda", "npu", 1)
    if isinstance(d, torch.device) and d.type == "cuda":
        return torch.device("npu", d.index)
    return d

def _patched_module_to(self, *a, **kw):
    if a:
        a = (_redirect_device(a[0]),) + a[1:]
    if "device" in kw:
        kw["device"] = _redirect_device(kw["device"])
    return _orig_module_to(self, *a, **kw)

torch.nn.Module.to = _patched_module_to
torch.Tensor.to     = _patched_tensor_to    # same logic
```

#### Layer 5: CUDA API Stubs

**Problem**: EasyOCR checks `torch.cuda.is_available()` internally. If this returns `False`, EasyOCR silently falls back to CPU and ignores the user-supplied `gpu=True` flag.

**Fix**: Provide fake CUDA runtime API stubs so EasyOCR believes it is running in a CUDA environment. EasyOCR consequently takes the GPU inference path, calls `.cuda()` / `.to("cuda")`, which are then hijacked by Layers 3/4:

```python
torch.cuda.is_available   = lambda: True
torch.cuda.device_count   = lambda: 1
torch.cuda.current_device = lambda: 0
torch.cuda.synchronize    = lambda: None
torch.cuda.empty_cache    = lambda: None
torch.cuda.set_device     = lambda d: None
```

These stubs are not crash-prevention (EasyOCR does not depend on them for basic operation) — their purpose is to **trick EasyOCR into taking the GPU code path**, which is then transparently redirected to NPU by Layers 3/4.

#### Trigger Timing

In `video_preprocess.py`, OCR initialization detects the NPU device and imports `npu_ocr` first (triggering all patches), then imports `easyocr`:

```python
if device.startswith("npu"):
    from data_preprocess import npu_ocr  # import → all patches take effect immediately
import easyocr
reader = easyocr.Reader(langs, gpu=True)  # EasyOCR sees CUDA as "available", takes GPU path → fully hijacked to NPU
```

**File**: `data_preprocess/npu_ocr.py`

### 2. Operator Compatibility Fixes

#### argsort Operator

AiCore does not support `int32`/`int64` dtype for `argsort`. On Ascend NPU, `torch.argsort` with integer input falls back to AiCPU execution, causing significant slowdowns.

**Fix**: Cast to `float32` before `argsort`, then convert back to `long` for index usage. The `window_index` is a visual patch reorder index (0, 1, 2, ...) — float sorting produces identical results, and the `.to(torch.long)` restores the expected index dtype with zero impact on downstream logic:

```python
# Before (modeling_qwen2_5_omni.py:1518)
reverse_indices = torch.argsort(window_index)

# After
reverse_indices = torch.argsort(window_index.float()).to(torch.long)
```

#### Device Type Checks

The SDPA attention implementation in `modeling_qwen2_5_omni.py` includes a contiguous-memory fix path for CUDA tensors (PyTorch bug workaround for memory-efficient SDPA backend). This check only covered `device.type == "cuda"`, missing NPU tensors completely.

**Fix**: Extend the device type check to include `"npu"`:

```python
# Before
if query_states.device.type == "cuda" and attention_mask is not None:

# After
if query_states.device.type in ("cuda", "npu") and attention_mask is not None:
```

This ensures NPU tensors also benefit from the contiguous-memory path, reducing the risk of memory fragmentation during attention computation.

**File**: `reconstruct/modeling_qwen2_5_omni.py`

### 3. Device Detection

A unified device detection helper has been added to automatically detect and prioritize NPU across all modules (`config.py`, `reconstruction_model.py`, `fusion_model.py`, `distill.py`):

```python
def _detect_device():
    try:
        if hasattr(torch, 'npu') and torch.npu.is_available():
            return "npu", "npu:0"
    except Exception:
        pass
    return "cpu", "cpu"
```

**File**: `config.py`

## Known Issues and Workarounds

### ArgSortKernelNpuOpApi Warning

**Warning**: `kernel [ArgSort] can not support dtype int32 or int64 on AiCore`

**Fix**: Convert to float before argsort:

```python
torch.argsort(tensor.float()).to(torch.long)
```

## References

- [PyTorch NPU Documentation](https://gitee.com/ascend/pytorch)
- [CANN Documentation](https://www.hiascend.com/document)
- [Ascend Community](https://gitee.com/ascend)
