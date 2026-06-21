"""
easyocr NPU adapter — 零 CUDA 依赖，直接走 torch_npu

原理:
  1. torch.nn.DataParallel → 恒等映射（单卡不需要包装）
  2. torch.load map_location="cuda" → "cpu"（再从 CPU 搬到 NPU）
  3. Tensor.cuda / Module.cuda → .npu()
  4. Module.to(torch.device("cuda")) → redirect 到 torch.device("npu")
"""
import torch
import torch_npu

# --- DataParallel → no-op ---
class _NoOpDP(torch.nn.Module):
    def __init__(self, module, *a, **kw):
        super().__init__()
        self.module = module

    def forward(self, *a, **kw):
        return self.module(*a, **kw)

torch.nn.DataParallel = _NoOpDP

# --- torch.load: cuda → cpu ---
_orig_load = torch.load

def _patched_load(f, *a, **kw):
    kw.setdefault("weights_only", False)
    ml = kw.get("map_location")
    if (isinstance(ml, str) and ml == "cuda") or (
        isinstance(ml, torch.device) and ml.type == "cuda"
    ):
        kw["map_location"] = "cpu"
    return _orig_load(f, *a, **kw)

torch.load = _patched_load

# --- Module.to / Tensor.to: cuda → npu redirect ---
_orig_module_to = torch.nn.Module.to
_orig_tensor_to = torch.Tensor.to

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

def _patched_tensor_to(self, *a, **kw):
    if a:
        a = (_redirect_device(a[0]),) + a[1:]
    if "device" in kw:
        kw["device"] = _redirect_device(kw["device"])
    return _orig_tensor_to(self, *a, **kw)

torch.nn.Module.to = _patched_module_to
torch.Tensor.to = _patched_tensor_to

# --- cuda → npu ---
torch.Tensor.cuda = lambda self, *a, **kw: self.npu()
torch.nn.Module.cuda = lambda self, *a, **kw: self.npu()

# --- CUDA API stubs ---
torch.cuda.is_available = lambda: True
torch.cuda._lazy_init = lambda: None
torch.cuda.current_device = lambda: 0
torch.cuda.device_count = lambda: 1
torch.cuda.empty_cache = lambda: None
torch.cuda.synchronize = lambda: None
torch.cuda.set_device = lambda d: None
