# perf_monitor.py
import math
import time

# 尝试导入 torch/NVML（都可选）
try:
    import torch
    TORCH_AVAILABLE = True
except Exception:
    TORCH_AVAILABLE = False

try:
    import pynvml
    pynvml.nvmlInit()
    NVML_AVAILABLE = True
    # 默认读 GPU:0；如果你用其他卡，改这个索引或用环境变量传进来
    NVML_HANDLE = pynvml.nvmlDeviceGetHandleByIndex(0)
except Exception:
    NVML_AVAILABLE = False
    NVML_HANDLE = None


def _bytes_to_mb(x):
    return int(math.ceil(x / (1024 * 1024))) if x is not None else None


def get_vram_stats_before():
    """
    执行前做一次快照（重置 PyTorch 峰值 & 记录 NVML 当前占用）
    """
    snap = {"torch_peak_reset": False, "nvml_used_before": None}
    if TORCH_AVAILABLE and (torch.cuda.is_available()):
        try:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            snap["torch_peak_reset"] = True
        except Exception:
            pass

    if NVML_AVAILABLE and (NVML_HANDLE is not None):
        try:
            mem = pynvml.nvmlDeviceGetMemoryInfo(NVML_HANDLE)
            snap["nvml_used_before"] = mem.used
        except Exception:
            pass
    return snap


def get_vram_stats_after(snap):
    """
    执行后读取峰值/增量；返回 dict（单位：MB）
    """
    stats = {
        "torch_peak_reserved_mb": None,   # PyTorch 记录的 reserved 峰值
        "torch_peak_allocated_mb": None,  # PyTorch 记录的 allocated 峰值
        "nvml_used_after_mb": None,       # NVML 当前占用
        "nvml_increase_mb": None,         # NVML 相对增量
    }

    if TORCH_AVAILABLE and (torch.cuda.is_available()):
        try:
            torch.cuda.synchronize()
            stats["torch_peak_reserved_mb"] = _bytes_to_mb(
                torch.cuda.max_memory_reserved()
            )
            stats["torch_peak_allocated_mb"] = _bytes_to_mb(
                torch.cuda.max_memory_allocated()
            )
        except Exception:
            pass

    if NVML_AVAILABLE and (NVML_HANDLE is not None):
        try:
            mem = pynvml.nvmlDeviceGetMemoryInfo(NVML_HANDLE)
            used_after = mem.used
            stats["nvml_used_after_mb"] = _bytes_to_mb(used_after)
            if snap.get("nvml_used_before") is not None:
                stats["nvml_increase_mb"] = _bytes_to_mb(
                    used_after - snap["nvml_used_before"]
                )
        except Exception:
            pass

    return stats


def timeit_ms(fn, *args, **kwargs):
    """
    计时一个函数执行（返回：结果, 毫秒）
    """
    t0 = time.perf_counter()
    out = fn(*args, **kwargs)
    t1 = time.perf_counter()
    return out, int((t1 - t0) * 1000)


def format_stats_md(latency_ms, vram_stats):
    """
    把统计信息转成 Markdown 文本（便于直接拼到回复末尾）
    """
    lines = [
        "\n\n---",
        f"**E2E Latency（单次）**：{latency_ms} ms",
    ]
    if vram_stats.get("torch_peak_reserved_mb") is not None:
        lines.append(f"PyTorch 显存峰值（reserved）**：{vram_stats['torch_peak_reserved_mb']} MB")
    if vram_stats.get("torch_peak_allocated_mb") is not None:
        lines.append(f"PyTorch 显存峰值（allocated）**：{vram_stats['torch_peak_allocated_mb']} MB")
    if vram_stats.get("nvml_used_after_mb") is not None:
        inc = vram_stats.get("nvml_increase_mb")
        if inc is not None:
            lines.append(f"**NVML 当前占用**：{vram_stats['nvml_used_after_mb']} MB（较调用前 +{inc} MB）")
        else:
            lines.append(f"**NVML 当前占用**：{vram_stats['nvml_used_after_mb']} MB")
    return "\n".join(lines)
