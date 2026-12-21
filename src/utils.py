"""Seeds, versions and hardware info printed at the top of every notebook."""
import os
import platform
import random
import subprocess
import sys

import numpy as np

try:
    import resource          # macOS and Linux only
except ImportError:          # Windows
    resource = None


def set_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.use_deterministic_algorithms(True)
    except ImportError:
        pass


def hardware():
    info = {"python": sys.version.split()[0], "platform": platform.platform()}
    try:
        info["cpu"] = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
        info["ram_GB"] = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True)) / 2**30
    except Exception:
        info["cpu"] = platform.processor()
    info["cpu_count"] = os.cpu_count()
    return info


def versions():
    import matplotlib
    import pandas
    import sklearn
    out = {"numpy": np.__version__, "pandas": pandas.__version__,
           "scikit-learn": sklearn.__version__, "matplotlib": matplotlib.__version__}
    try:
        import torch
        out["torch"] = torch.__version__
    except ImportError:
        pass
    return out


def peak_rss_gb():
    """Peak resident memory of this kernel so far (macOS reports bytes, Linux KiB).

    On Windows the peak working set comes from the Win32 API; if it cannot be
    read, the result is NaN and the notebooks still run.
    """
    if resource is not None:
        r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return r / 2**30 if sys.platform == "darwin" else r / 2**20
    try:
        import ctypes
        from ctypes import wintypes

        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]

        kernel32, psapi = ctypes.windll.kernel32, ctypes.windll.psapi
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PROCESS_MEMORY_COUNTERS), wintypes.DWORD]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        counters = PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(counters)
        if psapi.GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
            return counters.PeakWorkingSetSize / 2**30
    except Exception:
        pass
    return float("nan")
