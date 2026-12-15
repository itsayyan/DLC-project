"""Seeds, versions and hardware info printed at the top of every notebook."""
import os
import platform
import random
import resource
import subprocess
import sys

import numpy as np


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
    """Peak resident memory of this kernel so far (macOS reports bytes, Linux KiB)."""
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 2**30 if sys.platform == "darwin" else r / 2**20
