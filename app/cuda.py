"""Expose pip-installed CUDA 12 DLLs to Windows native backends."""

import os
import sysconfig
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=1)
def configure_cuda_path() -> tuple:
    if os.name != "nt":
        return ()
    root = Path(sysconfig.get_path("purelib")) / "nvidia"
    bins = [root / name / "bin" for name in ("cuda_runtime", "cublas", "cudnn", "cufft")]
    bins = [path for path in bins if path.is_dir()]
    if bins:
        os.environ["PATH"] = os.pathsep.join([*map(str, bins), os.environ.get("PATH", "")])
    # Keep directory handles alive, including for lazily loaded dependencies.
    return tuple(os.add_dll_directory(path) for path in bins)
