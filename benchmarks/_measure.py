"""Shared measurement helpers for profiling scripts under ``benchmarks/``."""

from __future__ import annotations

import platform


def peak_rss_gib() -> float:
    """Return the process OS high-water mark (peak RSS) in GiB.

    Queries ``resource.getrusage(RUSAGE_SELF).ru_maxrss`` first on POSIX
    platforms (bytes on macOS, KiB on Linux) so transient mid-fit allocations
    are captured accurately, falling back to ``psutil`` ``peak_wset`` on
    Windows.
    """
    try:
        import resource

        ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return ru / (1024**3 if platform.system() == "Darwin" else 1024**2)
    except Exception:
        pass
    try:
        import psutil

        info = psutil.Process().memory_info()
        if hasattr(info, "peak_wset"):  # Windows
            return info.peak_wset / 1024**3
        return info.rss / 1024**3
    except Exception:
        return float("nan")
