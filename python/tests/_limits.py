"""Resource limits for the self-tests: run on 2 of the CPUs (≤ 50–75 % of a 4-core PC) at below-normal priority, so
the PC stays usable. Child processes (scikit-learn / joblib workers) inherit the affinity. Windows only; elsewhere a
no-op."""
from __future__ import annotations

import os
import sys


def limit_cpu(n_cpus: int = 2) -> str:
    if sys.platform != "win32":
        return "CPU limit: not on Windows (unchanged)"
    try:
        import ctypes
        total = os.cpu_count() or 4
        n = max(1, min(n_cpus, total - 1 if total > 1 else 1))
        mask = (1 << n) - 1
        k32 = ctypes.windll.kernel32
        h = k32.GetCurrentProcess()
        k32.SetProcessAffinityMask(h, mask)
        k32.SetPriorityClass(h, 0x00004000)          # BELOW_NORMAL_PRIORITY_CLASS
        os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(n))
        os.environ.setdefault("OMP_NUM_THREADS", str(n))
        return f"CPU limit: {n} of {total} CPUs, below-normal priority"
    except Exception as exc:  # noqa: BLE001
        return f"CPU limit not applied: {exc}"
