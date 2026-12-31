"""Opt-in placement for a fresh, dedicated Linux worker."""

import os
import sys
from pathlib import Path

from ._validation import MAX_THREADS, bounded_int


def pin_cores(count: int) -> frozenset[int]:
    """Pin this worker before importing numerical libraries or starting threads."""
    bounded_int(count, "cores", MAX_THREADS)
    if sys.platform != "linux" or not hasattr(os, "sched_setaffinity"):
        raise ValueError(
            "Strict placement requires Linux. Use --threads for a thread budget."
        )
    if (
        "ctranslate2" in sys.modules
        or "numpy" in sys.modules
        or len(list(Path("/proc/self/task").iterdir())) != 1
    ):
        raise RuntimeError(
            "Pin cores at worker startup before native imports or other threads."
        )
    allowed = os.sched_getaffinity(0)
    representatives = {}
    for cpu in sorted(allowed):
        topology = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
        siblings = (topology / "thread_siblings_list").read_text().strip()
        if not siblings:
            raise RuntimeError("Linux did not report physical core topology.")
        representatives.setdefault(siblings, cpu)
    if count > len(representatives):
        raise ValueError(f"Only {len(representatives)} distinct cores are available.")
    selected = set(list(representatives.values())[:count])
    os.sched_setaffinity(0, selected)
    if os.sched_getaffinity(0) != selected:
        os.sched_setaffinity(0, allowed)
        raise RuntimeError("Could not apply the requested CPU affinity.")

    # Inherited OpenMP policies can otherwise move new threads outside the mask.
    for name in ("OMP_PLACES", "GOMP_CPU_AFFINITY", "KMP_AFFINITY", "KMP_HW_SUBSET"):
        os.environ.pop(name, None)
    os.environ["OMP_PROC_BIND"] = "false"
    return frozenset(selected)
