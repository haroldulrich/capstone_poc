#!/usr/bin/env python3
"""
Preflight check module for GPU-intensive runners.
Helpful for analyzing runtime environment if a run fails or causes a kernel panic.

Captures a system snapshot + runner config before execution, saves it to
_runner_logs/ as JSON, and returns a go/no-go decision.  Any runner can
call run_preflight() to get structured, comparable logs across runs.
"""

import json
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

from system_health import (
    PRESSURE_LEVELS,
    SWAP_WARN_GB,
    THERMAL_WARN_LEVELS,
    _print_recovery_guidance,
    _run,
    get_memory_pressure,
    get_swap_usage_gb,
    get_thermal_state,
)

LOG_DIR = Path(__file__).resolve().parent.parent / "_runner_logs"


@dataclass
class PreflightSnapshot:
    # Identity
    runner_name: str
    timestamp: str

    # System state
    memory_pressure: str
    swap_used_gb: float
    thermal_state: str

    # Hardware context
    total_ram_gb: float
    cpu_brand: str
    gpu_cores: int | None

    # Activity
    top_processes: list[dict] = field(default_factory=list)

    # Runner config
    runner_config: dict = field(default_factory=dict)

    # Decision
    healthy: bool = True
    warnings: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Hardware helpers
# ---------------------------------------------------------------------------

def _get_total_ram_gb() -> float:
    out = _run(["sysctl", "-n", "hw.memsize"])
    try:
        return int(out.strip()) / (1024 ** 3)
    except (ValueError, AttributeError):
        return 0.0


def _get_cpu_brand() -> str:
    out = _run(["sysctl", "-n", "machdep.cpu.brand_string"])
    return out.strip() or "unknown"


def _get_gpu_cores() -> int | None:
    out = _run(
        ["system_profiler", "SPDisplaysDataType", "-json"],
        timeout=15,
    )
    try:
        data = json.loads(out)
        gpu_info = data["SPDisplaysDataType"][0]
        cores = gpu_info.get("sppci_cores") or gpu_info.get("gpu_cores")
        if cores is not None:
            return int(str(cores).split()[0])
    except (json.JSONDecodeError, KeyError, IndexError, ValueError, TypeError):
        pass
    return None


def _get_top_processes(n: int = 5) -> list[dict]:
    out = _run(["ps", "-eo", "pid,rss,comm", "-r"])
    procs = []
    for line in out.splitlines()[1:]:  # skip header
        parts = line.split(None, 2)
        if len(parts) < 3:
            continue
        try:
            pid = int(parts[0])
            rss_kb = int(parts[1])
            name = parts[2].strip().rsplit("/", 1)[-1]
            procs.append({"name": name, "pid": pid, "rss_mb": round(rss_kb / 1024, 1)})
        except (ValueError, IndexError):
            continue
        if len(procs) >= n:
            break
    return procs


# ---------------------------------------------------------------------------
# Core
# ---------------------------------------------------------------------------

def run_preflight(runner_name: str, runner_config: dict | None = None) -> PreflightSnapshot:
    """Gather system snapshot, evaluate health, save log, print summary."""
    mem = get_memory_pressure()
    swap_gb = get_swap_usage_gb()
    thermal = get_thermal_state()
    mem_level = mem["level"]

    warnings: list[str] = []
    if PRESSURE_LEVELS.get(mem_level, 0) >= 1:
        warnings.append(f"Memory pressure is {mem_level}")
    if swap_gb >= SWAP_WARN_GB:
        warnings.append(f"Swap usage is {swap_gb:.1f} GB (threshold: {SWAP_WARN_GB:.0f} GB)")
    if thermal in THERMAL_WARN_LEVELS:
        warnings.append(f"Thermal state is {thermal}")

    snapshot = PreflightSnapshot(
        runner_name=runner_name,
        timestamp=datetime.now().strftime("%Y-%m-%dT%H:%M:%S"),
        memory_pressure=mem_level,
        swap_used_gb=round(swap_gb, 2),
        thermal_state=thermal,
        total_ram_gb=round(_get_total_ram_gb(), 1),
        cpu_brand=_get_cpu_brand(),
        gpu_cores=_get_gpu_cores(),
        top_processes=_get_top_processes(),
        runner_config=runner_config or {},
        healthy=len(warnings) == 0,
        warnings=warnings,
    )

    save_snapshot(snapshot)
    _print_summary(snapshot)
    return snapshot


def save_snapshot(snapshot: PreflightSnapshot) -> Path:
    """Serialize snapshot to JSON in _runner_logs/."""
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    ts = snapshot.timestamp.replace(":", "").replace("-", "")
    filename = f"{snapshot.runner_name}_{ts}.json"
    path = LOG_DIR / filename
    path.write_text(json.dumps(asdict(snapshot), indent=2) + "\n")
    return path


def _print_summary(snapshot: PreflightSnapshot) -> None:
    """Print the health-check box (same style as system_health.py)."""
    print(f"{'-' * 52}")
    print(f"  Preflight Check -- {snapshot.runner_name}")
    print(f"{'-' * 52}")
    print(f"  Memory pressure : {snapshot.memory_pressure.upper():<10}  (normal is OK)")
    print(f"  Swap in use     : {snapshot.swap_used_gb:.1f} GB      (< {SWAP_WARN_GB:.0f} GB is OK)")
    print(f"  Thermal state   : {snapshot.thermal_state:<10}  (nominal is OK)")
    print(f"  RAM             : {snapshot.total_ram_gb:.0f} GB   CPU: {snapshot.cpu_brand}")
    if snapshot.gpu_cores is not None:
        print(f"  GPU cores       : {snapshot.gpu_cores}")
    print(f"{'-' * 52}")

    if snapshot.healthy:
        print("  Status: All clear -- safe to run.\n")
    else:
        for w in snapshot.warnings:
            print(f"  !  {w}")
        print()


def prompt_if_unhealthy(snapshot: PreflightSnapshot) -> bool:
    """Interactive prompt when system is stressed. Returns True to proceed."""
    if snapshot.healthy:
        return True

    print("  Running a heavy GPU workload in this state risks a")
    print("  macOS kernel panic (watchdog timeout).\n")

    if not sys.stdin.isatty():
        print("  Non-interactive session -- aborting to be safe.")
        _print_recovery_guidance()
        return False

    try:
        answer = input("  Continue anyway? [y/N] ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        answer = ""

    if answer in ("y", "yes"):
        print()
        return True

    _print_recovery_guidance()
    return False


def save_postflight(
    runner_name: str,
    preflight_snapshot: PreflightSnapshot,
    results: dict,
    elapsed_s: float = 0.0,
) -> Path:
    """Save a postflight log combining preflight snapshot + run results.

    Args:
        runner_name: Same name used for preflight.
        preflight_snapshot: The PreflightSnapshot from before the run.
        results: Dict of run results (coverage report, camera count, etc).
        elapsed_s: Total elapsed time in seconds.

    Returns:
        Path to saved JSON log file.
    """
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%dT%H%M%S")
    filename = f"{runner_name}_postflight_{ts}.json"
    path = LOG_DIR / filename

    log = {
        "runner_name": runner_name,
        "preflight": asdict(preflight_snapshot),
        "results": results,
        "elapsed_s": round(elapsed_s, 1),
        "timestamp": datetime.now().strftime("%Y-%m-%dT%H:%M:%S"),
    }
    path.write_text(json.dumps(log, indent=2, default=str) + "\n")
    print(f"\nPostflight log saved -> {path}")
    return path


if __name__ == "__main__":
    snapshot = run_preflight("preflight_test", {"mode": "dry_run"})
    print(f"Healthy: {snapshot.healthy}")
    if not prompt_if_unhealthy(snapshot):
        sys.exit(1)
