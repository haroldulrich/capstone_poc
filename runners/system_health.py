"""
System health check for GPU-intensive runners.

Checks memory pressure, swap usage, and thermal state before launching
heavy Metal/MPS workloads that can starve the CPU watchdog and cause
kernel panics on Apple Silicon.
"""

import subprocess
import sys


# --- Thresholds (macOS Apple Silicon) ---

# memory_pressure reports: "The system has N free pages" or a level.
# We check the textual level: normal / warn / critical.
PRESSURE_LEVELS = {"normal": 0, "warn": 1, "critical": 2}

# Swap: macOS usually keeps swap low; >2 GB indicates pressure.
SWAP_WARN_GB = 2.0

# Thermal: nominal / fair / serious / critical
THERMAL_WARN_LEVELS = {"serious", "critical"}


def _run(cmd: list[str], timeout: int = 10) -> str:
    """Run a command and return stdout, or empty string on failure."""
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return r.stdout
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, FileNotFoundError):
        return ""


def get_memory_pressure() -> dict:
    """Return memory pressure level and page counts."""
    out = _run(["memory_pressure"])
    level = "unknown"
    for line in out.splitlines():
        low = line.lower()
        if "system-wide memory free percentage" in low:
            # e.g. "System-wide memory free percentage: 45%"
            try:
                pct = int(low.split(":")[1].strip().rstrip("%"))
                if pct > 20:
                    level = "normal"
                elif pct > 5:
                    level = "warn"
                else:
                    level = "critical"
            except (ValueError, IndexError):
                pass
        if "the system memory pressure level is" in low:
            for lv in ("normal", "warn", "critical"):
                if lv in low:
                    level = lv
                    break
    return {"level": level, "raw": out.strip()[:300]}


def get_swap_usage_gb() -> float:
    """Return current swap usage in GB via sysctl."""
    out = _run(["sysctl", "vm.swapusage"])
    # e.g. "vm.swapusage: total = 2048.00M  used = 512.00M  free = 1536.00M"
    for part in out.split():
        if part.endswith("M") and "used" not in out[:out.index(part)]:
            continue
    # simpler: parse "used = <val>M"
    try:
        idx = out.index("used =")
        token = out[idx:].split()[2]
        val = float(token.rstrip("M.,"))
        return val / 1024
    except (ValueError, IndexError):
        return 0.0


def get_thermal_state() -> str:
    """Return thermal pressure: nominal, fair, serious, or critical."""
    out = _run(["pmset", "-g", "therm"])
    for line in out.splitlines():
        low = line.lower()
        if "cpu_scheduler_limit" in low or "speed_limit" in low:
            # If speed_limit < 100 the system is thermally throttled
            try:
                val = int(low.split("=")[-1].strip())
                if val >= 90:
                    return "nominal"
                elif val >= 70:
                    return "fair"
                elif val >= 50:
                    return "serious"
                else:
                    return "critical"
            except (ValueError, IndexError):
                pass
    return "nominal"


def check_system_health(runner_name: str = "runner") -> bool:
    """Run pre-flight health check. Returns True if safe to proceed.

    Prints a stress summary, and if conditions are degraded, prompts the
    user before continuing. Returns False only if the user declines.
    """
    mem = get_memory_pressure()
    swap_gb = get_swap_usage_gb()
    thermal = get_thermal_state()

    mem_level = mem["level"]
    stressed = (
        PRESSURE_LEVELS.get(mem_level, 0) >= 1
        or swap_gb >= SWAP_WARN_GB
        or thermal in THERMAL_WARN_LEVELS
    )

    # --- Always print the summary ---
    print(f"{'-' * 52}")
    print(f"  System Health Check -- {runner_name}")
    print(f"{'-' * 52}")
    print(f"  Memory pressure : {mem_level.upper():<10}  (normal is OK)")
    print(f"  Swap in use     : {swap_gb:.1f} GB      (< {SWAP_WARN_GB:.0f} GB is OK)")
    print(f"  Thermal state   : {thermal:<10}  (nominal is OK)")
    print(f"{'-' * 52}")

    if not stressed:
        print("  Status: All clear -- safe to run.\n")
        return True

    # --- Warn and prompt ---
    print("  !  System is under stress. Running a heavy GPU workload")
    print("  in this state risks a macOS kernel panic (watchdog timeout).\n")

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


def _print_recovery_guidance():
    """Print tips for returning the system to healthy conditions."""
    print()
    print("  How to reduce system stress before retrying:")
    print("  ---------------------------------------------")
    print("  1. Close GPU-heavy apps (browsers with many tabs, Preview")
    print("     with large images, Xcode, Simulator, games).")
    print("  2. Quit unused apps to free memory -- check Activity Monitor")
    print("     -> Memory tab, sort by Memory to find the biggest users.")
    print("  3. If swap is high, the fastest fix is a restart -- swap")
    print("     won't fully release until processes exit.")
    print("  4. If the Mac feels warm, let it cool for a few minutes")
    print("     with the lid open and no heavy tasks running.")
    print("  5. After cleanup, verify with:")
    print("       memory_pressure        (should say 'normal')")
    print("       sysctl vm.swapusage    (used should be < 2 GB)")
    print("       pmset -g therm         (speed_limit should be 100)")
    print()
