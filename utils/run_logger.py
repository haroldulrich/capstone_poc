"""Unified run logger -- one log per pipeline run in _runner_logs/.

Every runner calls ``log_run()`` to produce a single timestamped JSON
capturing config, results, PLY output stats, inlined result files, and
optional system health.  This replaces the split between lightweight
``log_run`` and heavyweight preflight/postflight patterns.

Usage from runners::

    from utils.run_logger import log_run
    log_run("mesh_from_images",
            results={"n_accepted": 15, "elapsed_s": 42.1},
            config={"stationary": True},
            output_dir="_mesh_from_images_output",
            result_files=["quality_report.json", "room_legend.json"],
            system_health=True)

CLI::

    # Unified history across all runners
    python utils/run_logger.py --history

    # Filter by runner
    python utils/run_logger.py --history --runner mesh_from_images

    # Compare two runs
    python utils/run_logger.py --compare LOG_A.json LOG_B.json
"""

import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional


# -- PLY inspection --


def inspect_outputs(output_dir: str) -> Dict[str, Dict]:
    """Inspect all PLY files in an output directory.

    Returns a dict of ``{filename: ply_stats}`` suitable for embedding in a
    run log.  Imported lazily so runners that don't produce PLY outputs pay
    no cost.
    """
    out = Path(output_dir)
    if not out.is_dir():
        return {}

    plys = sorted(out.glob("*.ply"))
    if not plys:
        return {}

    try:
        from utils.ply_inspect import inspect_ply
    except ImportError:
        return {}

    results = {}
    for ply in plys:
        info = inspect_ply(str(ply))
        info.pop("path", None)
        info.pop("properties", None)
        results[ply.name] = info

    return results


# -- Result file inlining --


def _collect_result_files(
    output_dir: str,
    result_files: List[str],
) -> Dict[str, Dict]:
    """Read JSON result files from the output directory and return their contents.

    Args:
        output_dir: Base directory to resolve relative paths against.
        result_files: List of filenames or paths (relative to output_dir or
            absolute) to inline.

    Returns:
        ``{filename: parsed_json}`` for each file found.
    """
    collected = {}
    base = Path(output_dir)

    for rf in result_files:
        path = Path(rf)
        # Resolve relative paths against output_dir
        if not path.is_absolute():
            path = base / path
        if not path.exists():
            continue
        try:
            with open(path) as f:
                data = json.load(f)
            collected[path.name] = data
        except (json.JSONDecodeError, OSError):
            continue

    return collected


# -- System health capture --


def _capture_system_health() -> Dict:
    """Capture lightweight system health snapshot.

    Returns a dict with memory pressure, swap, thermal state, and RAM.
    Fails gracefully on non-macOS or if system_health is unavailable.
    """
    try:
        from system_health import (
            get_memory_pressure,
            get_swap_usage_gb,
            get_thermal_state,
        )
        mem = get_memory_pressure()
        return {
            "memory_pressure": mem.get("level", "unknown"),
            "swap_used_gb": round(get_swap_usage_gb(), 2),
            "thermal_state": get_thermal_state(),
        }
    except (ImportError, Exception):
        return {}


# -- Core log_run --


def log_run(
    runner_name: str,
    results: Dict,
    log_dir: str = "_runner_logs",
    config: Optional[Dict] = None,
    output_dir: Optional[str] = None,
    result_files: Optional[List[str]] = None,
    system_health: bool = False,
):
    """Save a unified run log to _runner_logs/.

    Args:
        runner_name: Runner identifier (e.g. ``"mesh_from_images"``).
        results: Primary results dict.
        log_dir: Directory for log files.
        config: Runner config/args.
        output_dir: If set, PLY files are inspected and result_files are
            resolved relative to this directory.
        result_files: JSON filenames in output_dir to inline into the log
            (e.g. ``["quality_report.json", "room_legend.json"]``).
        system_health: If True, capture memory/thermal/swap snapshot.

    Returns:
        Path to saved log file.
    """
    log_path = Path(log_dir)
    log_path.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%dT%H%M%S")
    filename = f"{runner_name}_{timestamp}.json"

    log_data = {
        "runner": runner_name,
        "timestamp": datetime.now().isoformat(),
        "config": config or {},
        "results": results,
    }

    # Auto-inspect PLY outputs
    if output_dir:
        ply_stats = inspect_outputs(output_dir)
        if ply_stats:
            log_data["ply_outputs"] = ply_stats

    # Inline JSON result files
    if output_dir and result_files:
        inlined = _collect_result_files(output_dir, result_files)
        if inlined:
            log_data["result_files"] = inlined

    # System health snapshot
    if system_health:
        health = _capture_system_health()
        if health:
            log_data["system_health"] = health

    filepath = str(log_path / filename)
    with open(filepath, "w") as f:
        json.dump(log_data, f, indent=2, default=str)

    return filepath


# -- Comparison --


def compare_runs(log_a_path: str, log_b_path: str) -> List[str]:
    """Compare two run logs -- PLY outputs, result files, and config.

    Returns human-readable diff lines highlighting regressions or changes.
    """
    with open(log_a_path) as f:
        a = json.load(f)
    with open(log_b_path) as f:
        b = json.load(f)

    diffs: List[str] = []

    ts_a = a.get("timestamp", "?")[:19]
    ts_b = b.get("timestamp", "?")[:19]
    diffs.append(f"Comparing: {a.get('runner', '?')} {ts_a} -> {b.get('runner', '?')} {ts_b}")
    diffs.append("")

    # PLY output comparison
    plys_a = a.get("ply_outputs", {})
    plys_b = b.get("ply_outputs", {})

    if plys_a or plys_b:
        diffs.append("PLY Outputs:")
        diffs.extend(_compare_ply_sections(plys_a, plys_b))
        diffs.append("")

    # Result file comparison
    rf_a = a.get("result_files", {})
    rf_b = b.get("result_files", {})

    if rf_a or rf_b:
        diffs.append("Result Files:")
        diffs.extend(_compare_result_files(rf_a, rf_b))
        diffs.append("")

    # Results comparison (top-level numeric fields)
    res_a = a.get("results", {})
    res_b = b.get("results", {})
    res_diffs = _compare_numeric_dicts(res_a, res_b, prefix="  ")
    if res_diffs:
        diffs.append("Results:")
        diffs.extend(res_diffs)
        diffs.append("")

    if len(diffs) <= 3:
        diffs.append("  No differences detected.")

    return diffs


def _compare_ply_sections(plys_a: Dict, plys_b: Dict) -> List[str]:
    """Compare PLY output stats between two logs."""
    diffs: List[str] = []
    all_files = sorted(set(list(plys_a.keys()) + list(plys_b.keys())))

    for fname in all_files:
        sa = plys_a.get(fname)
        sb = plys_b.get(fname)

        if sa and not sb:
            diffs.append(f"  {fname}: REMOVED (was {sa.get('n_vertices', '?')} verts)")
            continue
        if sb and not sa:
            diffs.append(f"  {fname}: NEW ({sb.get('n_vertices', '?')} verts)")
            continue

        prefix = f"  {fname}:"

        # Vertex count
        va, vb = sa.get("n_vertices", 0), sb.get("n_vertices", 0)
        if va and vb and va != vb:
            pct = 100 * (vb - va) / va
            diffs.append(f"{prefix} vertices {va:,} -> {vb:,} ({pct:+.1f}%)")

        # Color loss
        ca, cb = sa.get("has_color", False), sb.get("has_color", False)
        if ca and not cb:
            diffs.append(f"{prefix} COLORS LOST (had colors, now plain)")
        elif not ca and cb:
            diffs.append(f"{prefix} colors added")

        # Unique color count
        csa = (sa.get("color_stats") or {}).get("n_unique_colors", 0)
        csb = (sb.get("color_stats") or {}).get("n_unique_colors", 0)
        if csa and csb and abs(csa - csb) > max(csa, csb) * 0.2:
            diffs.append(f"{prefix} unique colors {csa} -> {csb}")

        # Annotation features
        fa = set((sa.get("color_stats") or {}).get("detected_features", []))
        fb = set((sb.get("color_stats") or {}).get("detected_features", []))
        for feat in (fa - fb):
            diffs.append(f"{prefix} LOST feature: {feat}")
        for feat in (fb - fa):
            diffs.append(f"{prefix} gained feature: {feat}")

        # Dimension changes (>10%)
        for dim in ["width", "depth", "height"]:
            da, db = sa.get(dim, 0), sb.get(dim, 0)
            if da and db and abs(da - db) > da * 0.1:
                diffs.append(f"{prefix} {dim} {da:.2f} -> {db:.2f}")

    return diffs


def _compare_result_files(rf_a: Dict, rf_b: Dict) -> List[str]:
    """Compare inlined result files between two logs."""
    diffs: List[str] = []
    all_files = sorted(set(list(rf_a.keys()) + list(rf_b.keys())))

    for fname in all_files:
        da = rf_a.get(fname)
        db = rf_b.get(fname)

        if da and not db:
            diffs.append(f"  {fname}: REMOVED from output")
            continue
        if db and not da:
            diffs.append(f"  {fname}: NEW in output")
            continue

        # Compare key numeric fields
        if isinstance(da, dict) and isinstance(db, dict):
            sub_diffs = _compare_nested(da, db, fname)
            diffs.extend(sub_diffs)

    return diffs


def _compare_nested(da: Dict, db: Dict, fname: str, path: str = "") -> List[str]:
    """Recursively compare nested dicts, reporting numeric changes."""
    diffs: List[str] = []

    for key in sorted(set(list(da.keys()) + list(db.keys()))):
        va = da.get(key)
        vb = db.get(key)
        full_key = f"{path}.{key}" if path else key

        if isinstance(va, (int, float)) and isinstance(vb, (int, float)):
            if va != 0 and abs(vb - va) > abs(va) * 0.05:
                diffs.append(f"  {fname}: {full_key} {va} -> {vb}")
        elif isinstance(va, dict) and isinstance(vb, dict):
            diffs.extend(_compare_nested(va, vb, fname, full_key))

    return diffs


def _compare_numeric_dicts(da: Dict, db: Dict, prefix: str = "") -> List[str]:
    """Compare top-level numeric values between two results dicts."""
    diffs: List[str] = []
    for key in sorted(set(list(da.keys()) + list(db.keys()))):
        va = da.get(key)
        vb = db.get(key)
        if isinstance(va, (int, float)) and isinstance(vb, (int, float)):
            if va != vb:
                diffs.append(f"{prefix}{key}: {va} -> {vb}")
    return diffs


# Keep old name as alias for backwards compatibility
compare_ply_outputs = compare_runs


# -- History viewer --


def show_history(
    log_dir: str = "_runner_logs",
    runner_filter: Optional[str] = None,
    limit: int = 30,
):
    """Print a unified timeline of all runs.

    Args:
        log_dir: Directory containing log JSONs.
        runner_filter: If set, only show logs from this runner.
        limit: Maximum number of entries to show.
    """
    log_path = Path(log_dir)
    if not log_path.is_dir():
        print(f"No log directory found at {log_dir}")
        return

    logs = sorted(log_path.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)

    # Parse and filter
    entries = []
    for lf in logs:
        try:
            with open(lf) as f:
                data = json.load(f)
        except (json.JSONDecodeError, OSError):
            continue

        runner = data.get("runner") or data.get("runner_name", "?")

        # Skip preflight-only logs (no results key)
        if "results" not in data and "healthy" in data:
            continue

        if runner_filter and runner != runner_filter:
            continue

        entries.append((lf.name, data, runner))
        if len(entries) >= limit:
            break

    if not entries:
        print(f"No run logs found in {log_dir}"
              + (f" for runner '{runner_filter}'" if runner_filter else ""))
        return

    # Print table
    print(f"\n{'Timestamp':<22} {'Runner':<22} {'Key Stats':<35} {'PLY Outputs'}")
    print("-" * 100)

    for fname, data, runner in entries:
        ts = data.get("timestamp", "?")[:19]
        results = data.get("results", {})

        # Extract key stats
        stats_parts = []
        if "elapsed_s" in results:
            stats_parts.append(f"{results['elapsed_s']}s")
        if "n_accepted" in results:
            stats_parts.append(f"{results['n_accepted']} accepted")
        if "n_floors" in (data.get("results") or {}):
            stats_parts.append(f"{results['n_floors']} floors")
        if "mode" in results:
            stats_parts.append(results["mode"])
        if "error" in results:
            stats_parts.append("ERROR")
        stats = ", ".join(stats_parts) if stats_parts else "-"

        # PLY summary
        plys = data.get("ply_outputs", {})
        if plys:
            total_verts = sum(p.get("n_vertices", 0) for p in plys.values())
            n_colored = sum(1 for p in plys.values() if p.get("has_color"))
            ply_summary = f"{len(plys)} files, {total_verts:,} verts"
            if n_colored:
                ply_summary += f", {n_colored} colored"
        else:
            ply_summary = "-"

        print(f"{ts:<22} {runner:<22} {stats:<35} {ply_summary}")

    print(f"\n{len(entries)} runs shown"
          + (f" (filtered: {runner_filter})" if runner_filter else "")
          + f" from {log_dir}/\n")


# -- CLI --


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Unified run log viewer -- history and comparison across all runners",
    )
    parser.add_argument("--history", action="store_true",
                        help="Show run history timeline")
    parser.add_argument("--runner", type=str, default=None,
                        help="Filter history by runner name")
    parser.add_argument("--limit", type=int, default=30,
                        help="Max entries to show (default: 30)")
    parser.add_argument("--compare", nargs=2, metavar="LOG",
                        help="Compare two run log files")
    parser.add_argument("--log-dir", default="_runner_logs",
                        help="Log directory (default: _runner_logs)")

    args = parser.parse_args()

    if args.compare:
        diffs = compare_runs(args.compare[0], args.compare[1])
        for line in diffs:
            print(line)
        return

    if args.history:
        show_history(args.log_dir, args.runner, args.limit)
        return

    parser.print_help()


if __name__ == "__main__":
    main()
