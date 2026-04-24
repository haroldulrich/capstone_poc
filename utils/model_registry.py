#!/usr/bin/env python3
"""Local model registry -- backup, verify, and manage ML model weights.

Keeps a local copy of model checkpoints so the pipeline doesn't depend on
remote CDNs being available. Tracks model versions, checksums, and which
version is active for each model family.

Storage:
    _models/
      sharp/
        sharp_2572gikvuh.pt        <- backed up from torch hub cache
        sharp_2572gikvuh.sha256    <- integrity checksum
      registry.json                <- index of all registered models

Usage:
    # Back up SHARP model from torch hub cache
    python utils/model_registry.py backup

    # Verify integrity of local models
    python utils/model_registry.py verify

    # List registered models
    python utils/model_registry.py list

    # Get the active checkpoint path (for use in scripts)
    python utils/model_registry.py path sharp

    # Register a manually downloaded model
    python utils/model_registry.py register sharp /path/to/new_model.pt
"""

import hashlib
import json
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "_models"
REGISTRY_PATH = MODELS_DIR / "registry.json"

# Known model sources
KNOWN_MODELS = {
    "sharp": {
        "name": "SHARP",
        "description": "Single-image to 3D Gaussian splat (Apple Research)",
        "default_url": "https://ml-site.cdn-apple.com/models/sharp/sharp_2572gikvuh.pt",
        "torch_hub_cache": Path.home() / ".cache" / "torch" / "hub" / "checkpoints",
        "filename_pattern": "sharp_*.pt",
        "package_version": "0.1",
    },
}


# -- Registry I/O --


def _load_registry() -> Dict:
    """Load or create the registry."""
    if REGISTRY_PATH.exists():
        with open(REGISTRY_PATH) as f:
            return json.load(f)
    return {"models": {}, "last_updated": None}


def _save_registry(registry: Dict):
    """Save the registry."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    registry["last_updated"] = datetime.now().isoformat()
    with open(REGISTRY_PATH, "w") as f:
        json.dump(registry, f, indent=2)


# -- Checksum --


def _sha256(filepath: str, chunk_size: int = 8192) -> str:
    """Compute SHA256 hash of a file."""
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _human_size(n_bytes: int) -> str:
    for unit in ["B", "KB", "MB", "GB"]:
        if n_bytes < 1024:
            return f"{n_bytes:.1f} {unit}" if unit != "B" else f"{n_bytes} {unit}"
        n_bytes /= 1024
    return f"{n_bytes:.1f} TB"


# -- Core operations --


def backup_model(family: str = "sharp") -> Optional[str]:
    """Back up a model from torch hub cache to _models/.

    Args:
        family: Model family name (e.g. "sharp").

    Returns:
        Path to the backed up model, or None if not found.
    """
    if family not in KNOWN_MODELS:
        print(f"Unknown model family: {family}")
        print(f"Known families: {', '.join(KNOWN_MODELS.keys())}")
        return None

    info = KNOWN_MODELS[family]
    cache_dir = info["torch_hub_cache"]
    pattern = info["filename_pattern"]

    # Find model in torch hub cache
    if not cache_dir.exists():
        print(f"Torch hub cache not found: {cache_dir}")
        print(f"Run SHARP once to download the model, then back it up.")
        return None

    matches = sorted(cache_dir.glob(pattern))
    if not matches:
        print(f"No {pattern} files found in {cache_dir}")
        return None

    source = matches[-1]  # latest
    model_dir = MODELS_DIR / family
    model_dir.mkdir(parents=True, exist_ok=True)
    dest = model_dir / source.name

    # Check if already backed up
    if dest.exists():
        source_size = source.stat().st_size
        dest_size = dest.stat().st_size
        if source_size == dest_size:
            print(f"Already backed up: {dest}")
            print(f"  Size: {_human_size(dest_size)}")
            # Still register it if not in registry
            _register_entry(family, dest)
            return str(dest)

    # Copy
    print(f"Backing up {source.name} ({_human_size(source.stat().st_size)})...")
    print(f"  From: {source}")
    print(f"  To:   {dest}")
    t0 = time.perf_counter()
    shutil.copy2(str(source), str(dest))
    elapsed = time.perf_counter() - t0
    print(f"  Copied in {elapsed:.1f}s")

    # Compute and save checksum
    print(f"  Computing SHA256...")
    checksum = _sha256(str(dest))
    checksum_path = dest.with_suffix(".sha256")
    checksum_path.write_text(f"{checksum}  {dest.name}\n")
    print(f"  Checksum: {checksum[:16]}...")

    # Register
    _register_entry(family, dest, checksum=checksum)
    print(f"\n  Backed up and registered: {dest}")
    return str(dest)


def _register_entry(family: str, model_path: Path, checksum: str = None):
    """Add or update a model entry in the registry."""
    registry = _load_registry()

    if family not in registry["models"]:
        registry["models"][family] = {"versions": [], "active": None}

    entry = registry["models"][family]
    filename = model_path.name
    size = model_path.stat().st_size

    # Check if already registered
    for v in entry["versions"]:
        if v["filename"] == filename:
            v["last_verified"] = datetime.now().isoformat()
            if checksum:
                v["sha256"] = checksum
            _save_registry(registry)
            return

    # New version
    version_info = {
        "filename": filename,
        "path": str(model_path),
        "size_bytes": size,
        "size": _human_size(size),
        "sha256": checksum or "",
        "source_url": KNOWN_MODELS.get(family, {}).get("default_url", ""),
        "backed_up": datetime.now().isoformat(),
        "last_verified": datetime.now().isoformat(),
    }
    entry["versions"].append(version_info)

    # Set as active if it's the only one
    if entry["active"] is None:
        entry["active"] = filename

    _save_registry(registry)


def verify_models(family: str = None) -> bool:
    """Verify integrity of backed up models.

    Args:
        family: Model family to verify, or None for all.

    Returns:
        True if all models pass verification.
    """
    registry = _load_registry()
    all_ok = True

    families = [family] if family else list(registry.get("models", {}).keys())

    if not families:
        print("No models registered. Run: python utils/model_registry.py backup")
        return False

    for fam in families:
        fam_data = registry["models"].get(fam)
        if not fam_data:
            print(f"  {fam}: not registered")
            continue

        for v in fam_data["versions"]:
            path = Path(v["path"])
            filename = v["filename"]
            expected_sha = v.get("sha256", "")

            if not path.exists():
                print(f"  {fam}/{filename}: MISSING ({path})")
                all_ok = False
                continue

            actual_size = path.stat().st_size
            if actual_size != v.get("size_bytes", 0):
                print(f"  {fam}/{filename}: SIZE MISMATCH "
                      f"(expected {v.get('size_bytes')}, got {actual_size})")
                all_ok = False
                continue

            if expected_sha:
                print(f"  {fam}/{filename}: computing checksum...", end="", flush=True)
                actual_sha = _sha256(str(path))
                if actual_sha != expected_sha:
                    print(f" CORRUPT (checksum mismatch)")
                    all_ok = False
                    continue
                print(f" OK ({_human_size(actual_size)})")
                v["last_verified"] = datetime.now().isoformat()
            else:
                print(f"  {fam}/{filename}: OK ({_human_size(actual_size)}, no checksum)")

            active = " (active)" if fam_data.get("active") == filename else ""
            print(f"    {active}")

    _save_registry(registry)
    return all_ok


def list_models():
    """Print all registered models."""
    registry = _load_registry()

    if not registry.get("models"):
        print("No models registered.")
        print("\nTo back up SHARP model from torch hub cache:")
        print("  python utils/model_registry.py backup")
        return

    print(f"\n{'=' * 60}")
    print(f"  Local Model Registry")
    print(f"{'=' * 60}")

    for family, data in registry["models"].items():
        info = KNOWN_MODELS.get(family, {})
        print(f"\n  {info.get('name', family)} (v{info.get('package_version', '?')})")
        print(f"  {info.get('description', '')}")

        active = data.get("active")
        for v in data["versions"]:
            marker = " *" if v["filename"] == active else "  "
            verified = v.get("last_verified", "never")[:10]
            print(f"  {marker} {v['filename']}  {v['size']}  "
                  f"verified: {verified}")

        if active:
            active_path = None
            for v in data["versions"]:
                if v["filename"] == active:
                    active_path = v["path"]
            if active_path:
                print(f"\n  Active path: {active_path}")

    print(f"\n  Registry: {REGISTRY_PATH}")
    updated = registry.get("last_updated", "never")[:19]
    print(f"  Last updated: {updated}")
    print()


def get_checkpoint_path(family: str = "sharp") -> Optional[str]:
    """Get the path to the active checkpoint for a model family.

    Returns None if no model is registered (will fall back to CDN download).
    """
    registry = _load_registry()
    fam_data = registry.get("models", {}).get(family)
    if not fam_data:
        return None

    active = fam_data.get("active")
    if not active:
        return None

    for v in fam_data["versions"]:
        if v["filename"] == active:
            path = Path(v["path"])
            if path.exists():
                return str(path)

    return None


def register_model(family: str, model_path: str) -> str:
    """Register a manually provided model file.

    Copies to _models/<family>/, computes checksum, adds to registry.
    """
    source = Path(model_path)
    if not source.exists():
        print(f"Model file not found: {model_path}")
        sys.exit(1)

    model_dir = MODELS_DIR / family
    model_dir.mkdir(parents=True, exist_ok=True)
    dest = model_dir / source.name

    if not dest.exists() or dest.resolve() != source.resolve():
        print(f"Copying {source.name} to {model_dir}/...")
        shutil.copy2(str(source), str(dest))

    checksum = _sha256(str(dest))
    checksum_path = dest.with_suffix(".sha256")
    checksum_path.write_text(f"{checksum}  {dest.name}\n")

    _register_entry(family, dest, checksum=checksum)

    # Set as active
    registry = _load_registry()
    registry["models"][family]["active"] = dest.name
    _save_registry(registry)

    print(f"Registered and activated: {dest}")
    print(f"  SHA256: {checksum[:16]}...")
    print(f"  Size: {_human_size(dest.stat().st_size)}")
    return str(dest)


# -- CLI --


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Local model registry -- backup, verify, and manage ML weights",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Commands:
  backup              Back up model from torch hub cache to _models/
  verify              Verify integrity of backed up models
  list                List all registered models
  path <family>       Print the active checkpoint path
  register <family> <path>   Register a manually downloaded model
""",
    )
    parser.add_argument("command", nargs="?", default="list",
                        choices=["backup", "verify", "list", "path", "register"],
                        help="Command to run")
    parser.add_argument("args", nargs="*", help="Command arguments")

    args = parser.parse_args()

    if args.command == "backup":
        family = args.args[0] if args.args else "sharp"
        backup_model(family)

    elif args.command == "verify":
        family = args.args[0] if args.args else None
        ok = verify_models(family)
        sys.exit(0 if ok else 1)

    elif args.command == "list":
        list_models()

    elif args.command == "path":
        family = args.args[0] if args.args else "sharp"
        path = get_checkpoint_path(family)
        if path:
            print(path)
        else:
            print(f"No active model for '{family}'. Run: python utils/model_registry.py backup")
            sys.exit(1)

    elif args.command == "register":
        if len(args.args) < 2:
            print("Usage: python utils/model_registry.py register <family> <path>")
            sys.exit(1)
        register_model(args.args[0], args.args[1])


if __name__ == "__main__":
    main()
