#!/usr/bin/env python3
"""Universal ASCII Sanitizer v2.

Improvements over v1 (`make_universal_ascii.py`):
  1. Applies a Unicode->ASCII replacement map FIRST (em-dash -> "--",
     smart quotes -> straight, ellipsis -> "...", etc.) so semantically
     meaningful punctuation in .md / .txt files degrades gracefully
     instead of being silently deleted.
  2. Defaults to a broad text-file extension set (.py .md .json .txt
     .sh .swift .toml .yml .yaml .cfg .ini .html .css .js).
  3. Skips known binary extensions (.ply .png .jpg .stl .pyc .zip ...)
     so pointing at a tree won't corrupt them.
  4. Skips its own backup files, __pycache__, .git, .venv, etc.
  5. --yes / --non-interactive for unattended runs.
  6. --dry-run to preview without mutating.
  7. --report writes a JSON audit trail.
  8. Backups mirror the source tree under a single timestamped dir
     (cleaner than _backup_<ts> siblings polluting every directory).

CLI:
    python3 utils/make_universal_ascii_v2.py <path> [flags]

Flags:
    --ext .py,.md,...     Comma-separated list of extensions to scan.
                          Default: a broad text-file set.
    --skip-ext .ply,...   Extensions to never touch even if matched.
    --exclude pattern,... Glob-style path fragments to skip.
    --yes                 Skip per-file y/n prompt.
    --dry-run             Report only; don't modify files.
    --report PATH         Write JSON audit trail to PATH.
    --no-backup           Don't create backups (use with care).
    --backup-dir PATH     Override backup root (default: <path>/.ascii_backups/<ts>).
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path
from typing import Iterable


# ---------------------------------------------------------------------------
# Unicode -> ASCII replacement map. Applied BEFORE byte-level filtering so
# meaningful punctuation degrades to a sensible ASCII equivalent rather than
# being silently dropped.
# ---------------------------------------------------------------------------

REPLACEMENTS: dict[str, str] = {
    # Punctuation
    "\u2010": "-",     # hyphen
    "\u2011": "-",     # non-breaking hyphen
    "\u2012": "-",     # figure dash
    "\u2013": "-",     # en dash
    "\u2014": "--",    # em dash
    "\u2015": "--",    # horizontal bar
    "\u2018": "'",     # left single quote
    "\u2019": "'",     # right single quote
    "\u201A": "'",     # single low-9 quote
    "\u201B": "'",     # single high-reversed-9 quote
    "\u201C": '"',     # left double quote
    "\u201D": '"',     # right double quote
    "\u201E": '"',     # double low-9 quote
    "\u201F": '"',     # double high-reversed-9 quote
    "\u2022": "-",     # bullet
    "\u2023": ">",     # triangular bullet
    "\u2024": ".",     # one dot leader
    "\u2025": "..",    # two dot leader
    "\u2026": "...",   # ellipsis
    "\u2032": "'",     # prime
    "\u2033": '"',     # double prime
    "\u00A0": " ",     # non-breaking space
    "\u202F": " ",     # narrow no-break space
    "\u200B": "",      # zero-width space
    "\u200C": "",      # zero-width non-joiner
    "\u200D": "",      # zero-width joiner
    "\uFEFF": "",      # byte-order mark
    # Math / symbols commonly appearing in code comments
    "\u00B0": " deg",  # degree sign
    "\u00B1": "+/-",   # plus-minus
    "\u00B2": "^2",    # superscript 2
    "\u00B3": "^3",    # superscript 3
    "\u00B7": "*",     # middle dot
    "\u00D7": "x",     # multiplication sign
    "\u00F7": "/",     # division sign
    "\u2192": "->",    # rightwards arrow
    "\u2190": "<-",    # leftwards arrow
    "\u2194": "<->",   # left-right arrow
    "\u21D2": "=>",    # rightwards double arrow
    "\u2264": "<=",    # less-than or equal
    "\u2265": ">=",    # greater-than or equal
    "\u2260": "!=",    # not equal
    "\u2248": "~=",    # almost equal
    "\u00B5": "u",     # micro sign
    "\u03BC": "u",     # Greek mu (often used as micro)
    "\u00A9": "(c)",   # copyright
    "\u00AE": "(R)",   # registered
    "\u2122": "(TM)",  # trademark
    # Common emoji used as status markers
    "\u2705": "[OK]",
    "\u274C": "[X]",
    "\u26A0": "!",
    "\u2139": "[i]",
    "\u2714": "[OK]",
    "\u2716": "[X]",
    "\u2728": "*",
    "\u2733": "*",
    "\u2734": "*",
    # Box-drawing -- collapse to ASCII approximations
    "\u2500": "-",
    "\u2502": "|",
    "\u250C": "+",
    "\u2510": "+",
    "\u2514": "+",
    "\u2518": "+",
    "\u251C": "+",
    "\u2524": "+",
    "\u252C": "+",
    "\u2534": "+",
    "\u253C": "+",
    "\u2550": "=",
    "\u2551": "|",
    "\u2554": "+",
    "\u2557": "+",
    "\u255A": "+",
    "\u255D": "+",
    "\u2560": "+",
    "\u2563": "+",
    "\u2566": "+",
    "\u2569": "+",
    "\u256C": "+",
    "\u25A0": "*",
    "\u25CB": "o",
    "\u25CF": "*",
    "\u25B6": ">",
    "\u25C0": "<",
    "\u25B2": "^",
    "\u25BC": "v",
}


DEFAULT_TEXT_EXTS = {
    ".py", ".md", ".json", ".txt", ".sh", ".swift", ".toml",
    ".yml", ".yaml", ".cfg", ".ini", ".html", ".css", ".js",
    ".rst", ".env.example", ".gitignore", ".dockerignore",
}

DEFAULT_BINARY_EXTS = {
    ".ply", ".png", ".jpg", ".jpeg", ".gif", ".bmp", ".tiff",
    ".stl", ".obj", ".glb", ".gltf",
    ".pyc", ".pyo", ".pyd", ".so", ".dylib", ".dll", ".a",
    ".zip", ".tar", ".gz", ".bz2", ".xz", ".7z",
    ".bin", ".dat", ".npy", ".npz", ".pkl", ".pickle",
    ".mp3", ".mp4", ".mov", ".avi", ".wav", ".m4a",
    ".pdf", ".doc", ".docx", ".xls", ".xlsx",
    ".ttf", ".otf", ".woff", ".woff2",
    ".sqlite", ".db",
}

DEFAULT_EXCLUDE_FRAGMENTS = [
    "__pycache__", ".git/", ".git\\", ".venv/", "node_modules/",
    "_ascii_backups", "_backup_", ".pytest_cache", ".mypy_cache",
    ".DS_Store",
]


# ---------------------------------------------------------------------------
# Core sanitization
# ---------------------------------------------------------------------------


def apply_replacement_map(text: str) -> tuple[str, int]:
    """Apply REPLACEMENTS to text. Returns (new_text, replacements_made)."""
    count = 0
    for unicode_char, ascii_repl in REPLACEMENTS.items():
        if unicode_char in text:
            count += text.count(unicode_char)
            text = text.replace(unicode_char, ascii_repl)
    return text, count


def strip_remaining_non_ascii(text: str) -> tuple[str, int]:
    """After replacement-map pass, drop any character still > 127 or any
    control char other than tab/newline/CR. Returns (new_text, dropped)."""
    out_chars = []
    dropped = 0
    for ch in text:
        code = ord(ch)
        if code in (9, 10, 13) or 32 <= code <= 126:
            out_chars.append(ch)
        else:
            dropped += 1
    return "".join(out_chars), dropped


def sanitize_text(raw_bytes: bytes) -> tuple[str, dict]:
    """Run the full sanitization pipeline on raw bytes.

    Returns (clean_ascii_text, stats_dict). Stats include:
        decode_used: 'utf-8' | 'latin-1-fallback'
        replaced_via_map: int (count of mapped Unicode chars)
        stripped_remaining: int (count of chars deleted by fallback)
    """
    # Decode -- prefer UTF-8 (standard for modern source / markdown).
    # Fall back to latin-1 (always succeeds) so we never crash on a weird
    # legacy file; the strip pass will clean up whatever survives.
    try:
        text = raw_bytes.decode("utf-8")
        decode_used = "utf-8"
    except UnicodeDecodeError:
        text = raw_bytes.decode("latin-1")
        decode_used = "latin-1-fallback"

    text, n_mapped = apply_replacement_map(text)
    text, n_dropped = strip_remaining_non_ascii(text)

    return text, {
        "decode_used": decode_used,
        "replaced_via_map": n_mapped,
        "stripped_remaining": n_dropped,
    }


# ---------------------------------------------------------------------------
# File discovery
# ---------------------------------------------------------------------------


def should_skip_path(path: Path, exclude_fragments: list[str]) -> bool:
    s = str(path)
    return any(frag in s for frag in exclude_fragments)


def is_binary_ext(path: Path, binary_exts: set[str]) -> bool:
    return path.suffix.lower() in binary_exts


def is_text_ext(path: Path, text_exts: set[str]) -> bool:
    return path.suffix.lower() in text_exts or path.name in text_exts


def discover_files(
    root: Path,
    text_exts: set[str],
    binary_exts: set[str],
    exclude_fragments: list[str],
) -> list[Path]:
    if root.is_file():
        if should_skip_path(root, exclude_fragments):
            return []
        if is_binary_ext(root, binary_exts):
            return []
        return [root]

    files: list[Path] = []
    for p in root.rglob("*"):
        if not p.is_file():
            continue
        if should_skip_path(p, exclude_fragments):
            continue
        if is_binary_ext(p, binary_exts):
            continue
        if not is_text_ext(p, text_exts):
            continue
        files.append(p)
    return sorted(files)


# ---------------------------------------------------------------------------
# Process one file
# ---------------------------------------------------------------------------


def process_file(
    path: Path,
    *,
    interactive: bool,
    dry_run: bool,
    backup_root: Path | None,
    repo_root: Path,
) -> dict:
    """Sanitize a single file. Returns a per-file result dict."""
    try:
        raw = path.read_bytes()
    except OSError as exc:
        return {"path": str(path), "error": f"read failed: {exc}"}

    if not raw:
        return {"path": str(path), "skipped": "empty"}

    clean_text, stats = sanitize_text(raw)
    clean_bytes = clean_text.encode("ascii")

    bytes_before = len(raw)
    bytes_after = len(clean_bytes)
    bytes_removed = bytes_before - bytes_after

    base = {
        "path": str(path),
        "bytes_before": bytes_before,
        "bytes_after": bytes_after,
        "bytes_removed": bytes_removed,
        **stats,
    }

    if raw == clean_bytes:
        base["status"] = "clean"
        return base

    base["status"] = "would-modify" if dry_run else "modify"

    # Show what we'd do
    print(
        f"[{base['status']}] {path}  "
        f"-mapped={stats['replaced_via_map']}  "
        f"-stripped={stats['stripped_remaining']}  "
        f"-bytes={bytes_removed}"
    )

    if dry_run:
        return base

    if interactive:
        ans = input(f"  Apply? [y/N] ").strip().lower()
        if ans != "y":
            base["status"] = "skipped-by-user"
            return base

    if backup_root is not None:
        rel = path.resolve().relative_to(repo_root.resolve())
        backup_path = backup_root / rel
        backup_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, backup_path)
        base["backup"] = str(backup_path)

    path.write_bytes(clean_bytes)
    return base


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_csv(value: str | None) -> list[str]:
    if not value:
        return []
    return [v.strip() for v in value.split(",") if v.strip()]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("path", help="File or directory to scan.")
    parser.add_argument("--ext", default=None,
                        help="Comma-separated extension list (overrides default text set).")
    parser.add_argument("--add-ext", default=None,
                        help="Comma-separated extensions to add to default text set.")
    parser.add_argument("--skip-ext", default=None,
                        help="Comma-separated extensions to add to binary-skip set.")
    parser.add_argument("--exclude", default=None,
                        help="Comma-separated path fragments to skip.")
    parser.add_argument("--yes", action="store_true",
                        help="Apply without per-file prompt.")
    parser.add_argument("--dry-run", action="store_true",
                        help="Report only; do not modify files.")
    parser.add_argument("--report", default=None,
                        help="Write JSON audit trail to this path.")
    parser.add_argument("--no-backup", action="store_true",
                        help="Skip backups (use with care).")
    parser.add_argument("--backup-dir", default=None,
                        help="Override backup root (default: <root>/.ascii_backups/<ts>).")

    args = parser.parse_args(argv)

    root = Path(args.path).resolve()
    if not root.exists():
        print(f"[X] path does not exist: {root}", file=sys.stderr)
        return 2

    if args.ext is not None:
        text_exts = {e if e.startswith(".") else "." + e for e in parse_csv(args.ext)}
    else:
        text_exts = set(DEFAULT_TEXT_EXTS)
        for e in parse_csv(args.add_ext):
            text_exts.add(e if e.startswith(".") else "." + e)

    binary_exts = set(DEFAULT_BINARY_EXTS)
    for e in parse_csv(args.skip_ext):
        binary_exts.add(e if e.startswith(".") else "." + e)

    exclude_fragments = list(DEFAULT_EXCLUDE_FRAGMENTS) + parse_csv(args.exclude)

    files = discover_files(root, text_exts, binary_exts, exclude_fragments)

    print(f"Scanning {root}")
    print(f"  text exts:    {sorted(text_exts)}")
    print(f"  excludes:     {exclude_fragments}")
    print(f"  files found:  {len(files)}")
    print(f"  mode:         {'DRY-RUN' if args.dry_run else ('NON-INTERACTIVE' if args.yes else 'INTERACTIVE')}")
    print()

    backup_root: Path | None = None
    if not args.dry_run and not args.no_backup:
        if args.backup_dir:
            backup_root = Path(args.backup_dir).resolve()
        else:
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            backup_root = (root if root.is_dir() else root.parent) / ".ascii_backups" / ts
        backup_root.mkdir(parents=True, exist_ok=True)
        print(f"Backups -> {backup_root}\n")

    repo_root = root if root.is_dir() else root.parent

    results = []
    counts = {"clean": 0, "modified": 0, "would_modify": 0,
              "skipped": 0, "errors": 0}
    total_replaced = 0
    total_stripped = 0
    total_bytes_removed = 0

    for f in files:
        res = process_file(
            f,
            interactive=not (args.yes or args.dry_run),
            dry_run=args.dry_run,
            backup_root=backup_root,
            repo_root=repo_root,
        )
        results.append(res)

        status = res.get("status")
        if "error" in res:
            counts["errors"] += 1
        elif status == "clean":
            counts["clean"] += 1
        elif status == "modify":
            counts["modified"] += 1
        elif status == "would-modify":
            counts["would_modify"] += 1
        else:
            counts["skipped"] += 1

        total_replaced += res.get("replaced_via_map", 0) or 0
        total_stripped += res.get("stripped_remaining", 0) or 0
        total_bytes_removed += res.get("bytes_removed", 0) or 0

    print()
    print("=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"  files scanned:           {len(files)}")
    print(f"  clean:                   {counts['clean']}")
    print(f"  modified:                {counts['modified']}")
    print(f"  would-modify (dry-run):  {counts['would_modify']}")
    print(f"  skipped:                 {counts['skipped']}")
    print(f"  errors:                  {counts['errors']}")
    print(f"  chars replaced via map:  {total_replaced}")
    print(f"  chars stripped (no map): {total_stripped}")
    print(f"  total bytes removed:     {total_bytes_removed}")
    if backup_root:
        print(f"  backups:                 {backup_root}")

    if args.report:
        report_path = Path(args.report).resolve()
        report = {
            "root": str(root),
            "timestamp": datetime.now().isoformat(),
            "text_exts": sorted(text_exts),
            "binary_exts": sorted(binary_exts),
            "exclude_fragments": exclude_fragments,
            "dry_run": args.dry_run,
            "summary": {
                "files_scanned": len(files),
                **counts,
                "total_replaced_via_map": total_replaced,
                "total_stripped_remaining": total_stripped,
                "total_bytes_removed": total_bytes_removed,
            },
            "files": results,
        }
        report_path.write_text(json.dumps(report, indent=2))
        print(f"  report written:          {report_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
