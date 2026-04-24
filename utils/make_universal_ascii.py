#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Universal ASCII Sanitizer for PyInstaller Builds

This script scans Python source files for non-ASCII characters that can cause
encoding issues during PyInstaller bundling (especially on macOS with emojis).

Usage:
    python build_scripts/make_universal_ascii.py [path]

    If no path specified, scans common directories: src/, utils_main/, launcher_*.py
"""

import os
import sys
import re
from pathlib import Path
from datetime import datetime


# Common unicode characters that cause issues (using Unicode escapes to avoid encoding problems)
PROBLEMATIC_CHARS = {
    '\u26a0\ufe0f': '!',  # Warning emoji
    '\u26a0': '!',  # Warning sign
    '\u2705': '[OK]',  # Check mark
    '\u274c': '[X]',  # Cross mark
    '\U0001f3ac': '[>]',  # Clapper board
    '\U0001f4cb': '[-]',  # Clipboard
    '\U0001f4f1': '[phone]',  # Mobile phone
    '\U0001f680': '[>>]',  # Rocket
    '\U0001f527': '[tool]',  # Wrench
    '\U0001f9ea': '[test]',  # Test tube
    '\U0001f44b': '[bye]',  # Waving hand
    '\U0001f50d': '[search]',  # Magnifying glass
    '\U0001f4ca': '[chart]',  # Bar chart
    '\U0001f504': '[refresh]',  # Refresh
    '\U0001f6ab': '[!]',  # No entry
    '\U0001f4bb': '[comp]',  # Computer
    '\U0001f5b1\ufe0f': '[mouse]',  # Mouse
    '\u2139\ufe0f': '[i]',  # Information
    '\u2139': '[i]',  # Information
    '\u25b6': '>',  # Play button
    '\u25c0': '<',  # Reverse button
    '\u25cf': '*',  # Black circle
    '\u25cb': 'o',  # White circle
    '\u2022': '-',  # Bullet
    '\u2026': '...',  # Ellipsis
    '\u2013': '-',  # En dash
    '\u2014': '--',  # Em dash
    '\u201c': '"',  # Left double quote
    '\u201d': '"',  # Right double quote
    '\u2018': "'",  # Left single quote
    '\u2019': "'",  # Right single quote
}


def is_ascii(text):
    """Check if text contains only ASCII characters"""
    try:
        text.encode('ascii')
        return True
    except UnicodeEncodeError:
        return False


def find_non_ascii(text):
    """
    Find all non-ASCII characters in text.

    Returns:
        list of dicts with char info
    """
    non_ascii = []
    lines = text.split('\n')

    for line_num, line in enumerate(lines, start=1):
        for col, char in enumerate(line, start=1):
            if ord(char) > 127:  # Non-ASCII
                non_ascii.append({
                    'char': char,
                    'ord': ord(char),
                    'line': line_num,
                    'col': col,
                    'line_text': line.strip()
                })

    return non_ascii


def get_context(lines, line_num, context_lines=2):
    """Get surrounding lines for context"""
    start = max(0, line_num - context_lines - 1)
    end = min(len(lines), line_num + context_lines)

    context = []
    for i in range(start, end):
        prefix = '>>> ' if i == line_num - 1 else '    '
        context.append(f"{prefix}{i+1:4d} | {lines[i].rstrip()}")

    return '\n'.join(context)


def suggest_replacement(char):
    """Suggest ASCII replacement for non-ASCII character"""
    if char in PROBLEMATIC_CHARS:
        return PROBLEMATIC_CHARS[char]

    # Try to find a reasonable ASCII replacement based on Unicode range
    char_code = ord(char)

    if char_code in range(0x2010, 0x2016):  # Various dashes
        return '-'
    elif char_code in range(0x2018, 0x201F):  # Quotes
        if char in ['\u2018', '\u2019']:
            return "'"
        else:
            return '"'
    elif char_code in range(0x2000, 0x200F):  # Spaces
        return ' '
    else:
        return ''  # Unknown character - delete it


def sanitize_file(file_path, interactive=True, backup=True):
    """
    Sanitize a single file by removing/replacing non-ASCII characters.

    Returns:
        dict with 'modified', 'chars_replaced', 'backup_path' keys
    """
    file_path = Path(file_path)

    print(f"\n{'=' * 80}")
    print(f"Scanning: {file_path}")
    print('=' * 80)

    # Read file in BINARY mode to catch ALL bytes (including binary blobs)
    try:
        with open(file_path, 'rb') as f:
            raw_bytes = f.read()
    except Exception as e:
        print(f"[X] Error reading file: {e}")
        return {'modified': False, 'error': str(e)}

    # First pass: Filter out any non-printable bytes at the byte level
    # Keep only:
    # - Tab (9), Newline (10), Carriage Return (13)
    # - Printable ASCII (32-126)
    # This removes both high bytes (>127) AND control characters (0-31 except whitespace)
    def is_printable_ascii(byte):
        return byte in (9, 10, 13) or (32 <= byte <= 126)

    clean_bytes = bytes([b for b in raw_bytes if is_printable_ascii(b)])

    # Now decode to string for further processing
    try:
        content = clean_bytes.decode('ascii')
    except Exception as e:
        print(f"[X] Error decoding cleaned bytes: {e}")
        return {'modified': False, 'error': str(e)}

    # Check if file needed sanitization
    if len(raw_bytes) == len(clean_bytes):
        print("[OK] File is already pure ASCII - no changes needed")
        return {'modified': False, 'chars_replaced': 0}

    bytes_removed = len(raw_bytes) - len(clean_bytes)
    print(f"\n[!] Found and removed {bytes_removed} non-ASCII byte(s) (including binary blobs)")

    # Ask user if they want to fix
    if interactive:
        response = input(f"\nFix by removing these {bytes_removed} non-ASCII byte(s)? (y/n): ").strip().lower()
        if response != 'y':
            print("Skipping file.")
            return {'modified': False, 'skipped': True}

    # Create backup if requested
    backup_path = None
    if backup:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup_path = file_path.parent / f"{file_path.stem}_backup_{timestamp}{file_path.suffix}"
        try:
            with open(backup_path, 'wb') as f:
                f.write(raw_bytes)
            print(f"[OK] Backup created: {backup_path}")
        except Exception as e:
            print(f"[!] Warning: Failed to create backup: {e}")
            backup_path = None

    # Write cleaned content (pure ASCII)
    try:
        with open(file_path, 'w', encoding='ascii') as f:
            f.write(content)

        print(f"[OK] File sanitized successfully!")
        print(f"  Removed {bytes_removed} non-ASCII byte(s)")

        return {
            'modified': True,
            'chars_replaced': bytes_removed,
            'backup_path': str(backup_path) if backup_path else None
        }

    except Exception as e:
        print(f"[X] Error writing file: {e}")

        # Try to restore backup if it exists
        if backup_path and backup_path.exists():
            try:
                with open(backup_path, 'rb') as f:
                    original_bytes = f.read()
                with open(file_path, 'wb') as f:
                    f.write(original_bytes)
                print(f"[OK] Restored from backup")
            except:
                print(f"[!] Failed to restore backup")

        return {'modified': False, 'error': str(e)}


def scan_directory(directory, extensions=None, interactive=True):
    """Scan a directory for Python files with non-ASCII characters."""
    if extensions is None:
        extensions = ['.py']

    directory = Path(directory)

    if not directory.exists():
        print(f"[X] Directory not found: {directory}")
        return None

    # Find all matching files
    files_to_check = []
    for ext in extensions:
        files_to_check.extend(directory.rglob(f"*{ext}"))

    if not files_to_check:
        print(f"No files found with extensions {extensions} in {directory}")
        return None

    print(f"\n{'=' * 80}")
    print(f"Scanning directory: {directory}")
    print(f"Found {len(files_to_check)} file(s) to check")
    print('=' * 80)

    # Scan each file
    summary = {
        'total_files': len(files_to_check),
        'files_with_issues': 0,
        'files_modified': 0,
        'files_skipped': 0,
        'total_chars_replaced': 0,
        'files': []
    }

    for file_path in sorted(files_to_check):
        result = sanitize_file(file_path, interactive=interactive)

        if result.get('chars_replaced', 0) > 0:
            summary['files_with_issues'] += 1

        if result.get('modified'):
            summary['files_modified'] += 1
            summary['total_chars_replaced'] += result.get('chars_replaced', 0)

        if result.get('skipped'):
            summary['files_skipped'] += 1

        summary['files'].append({
            'path': str(file_path),
            'result': result
        })

    return summary


def print_summary(summary):
    """Print summary of scanning/sanitization results"""
    if not summary:
        return

    print(f"\n{'=' * 80}")
    print("SUMMARY")
    print('=' * 80)
    print(f"Total files scanned:      {summary['total_files']}")
    print(f"Files with non-ASCII:     {summary['files_with_issues']}")
    print(f"Files modified:           {summary['files_modified']}")
    print(f"Files skipped:            {summary['files_skipped']}")
    print(f"Total chars replaced:     {summary['total_chars_replaced']}")
    print('=' * 80)

    if summary['files_modified'] > 0:
        print("\nModified files:")
        for file_info in summary['files']:
            if file_info['result'].get('modified'):
                print(f"  - {file_info['path']}")
                if file_info['result'].get('backup_path'):
                    print(f"    Backup: {file_info['result']['backup_path']}")


def main():
    """Main entry point"""
    print("=" * 80)
    print("Universal ASCII Sanitizer for PyInstaller Builds")
    print("=" * 80)

    # Determine what to scan
    if len(sys.argv) > 1:
        target = sys.argv[1]
        target_path = Path(target)

        if target_path.is_file():
            # Single file
            result = sanitize_file(target_path)
            if result.get('modified'):
                print("\n[OK] File sanitized successfully!")

        elif target_path.is_dir():
            # Directory
            summary = scan_directory(target_path)
            print_summary(summary)

        else:
            print(f"[X] Invalid path: {target}")
            sys.exit(1)
    else:
        # Default: scan common build-critical directories
        print("\nNo path specified - scanning default directories...")

        dirs_to_scan = ['src', 'utils_main']
        files_to_scan = ['launcher_auto_camera.py']

        all_results = {
            'total_files': 0,
            'files_with_issues': 0,
            'files_modified': 0,
            'files_skipped': 0,
            'total_chars_replaced': 0,
            'files': []
        }

        # Scan directories
        for dir_name in dirs_to_scan:
            if Path(dir_name).exists():
                summary = scan_directory(dir_name)
                if summary:
                    all_results['total_files'] += summary['total_files']
                    all_results['files_with_issues'] += summary['files_with_issues']
                    all_results['files_modified'] += summary['files_modified']
                    all_results['files_skipped'] += summary['files_skipped']
                    all_results['total_chars_replaced'] += summary['total_chars_replaced']
                    all_results['files'].extend(summary['files'])

        # Scan individual files
        for file_name in files_to_scan:
            if Path(file_name).exists():
                result = sanitize_file(file_name)
                all_results['total_files'] += 1
                if result.get('chars_replaced', 0) > 0:
                    all_results['files_with_issues'] += 1
                if result.get('modified'):
                    all_results['files_modified'] += 1
                    all_results['total_chars_replaced'] += result.get('chars_replaced', 0)
                if result.get('skipped'):
                    all_results['files_skipped'] += 1
                all_results['files'].append({
                    'path': file_name,
                    'result': result
                })

        print_summary(all_results)

    print("\n[OK] Sanitization complete!")


if __name__ == "__main__":
    main()
