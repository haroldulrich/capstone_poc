#!/usr/bin/env python3
"""Quick video metadata inspector.

Usage:
    python utils/video_info.py _input_vids/IMG_0597.MOV
    python utils/video_info.py _input_vids/*.MOV
"""

import sys
from pathlib import Path


def video_info(path: str) -> dict:
    """Return metadata dict for a video file."""
    import cv2
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open: {path}")

    info = {
        "path": str(path),
        "total_frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        "fps": cap.get(cv2.CAP_PROP_FPS),
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    }
    info["duration_s"] = info["total_frames"] / info["fps"] if info["fps"] else 0
    cap.release()
    return info


def print_video_info(path: str):
    """Print formatted video metadata."""
    info = video_info(path)
    print(f"  File:       {Path(info['path']).name}")
    print(f"  Resolution: {info['width']}x{info['height']}")
    print(f"  FPS:        {info['fps']:.1f}")
    print(f"  Frames:     {info['total_frames']}")
    print(f"  Duration:   {info['duration_s']:.1f}s")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python utils/video_info.py <video> [video2 ...]")
        sys.exit(1)

    for path in sys.argv[1:]:
        if len(sys.argv) > 2:
            print(f"\n{path}")
        print_video_info(path)
