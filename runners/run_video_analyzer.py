#!/usr/bin/env python3
"""
Video Frame Analyzer -- Score and select optimal frames for SfM reconstruction.

Analyzes an MP4 and selects frames based on sharpness, feature density,
baseline, overlap, and epipolar geometry quality -- instead of hard FPS sampling.

Usage:
    # Analyze and export best frames
    python runners/run_video_analyzer.py --input room_walk.mp4

    # Batch process all videos in a directory (one subdir per video)
    python runners/run_video_analyzer.py --input _input_vids/ --uniform 5

    # Analysis only (no export, just report)
    python runners/run_video_analyzer.py --input room_walk.mp4 --report-only

    # Custom thresholds
    python runners/run_video_analyzer.py --input room_walk.mp4 \\
        --min-baseline 50 --max-baseline 200 --min-overlap 0.4

    # Feed output directly into assembly pipeline
    python runners/run_sharp_assembly.py --input _extracted_frames/
"""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from sharp_assembly.video_analyzer import (
    analyze_video,
    select_frames,
    export_frames,
    print_report,
)


def _extract_uniform(video_path: str, output_dir: str, pct: float = 5.0,
                     fmt: str = "png") -> int:
    """Extract frames at uniform percentage intervals from a video.

    Args:
        video_path: Path to video file.
        output_dir: Directory for extracted frames.
        pct: Extraction interval as percentage of video length.
        fmt: Image format (png/jpg).

    Returns:
        Number of frames extracted.
    """
    import cv2

    if pct <= 0 or pct > 100:
        print(f"  Error: uniform % must be between 0 and 100 (got {pct})")
        return 0

    vpath = Path(video_path)
    cap = cv2.VideoCapture(str(vpath))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration_s = total_frames / fps if fps > 0 else 0

    frame_interval = max(1, int(total_frames * pct / 100.0))
    n_expected = total_frames // frame_interval

    print(f"  {vpath.name}: {duration_s:.1f}s, {total_frames} frames, "
          f"{pct}% interval -> ~{n_expected} output frames")

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Clear previous frames to avoid mixing old and new
    for old in out_dir.glob("frame_*"):
        old.unlink()

    saved = 0
    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx % frame_interval == 0:
            fname = f"frame_{saved:04d}_idx{frame_idx:06d}.{fmt}"
            cv2.imwrite(str(out_dir / fname), frame)
            saved += 1
        frame_idx += 1

    cap.release()
    print(f"    -> {saved} frames in {output_dir}/")
    return saved


def main():
    parser = argparse.ArgumentParser(
        description="Analyze video and select optimal frames for 3D reconstruction",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--input", "-i", required=True,
        help="Video file (.MOV/.mp4) or directory of videos for batch processing",
    )
    parser.add_argument(
        "--output", "-o", default="_extracted_frames",
        help="Output directory (default: _extracted_frames/). "
             "In batch mode, each video gets a subdirectory named after the file.",
    )
    parser.add_argument(
        "--report-only", action="store_true",
        help="Print analysis report without exporting frames",
    )
    parser.add_argument(
        "--sample-every", type=int, default=3,
        help="Analyze every Nth frame (default: 3, use 1 for exhaustive)",
    )
    parser.add_argument(
        "--max-features", type=int, default=2000,
        help="Max ORB features per frame (default: 2000)",
    )
    parser.add_argument(
        "--min-baseline", type=float, default=30.0,
        help="Min median displacement from last selected frame in pixels (default: 30)",
    )
    parser.add_argument(
        "--max-baseline", type=float, default=300.0,
        help="Max median displacement (default: 300)",
    )
    parser.add_argument(
        "--min-overlap", type=float, default=0.3,
        help="Min feature overlap ratio with last selected frame (default: 0.3)",
    )
    parser.add_argument(
        "--min-epipolar", type=float, default=0.3,
        help="Min essential-matrix inlier ratio (default: 0.3)",
    )
    parser.add_argument(
        "--min-coverage", type=float, default=0.2,
        help="Min new scene coverage to accept frames with lower baseline (default: 0.2)",
    )
    parser.add_argument(
        "--max-refs", type=int, default=8,
        help="Max recent selected frames to compare against (default: 8)",
    )
    parser.add_argument(
        "--max-frames", type=int, default=200,
        help="Max number of frames to select (default: 200)",
    )
    parser.add_argument(
        "--format", choices=["png", "jpg"], default="png",
        help="Output image format (default: png)",
    )
    parser.add_argument(
        "--save-scores", action="store_true",
        help="Save per-frame scores to a JSON file in the output directory",
    )
    parser.add_argument(
        "--uniform", type=float, default=None,
        metavar="PERCENT",
        help="Simple uniform extraction: take a frame at every N%% of the video "
             "(e.g., --uniform 3 extracts at 0%%, 3%%, 6%%, ... = ~33 frames). "
             "Bypasses all scoring heuristics. "
             "Good for stationary captures where baseline/overlap don't apply.",
    )

    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        print(f"Error: Input not found: {args.input}")
        sys.exit(1)

    VIDEO_EXTS = {".mov", ".mp4", ".avi", ".mkv", ".m4v", ".webm"}

    # -- Batch mode: input is a directory of videos --
    if input_path.is_dir():
        videos = sorted(
            f for f in input_path.iterdir()
            if f.is_file() and f.suffix.lower() in VIDEO_EXTS
        )
        if not videos:
            print(f"No video files found in {args.input}/")
            print(f"  Supported formats: {', '.join(VIDEO_EXTS)}")
            sys.exit(1)

        print(f"\n{'=' * 60}")
        print(f"  Batch Frame Extraction -- {len(videos)} videos")
        print(f"{'=' * 60}")
        for v in videos:
            room_name = v.stem.lower().replace(" ", "_").replace("-", "_")
            print(f"  {v.name} -> {args.output}/{room_name}/")
        print(f"{'=' * 60}\n")

        total_saved = 0
        for v in videos:
            room_name = v.stem.lower().replace(" ", "_").replace("-", "_")
            out_subdir = str(Path(args.output) / room_name)
            n = _extract_uniform(
                str(v), out_subdir,
                pct=args.uniform or 5.0,
                fmt=args.format,
            )
            total_saved += n

        print(f"\n{'=' * 60}")
        print(f"  Batch complete: {total_saved} total frames from {len(videos)} videos")
        print(f"  Output: {args.output}/")
        print(f"{'=' * 60}")
        print(f"\n  Each room's frames are in their own subdirectory:")
        for v in videos:
            room_name = v.stem.lower().replace(" ", "_").replace("-", "_")
            print(f"    {args.output}/{room_name}/")
        print(f"\n  Next steps:")
        print(f"    # Process each room through the pipeline:")
        for v in videos[:2]:
            room_name = v.stem.lower().replace(" ", "_").replace("-", "_")
            print(f"    python runners/run_full_pipeline.py "
                  f"--input {args.output}/{room_name}/ --room-name {room_name}")
        if len(videos) > 2:
            print(f"    ...")

        from utils.run_logger import log_run
        log_run("video_analyzer", {
            "mode": "batch",
            "n_videos": len(videos),
            "total_frames": total_saved,
            "videos": [v.name for v in videos],
        }, config={
            "input": args.input,
            "uniform": args.uniform or 5.0,
            "output": args.output,
        })
        return

    # -- Single video mode --
    video_path = input_path
    if not video_path.is_file() or video_path.suffix.lower() not in VIDEO_EXTS:
        print(f"Error: Not a recognized video file: {args.input}")
        print(f"  Supported formats: {', '.join(VIDEO_EXTS)}")
        sys.exit(1)

    # Uniform extraction mode -- percentage-based sampling, no scoring
    if args.uniform is not None:
        n = _extract_uniform(
            str(video_path), args.output,
            pct=args.uniform,
            fmt=args.format,
        )

        from utils.run_logger import log_run
        log_run("video_analyzer", {
            "mode": "uniform",
            "n_selected": n,
            "video": video_path.name,
        }, config={
            "input": args.input,
            "uniform": args.uniform,
        }, output_dir=args.output)
        return

    # Step 1: Analyze
    print(f"Analyzing {video_path.name} (every {args.sample_every} frames)...")
    t0 = time.perf_counter()

    def _progress(idx, total):
        if idx % 100 == 0:
            pct = idx / max(total, 1) * 100
            print(f"  {pct:5.1f}% ({idx}/{total})", end="\r")

    result = analyze_video(
        str(video_path),
        sample_every=args.sample_every,
        max_features=args.max_features,
        progress_fn=_progress,
    )
    t_analyze = time.perf_counter() - t0
    print(f"\nAnalysis complete in {t_analyze:.1f}s")

    # Step 2: Select
    print("Selecting optimal frames...")
    result = select_frames(
        result,
        min_baseline_px=args.min_baseline,
        max_baseline_px=args.max_baseline,
        min_overlap=args.min_overlap,
        min_epipolar_ratio=args.min_epipolar,
        min_coverage_boost=args.min_coverage,
        max_refs_to_check=args.max_refs,
        max_frames=args.max_frames,
    )

    # Step 3: Report
    print_report(result)

    # Step 4: Export (unless report-only)
    if not args.report_only:
        print(f"\nExporting {len(result.selected_indices)} frames...")
        saved = export_frames(result, args.output, fmt=args.format)
        print(f"\nFrames saved to {args.output}/")
        print(f"Next step: python runners/run_sharp_assembly.py --input {args.output}/")

    # Optional: save scores
    if args.save_scores:
        out_dir = Path(args.output)
        out_dir.mkdir(parents=True, exist_ok=True)
        scores_path = str(out_dir / "frame_scores.json")
        scores_data = {
            "summary": result.summary(),
            "analysis_time_s": round(t_analyze, 2),
            "selected_frames": [
                {
                    "index": s.index,
                    "timestamp_s": round(s.timestamp_s, 2),
                    "sharpness": round(s.sharpness, 1),
                    "feature_count": s.feature_count,
                    "baseline_px": round(s.baseline_px, 1),
                    "overlap_ratio": round(s.overlap_ratio, 3),
                    "epipolar_inlier_ratio": round(s.epipolar_inlier_ratio, 3),
                    "combined_score": round(s.combined_score, 3),
                }
                for s in result.selected_scores
            ],
        }
        with open(scores_path, "w") as f:
            json.dump(scores_data, f, indent=2)
        print(f"Scores saved to {scores_path}")

    # Log run
    from utils.run_logger import log_run
    log_run("video_analyzer", {
        "n_selected": len(result.selected_indices),
        "n_total_frames": result.summary().get("total_frames", 0),
        "analysis_time_s": round(t_analyze, 2),
    }, config={
        "input": args.input,
        "uniform": getattr(args, "uniform", None),
        "max_frames": args.max_frames,
    }, output_dir=args.output,
       result_files=["frame_scores.json"] if args.save_scores else None)


if __name__ == "__main__":
    main()
