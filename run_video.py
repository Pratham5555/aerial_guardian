"""
Quick script to run the pipeline on a video or directory of videos.

This is the convenience wrapper - handles batch processing and
automatically finds VisDrone sequences.

Usage:
    # single video
    python run_video.py --input video.mp4

    # batch process a directory
    python run_video.py --input data/VisDrone/sequences/

    # custom config
    python run_video.py --input video.mp4 --config configs/default.yaml
"""

import argparse
import os
import sys
import glob

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from main import process_video


def find_videos(path):
    """find all video files in a directory"""
    extensions = ["*.mp4", "*.avi", "*.mov", "*.mkv"]
    videos = []
    for ext in extensions:
        videos.extend(glob.glob(os.path.join(path, ext)))
        videos.extend(glob.glob(os.path.join(path, "**", ext), recursive=True))
    return sorted(set(videos))


def find_visdrone_sequences(path):
    """
    VisDrone MOT stores frames as individual images in sequence dirs.
    This creates a video from image sequences so our pipeline can process them.

    Expected structure:
    data/VisDrone2019-MOT-val/sequences/uav0000076_00720_v/
        0000001.jpg
        0000002.jpg
        ...
    """
    import cv2
    import tempfile

    seq_dirs = []
    for d in sorted(os.listdir(path)):
        full = os.path.join(path, d)
        if os.path.isdir(full):
            imgs = sorted(glob.glob(os.path.join(full, "*.jpg")))
            if len(imgs) > 0:
                seq_dirs.append((d, full, imgs))

    if not seq_dirs:
        return []

    print(f"[info] found {len(seq_dirs)} VisDrone sequences")
    temp_videos = []

    for name, seq_dir, imgs in seq_dirs:
        # read first frame to get dimensions
        first = cv2.imread(imgs[0])
        if first is None:
            continue
        h, w = first.shape[:2]

        # write to temp video
        # using 30fps - visdrone doesn't specify fps in the dataset
        # tried 25 and 30, doesn't matter much for tracking eval
        tmp_path = os.path.join(tempfile.gettempdir(), f"{name}.mp4")
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(tmp_path, fourcc, 30, (w, h))

        for img_path in imgs:
            frame = cv2.imread(img_path)
            if frame is not None:
                writer.write(frame)

        writer.release()
        temp_videos.append(tmp_path)
        print(f"  -> {name}: {len(imgs)} frames -> {tmp_path}")

    return temp_videos


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Aerial Guardian on videos")
    parser.add_argument("--input", "-i", required=True, help="video file or directory")
    parser.add_argument("--config", "-c", default="configs/default.yaml")
    parser.add_argument("--no-display", action="store_true")
    parser.add_argument("--visdrone", action="store_true",
                        help="treat input as VisDrone sequence directory")
    args = parser.parse_args()

    if not os.path.exists(args.input):
        print(f"[error] path not found: {args.input}")
        sys.exit(1)

    if os.path.isfile(args.input):
        # single video
        process_video(args.input, args.config, display=not args.no_display)

    elif os.path.isdir(args.input):
        if args.visdrone:
            # convert visdrone image sequences to videos first
            videos = find_visdrone_sequences(args.input)
        else:
            videos = find_videos(args.input)

        if not videos:
            print(f"[error] no videos found in {args.input}")
            sys.exit(1)

        print(f"[info] processing {len(videos)} videos")
        for i, vid in enumerate(videos):
            print(f"\n{'='*60}")
            print(f"[{i+1}/{len(videos)}] {os.path.basename(vid)}")
            print(f"{'='*60}")
            process_video(vid, args.config, display=not args.no_display)
    else:
        print(f"[error] invalid input: {args.input}")
        sys.exit(1)
