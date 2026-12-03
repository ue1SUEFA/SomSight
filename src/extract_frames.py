"""Turn short videos of banknotes into photos for the dataset.

Filming is much faster than taking photos one by one: a 30-40 s video in
which you slowly move the note (angle, distance, background, flip it, fold
it) gives 60-100 usable frames. Near-identical frames are removed later by
src/preprocess.py (duplicate filter), and blurry ones by its blur filter.

Name each video like a photo, without the number:
    {label}_{side}_{member}_{session}.mp4     e.g. 50000_front_A_s03.mp4
Use side "both" if you flip the note during the video.
One video = one session, so frames of one video never end up in both
train and test (see src/split.py).

Put videos in data/videos/ and run:
    python -m src.extract_frames --fps 2.5 --max-frames 100

Frames are written to data/raw/<member>/ with the usual photo names,
e.g. 50000_front_A_s03_v0017.jpg, ready for `python -m src.make_metadata`.
"""
import argparse
from pathlib import Path

import cv2

from .config import CLASSES, RAW_DIR, ROOT

VIDEO_DIR = ROOT / "data" / "videos"
VIDEO_EXT = {".mp4", ".mov", ".m4v", ".avi", ".mkv", ".3gp", ".webm"}


def parse_video_name(stem: str):
    parts = stem.rsplit("_", 3)  # label may contain "_" (not_banknote)
    if len(parts) != 4 or parts[0] not in CLASSES:
        return None
    return dict(zip(("label", "side", "member", "session"), parts))


def extract(video: Path, info: dict, fps: float, max_frames: int, long_side: int) -> int:
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        print(f"[!] cannot open {video.name}")
        return 0
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, round(src_fps / fps))
    out_dir = RAW_DIR / info["member"]
    out_dir.mkdir(parents=True, exist_ok=True)

    idx = saved = 0
    while saved < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % step == 0:
            h, w = frame.shape[:2]
            scale = long_side / max(h, w)
            if scale < 1:  # keep files small; the model uses 128 px anyway
                frame = cv2.resize(frame, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
            name = f"{info['label']}_{info['side']}_{info['member']}_{info['session']}_v{saved:04d}.jpg"
            cv2.imwrite(str(out_dir / name), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
            saved += 1
        idx += 1
    cap.release()
    return saved


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", default=str(VIDEO_DIR))
    ap.add_argument("--fps", type=float, default=2.5, help="frames kept per second of video")
    ap.add_argument("--max-frames", type=int, default=100, help="max frames per video")
    ap.add_argument("--long-side", type=int, default=1280, help="resize frames to this longer side")
    args = ap.parse_args()

    videos = sorted(p for p in Path(args.videos).rglob("*") if p.suffix.lower() in VIDEO_EXT)
    if not videos:
        raise SystemExit(f"No videos found in {args.videos}")
    total, bad = 0, []
    for v in videos:
        info = parse_video_name(v.stem)
        if info is None:
            bad.append(v.name)
            continue
        n = extract(v, info, args.fps, args.max_frames, args.long_side)
        print(f"{v.name}: {n} frames")
        total += n
    if bad:
        print(f"[!] skipped {len(bad)} videos with wrong names, e.g. {bad[:5]}")
    print(f"Done: {total} frames in {RAW_DIR}. Next: python -m src.make_metadata")


if __name__ == "__main__":
    main()
