"""
utils/extractor.py — Clean audio extraction
"""

import subprocess
import logging
from pathlib import Path

log = logging.getLogger(__name__)


def extract_segment(input_video: str, start: int, end: int, work_dir: Path) -> Path:
    output = work_dir / "segment.mp4"
    duration = end - start
    cmd = [
        "ffmpeg", "-y",
        "-ss", str(start),
        "-i", str(input_video),
        "-t", str(duration),
        "-c:v", "libx264",
        "-c:a", "aac",
        "-preset", "fast",
        "-crf", "18",
        str(output),
    ]
    log.info(f"  ffmpeg: cutting {start}s-{end}s ({duration}s) ...")
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg failed:\n{result.stderr}")
    log.info(f"  -> {output}")
    return output


def extract_audio(video_path: Path, work_dir: Path) -> Path:
    raw_audio = work_dir / "original_audio.wav"
    cmd = [
        "ffmpeg", "-y",
        "-i", str(video_path),
        "-vn",
        "-ar", "16000",
        "-ac", "1",
        "-c:a", "pcm_s16le",
        str(raw_audio),       # no volume filter
    ]
    log.info("  ffmpeg: extracting audio ...")
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg audio extract failed:\n{result.stderr}")
    log.info(f"  -> {raw_audio}")
    return raw_audio