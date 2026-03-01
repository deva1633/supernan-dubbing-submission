"""
utils/tts.py — Fixed gap and silence handling
"""

import logging
from pathlib import Path
import torch

log = logging.getLogger(__name__)


def synthesize_hindi_audio(
    segments      : list[dict],
    reference_audio: Path,
    output_dir    : Path,
    language      : str = "hi",
    total_duration: float = 15.0,
) -> Path:
    import soundfile as sf
    import numpy as np
    import subprocess

    if not segments:
        log.warning("  No segments found!")
        return None

    device = "cuda" if torch.cuda.is_available() else "cpu"
    log.info(f"  XTTS-v2 running on: {device}")
    log.info("  Loading Coqui XTTS-v2 ...")

    from TTS.api import TTS
    tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to(device)

    sample_rate = 24000

    # Build a full silent timeline first
    full_audio = np.zeros(int(total_duration * sample_rate), dtype=np.float32)

    for seg in segments:
        if not seg.get("hindi_text", "").strip():
            continue

        out_path = output_dir / f"seg_{seg['id']:03d}.wav"
        log.info(f"  Synthesizing segment {seg['id']}: {seg['hindi_text'][:60]}...")

        tts.tts_to_file(
            text        = seg["hindi_text"],
            speaker_wav = str(reference_audio),
            language    = language,
            file_path   = str(out_path),
        )

        data, sr = sf.read(str(out_path))
        if sr != sample_rate:
            import librosa
            data = librosa.resample(data, orig_sr=sr, target_sr=sample_rate)

        # Calculate segment duration from timestamps
        seg_duration   = seg["end"] - seg["start"]
        target_samples = int(seg_duration * sample_rate)
        start_sample   = int(seg["start"] * sample_rate)

        log.info(f"  Seg {seg['id']}: TTS={len(data)/sample_rate:.2f}s Target={seg_duration:.2f}s")

        # Stretch or compress TTS to exactly fit segment duration
        if len(data) != target_samples:
            ratio = len(data) / target_samples
            aligned_path = output_dir / f"seg_{seg['id']:03d}_aligned.wav"
            sf.write(str(aligned_path), data, sample_rate)

            filters = []
            r = ratio
            while r > 2.0:
                filters.append("atempo=2.0")
                r /= 2.0
            while r < 0.5:
                filters.append("atempo=0.5")
                r *= 2.0
            filters.append(f"atempo={r:.6f}")

            subprocess.run([
                "ffmpeg", "-y",
                "-i", str(aligned_path),
                "-filter:a", ",".join(filters),
                str(out_path),
            ], check=True, capture_output=True)

            data, sr = sf.read(str(out_path))
            if sr != sample_rate:
                import librosa
                data = librosa.resample(data, orig_sr=sr, target_sr=sample_rate)

        # Hard trim or pad to exact target
        if len(data) > target_samples:
            data = data[:target_samples]
        elif len(data) < target_samples:
            data = np.pad(data, (0, target_samples - len(data)))

        # Place at correct position in full timeline
        end_sample = start_sample + target_samples
        if end_sample > len(full_audio):
            full_audio = np.pad(full_audio, (0, end_sample - len(full_audio)))

        full_audio[start_sample:end_sample] = data
        log.info(f"  Placed segment {seg['id']} at {seg['start']}s-{seg['end']}s")

    # Ensure full audio is exactly total_duration
    total_samples = int(total_duration * sample_rate)
    if len(full_audio) > total_samples:
        full_audio = full_audio[:total_samples]
    elif len(full_audio) < total_samples:
        full_audio = np.pad(full_audio, (0, total_samples - len(full_audio)))

    final_path = output_dir / "hindi_audio.wav"
    sf.write(str(final_path), full_audio, sample_rate)
    log.info(f"  -> Hindi audio: {final_path} ({len(full_audio)/sample_rate:.2f}s)")
    return final_path