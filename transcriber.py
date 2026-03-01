"""
utils/transcriber.py — Google Speech-to-Text for Kannada
"""

import logging
import os
from pathlib import Path

log = logging.getLogger(__name__)

CREDENTIALS_PATH = "google_credentials.json"


def transcribe_audio(audio_path: Path, model_name: str = "default") -> list[dict]:
    os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = str(Path(CREDENTIALS_PATH).absolute())

    from google.cloud import speech

    log.info("  Sending audio to Google Speech-to-Text ...")
    client = speech.SpeechClient()

    with open(str(audio_path), "rb") as f:
        audio_content = f.read()

    audio  = speech.RecognitionAudio(content=audio_content)
    config = speech.RecognitionConfig(
        encoding=speech.RecognitionConfig.AudioEncoding.LINEAR16,
        sample_rate_hertz=16000,
        language_code="kn-IN",
        enable_automatic_punctuation=True,
        enable_word_time_offsets=True,
        max_alternatives=1,
        profanity_filter=False,
        enable_spoken_punctuation=False,
    )

    response = client.recognize(config=config, audio=audio)
    log.info(f"  Google STT returned {len(response.results)} result(s)")

    segments     = []
    seg_id       = 0
    results_list = list(response.results)
    total_results = len(results_list)

    for i, result in enumerate(results_list):
        alternative = result.alternatives[0]
        text        = alternative.transcript.strip()

        if not text:
            continue

        words = alternative.words
        if words:
            start = words[0].start_time.total_seconds()
            end   = words[-1].end_time.total_seconds()
        else:
            start = float(seg_id * 5)
            end   = float((seg_id + 1) * 5)

        # Extend last segment to cover full 15 seconds
        if i == total_results - 1:
            end = 15.0
            log.info("  Extended last segment end to 15.0s")

        segments.append({
            "id"   : seg_id,
            "start": round(start, 3),
            "end"  : round(end, 3),
            "text" : text,
        })

        log.info(f"    [{start:.2f}s-{end:.2f}s] {text}")
        seg_id += 1

    log.info(f"  -> {len(segments)} segment(s) transcribed")
    return segments