"""
utils/translator.py — Kannada to Hindi via Google Translate
"""

import logging

log = logging.getLogger(__name__)


def _translate_kannada_to_hindi(text: str) -> str:
    from deep_translator import GoogleTranslator
    translator = GoogleTranslator(source="kn", target="hi")
    return translator.translate(text)


def translate_segments(segments: list[dict]) -> list[dict]:
    log.info("  Using Google Translate (deep-translator) ...")
    for seg in segments:
        if not seg.get("text", "").strip():
            seg["hindi_text"] = ""
            continue
        hindi = _translate_kannada_to_hindi(seg["text"])
        seg["hindi_text"] = hindi
        log.info(f"    KN: {seg['text']}")
        log.info(f"    HI: {hindi}")
    return segments