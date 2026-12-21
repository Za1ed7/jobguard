from __future__ import annotations


def translate_to_english(text: str) -> str:
    """Translate only when explicitly requested by the user in the UI."""
    try:
        from deep_translator import GoogleTranslator
    except ImportError as exc:
        raise RuntimeError(
            "Optional translation support is not installed. Run: pip install 'deep-translator>=1.11,<2.0'"
        ) from exc
    try:
        translated = GoogleTranslator(source="auto", target="en").translate(text)
    except Exception as exc:  # Network/provider errors should be shown to the user.
        raise RuntimeError(f"Translation failed: {exc}") from exc
    if not translated or not translated.strip():
        raise RuntimeError("The translation service returned an empty result.")
    return translated
