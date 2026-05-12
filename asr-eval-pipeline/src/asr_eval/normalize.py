import re
import unicodedata


_WHITESPACE_RE = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    """Normalize transcript text for WER calculation."""
    if text is None:
        text = ""

    normalized = unicodedata.normalize("NFKC", str(text))
    normalized = normalized.lower().strip()
    normalized = "".join(
        " " if unicodedata.category(character).startswith("P") else character
        for character in normalized
    )
    normalized = _WHITESPACE_RE.sub(" ", normalized)
    return normalized.strip()
