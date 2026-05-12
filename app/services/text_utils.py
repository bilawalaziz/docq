import re


def clean_text(text: str) -> str:
    # Remove URLs
    text = re.sub(r"https?://\S+", "", text)
    # Fix hyphenated line breaks (e.g., "profi-\nability")
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    # Collapse multiple whitespace (including newlines) into a single space
    text = re.sub(r"\s+", " ", text)
    return text.strip()
