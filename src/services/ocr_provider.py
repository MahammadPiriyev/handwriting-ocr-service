class OCRProviderError(RuntimeError):
    """An OCR provider failed to return a usable response."""


def completion_text(response, provider: str) -> str:
    try:
        content = response["choices"][0]["message"]["content"]
        if not isinstance(content, str):
            raise TypeError("Expected text content")
    except (KeyError, IndexError, TypeError) as exc:
        raise OCRProviderError(f"{provider} returned an invalid OCR completion") from exc
    return content.strip()
