
from pathlib import Path


SUPPORTED_FORMATS = {
    ".jpg": "image",
    ".jpeg": "image",
    ".png": "image",
    ".bmp": "image",
    ".gif": "image",
    ".webp": "image",
    ".tif": "image",
    ".tiff": "image",

    ".wav": "audio",
    ".mp3": "audio",
    ".flac": "audio",
    ".ogg": "audio",
    ".aac": "audio",
    ".m4a": "audio",

    ".mp4": "video",
    ".mov": "video",
    ".m4v": "video",
    ".avi": "video",
    ".mkv": "video",
    ".webm": "video",
}


def detect_file_signature(header: bytes, extension: str) -> bool:
    """Check whether file contents match the expected format."""

    signatures = {
        ".jpg": lambda h: h.startswith(b"\xff\xd8\xff"),
        ".jpeg": lambda h: h.startswith(b"\xff\xd8\xff"),
        ".png": lambda h: h.startswith(b"\x89PNG\r\n\x1a\n"),
        ".gif": lambda h: h.startswith((b"GIF87a", b"GIF89a")),
        ".webp": lambda h: h.startswith(b"RIFF") and h[8:12] == b"WEBP",
        ".bmp": lambda h: h.startswith(b"BM"),
        ".tif": lambda h: h.startswith((b"II*\x00", b"MM\x00*")),
        ".tiff": lambda h: h.startswith((b"II*\x00", b"MM\x00*")),
        ".wav": lambda h: h.startswith(b"RIFF") and h[8:12] == b"WAVE",
        ".flac": lambda h: h.startswith(b"fLaC"),
        ".ogg": lambda h: h.startswith(b"OggS"),
        ".mp3": lambda h: h.startswith(b"ID3") or (
            len(h) >= 2 and h[0] == 0xFF and (h[1] & 0xE0) == 0xE0
        ),
        ".aac": lambda h: len(h) >= 2 and h[0] == 0xFF and (h[1] & 0xF6) == 0xF0,
        ".m4a": lambda h: h[4:8] == b"ftyp",
        ".mp4": lambda h: h[4:8] == b"ftyp",
        ".mov": lambda h: h[4:8] == b"ftyp",
        ".m4v": lambda h: h[4:8] == b"ftyp",
        ".avi": lambda h: h.startswith(b"RIFF") and h[8:12] == b"AVI ",
        ".mkv": lambda h: h.startswith(b"\x1a\x45\xdf\xa3"),
        ".webm": lambda h: h.startswith(b"\x1a\x45\xdf\xa3"),
    }

    checker = signatures.get(extension)

    return checker(header) if checker else False


def validate_file(file_path: str, max_size_mb: int = 500) -> dict:
    """
    Validate an image, audio or video file.

    Checks existence, extension, size and file signature.
    This is preliminary validation, not proof of authenticity.
    """

    path = Path(file_path)

    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"File not found: {file_path}")

    extension = path.suffix.lower()

    if extension not in SUPPORTED_FORMATS:
        raise ValueError(f"Unsupported file extension: {extension}")

    size_bytes = path.stat().st_size
    max_size_bytes = max_size_mb * 1024 * 1024

    if size_bytes == 0:
        raise ValueError("File is empty.")

    if size_bytes > max_size_bytes:
        raise ValueError(f"File exceeds the {max_size_mb} MB limit.")

    with path.open("rb") as file:
        header = file.read(32)

    if not detect_file_signature(header, extension):
        raise ValueError(
            "File signature does not match its extension."
        )

    return {
        "filename": path.name,
        "extension": extension,
        "category": SUPPORTED_FORMATS[extension],
        "size_bytes": size_bytes,
        "size_mb": round(size_bytes / (1024 * 1024), 2),
        "signature_valid": True,
        "validation_status": "Valid"
    }


if __name__ == "__main__":
    print("Digital Forensics - File Validator")
