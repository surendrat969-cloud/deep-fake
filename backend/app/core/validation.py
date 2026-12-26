"""File upload validation: magic-byte signatures, extension checks, and safe storage names."""

from __future__ import annotations

import hashlib
import re
import uuid
from pathlib import Path

ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi"}
ALLOWED_AUDIO_EXTENSIONS = {".wav", ".mp3"}

SAFE_NAME_RE = re.compile(r"[^a-zA-Z0-9._-]+")


def sanitize_filename(filename: str) -> str:
    """Strip path components and unsafe characters from user-supplied filenames."""
    base = Path(filename or "upload").name
    cleaned = SAFE_NAME_RE.sub("_", base).strip("._")
    return cleaned[:120] or "upload"


def generate_storage_filename(original_filename: str, fallback_ext: str) -> str:
    """Generate a collision-free UUID storage filename preserving a safe extension."""
    ext = Path(original_filename).suffix.lower() or fallback_ext
    return f"{uuid.uuid4().hex}{ext}"


def sha256_bytes(data: bytes) -> str:
    """Compute SHA-256 hex digest for uploaded content."""
    return hashlib.sha256(data).hexdigest()


def verify_image_signature(data: bytes, filename: str) -> tuple[bool, str]:
    """Verify extension and magic bytes match JPG, PNG, or WEBP."""
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_IMAGE_EXTENSIONS:
        return False, "Unsupported image extension. Allowed: JPG, JPEG, PNG, WEBP."
    if len(data) < 12:
        return False, "Image file is empty or corrupted."

    if data[:3] == b"\xff\xd8\xff":
        return (ext in {".jpg", ".jpeg"}), "image/jpeg"
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return (ext == ".png"), "image/png"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return (ext == ".webp"), "image/webp"

    return False, "File content signature does not match a valid JPG, PNG, or WEBP image."


def verify_video_signature(data: bytes, filename: str) -> tuple[bool, str]:
    """Verify extension and container magic bytes match MP4, MOV, or AVI."""
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_VIDEO_EXTENSIONS:
        return False, "Unsupported video extension. Allowed: MP4, MOV, AVI."
    if len(data) < 12:
        return False, "Video file is empty or corrupted."

    if data[4:8] == b"ftyp":
        if ext == ".mp4":
            return True, "video/mp4"
        if ext == ".mov":
            return True, "video/quicktime"
    if ext == ".mov" and data[4:8] in {b"moov", b"mdat", b"wide", b"free", b"skip"}:
        return True, "video/quicktime"
    if data[:4] == b"RIFF" and data[8:12] == b"AVI ":
        return (ext == ".avi"), "video/x-msvideo"

    return False, "File content signature does not match a valid MP4, MOV, or AVI video."


def verify_audio_signature(data: bytes, filename: str) -> tuple[bool, str]:
    """Verify extension and magic bytes match a valid WAV or MP3 audio file."""
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_AUDIO_EXTENSIONS:
        return False, "Unsupported audio extension. Allowed: WAV, MP3."
    if len(data) < 12:
        return False, "Audio file is empty or corrupted."

    # WAV: RIFF....WAVE
    if data[:4] == b"RIFF" and data[8:12] == b"WAVE":
        return (ext == ".wav"), "audio/wav"

    # MP3: ID3v2 tag header OR raw MPEG frame sync (11 set bits: 0xFF followed by 0xE0+)
    if ext == ".mp3":
        if data[:3] == b"ID3":
            return True, "audio/mpeg"
        if data[0] == 0xFF and (data[1] & 0xE0) == 0xE0:
            return True, "audio/mpeg"

    return False, "File content signature does not match a valid WAV or MP3 audio file."
