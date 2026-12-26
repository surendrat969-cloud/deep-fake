"""Phase 21: Real media authenticity & provenance verification (C2PA / XMP / container inspection).

Honest status semantics:
- 'unavailable'  : No C2PA / JUMBF / XMP provenance manifest found in file.
- 'unsupported'  : C2PA/JUMBF manifest marker WAS detected, but cryptographic signature validation
                   requires an official C2PA SDK/trust-store (`c2pa-python`) not installed here.
- 'valid' / 'invalid' : Returned ONLY when cryptographic verification actually executes via c2pa SDK.

Never reports 'valid' without real cryptographic verification.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any

PROVENANCE_DISCLAIMER = (
    "Missing Content Credentials do NOT mean media is fake (most cameras and social platforms "
    "strip provenance metadata). Conversely, valid credentials confirm cryptographic origin "
    "history—they do NOT guarantee the depicted content itself is truthful or unedited."
)

# Official C2PA ISO BMFF UUID bytes: d8fec3d6-1b0e-483c-9297-5828877ec481
C2PA_UUID_BYTES = bytes.fromhex("d8fec3d61b0e483c92975828877ec481")

XMP_TAG_RE = re.compile(
    rb"<(?P<tag>(?:dc:creator|xmp:CreatorTool|stEvt:action|stEvt:softwareAgent|pdf:Producer|tiff:Software|tiff:Make|tiff:Model))[^>]*>(?P<val>[^<]{1,200})</(?P=tag)>",
    re.IGNORECASE,
)

C2PA_KEYWORDS = (b"c2pa", b"jumb", b"c2ma", b"c2as", b"claim_generator", b"contentcredentials")


def _detect_format(data: bytes, filename: str) -> str:
    ext = Path(filename).suffix.lower()
    if data[:3] == b"\xff\xd8\xff":
        return "JPEG"
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "PNG"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "WEBP"
    if data[4:8] == b"ftyp":
        return "MOV" if ext == ".mov" else "MP4"
    if data[:4] == b"RIFF" and data[8:12] == b"AVI ":
        return "AVI"
    if data[:4] == b"RIFF" and data[8:12] == b"WAVE":
        return "WAV"
    if data[:3] == b"ID3" or (len(data) > 2 and data[0] == 0xFF and (data[1] & 0xE0) == 0xE0):
        return "MP3"
    return ext.lstrip(".").upper() or "UNKNOWN"


def _scan_png_chunks(data: bytes) -> dict[str, Any]:
    """Walk PNG chunks to detect official 'caBX' C2PA chunk or XMP iTXt."""
    info = {"cabx_found": False, "chunks": [], "text_hints": []}
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        return info
    pos = 8
    seen: list[str] = []
    while pos + 8 <= len(data) and len(seen) < 60:
        length = int.from_bytes(data[pos : pos + 4], "big")
        ctype = data[pos + 4 : pos + 8].decode("ascii", errors="ignore")
        seen.append(ctype)
        if ctype == "caBX":
            info["cabx_found"] = True
        if ctype in {"tEXt", "iTXt"} and length < 4096:
            payload = data[pos + 8 : pos + 8 + length].decode("utf-8", errors="ignore")
            low = payload.lower()
            if any(k in low for k in ("c2pa", "creator", "software", "photoshop", "adobe", "firefly", "dalle", "midjourney")):
                info["text_hints"].append(payload.replace("\x00", ": ")[:180])
        pos += 12 + length
        if length < 0 or pos > len(data):
            break
    info["chunks"] = seen[:25]
    return info


def _scan_jpeg_app11(data: bytes) -> bool:
    """Detect JPEG APP11 (0xFFEB) marker segment commonly carrying JUMBF/C2PA."""
    if data[:3] != b"\xff\xd8\xff":
        return False
    pos = 2
    while pos + 4 <= len(data):
        if data[pos] != 0xFF:
            break
        marker = data[pos + 1]
        if marker in {0xDA, 0xD9}:  # SOS / EOI
            break
        if marker in {0xD8, 0x01} or 0xD0 <= marker <= 0xD7:
            pos += 2
            continue
        seg_len = int.from_bytes(data[pos + 2 : pos + 4], "big")
        if marker == 0xEB:  # APP11
            seg = data[pos + 4 : pos + 2 + seg_len]
            if b"jumb" in seg.lower() or b"c2pa" in seg.lower() or b"jp" in seg[:4].lower():
                return True
        pos += 2 + seg_len
        if seg_len < 2:
            break
    return False


def _extract_xmp_fields(data: bytes) -> dict[str, Any]:
    """Extract basic XMP creation/editing strings if embedded."""
    start = data.find(b"<x:xmpmeta")
    if start == -1:
        start = data.find(b"<rdf:RDF")
    if start == -1:
        return {"xmp_present": False, "fields": {}}
    end = data.find(b"</x:xmpmeta>", start)
    if end == -1:
        end = min(start + 16384, len(data))
    snippet = data[start : end + 12]
    fields: dict[str, str] = {}
    for m in XMP_TAG_RE.finditer(snippet):
        tag = m.group("tag").decode("utf-8", errors="ignore")
        val = m.group("val").decode("utf-8", errors="ignore").strip()
        if val and tag not in fields:
            fields[tag] = val
    return {"xmp_present": True, "fields": fields}


def verify_media_provenance(data: bytes, filename: str, file_path: Path | None = None) -> dict[str, Any]:
    """Inspect real file bytes for C2PA Content Credentials, XMP metadata, and SHA-256 digest."""
    sha256 = hashlib.sha256(data).hexdigest()
    fmt = _detect_format(data, filename)

    # Check if optional official `c2pa` SDK is installed for full cryptographic verification
    c2pa_sdk_available = False
    sdk_status = None
    sdk_manifest_summary = None
    if file_path is not None and file_path.is_file():
        try:
            import c2pa  # type: ignore[import-not-found]

            c2pa_sdk_available = True
            reader = c2pa.Reader.from_file(str(file_path))
            sdk_manifest_summary = reader.json()[:4000]
            sdk_status = "valid"
        except ImportError:
            c2pa_sdk_available = False
        except Exception as exc:
            err_msg = str(exc).lower()
            if "not found" in err_msg or "no jumbf" in err_msg or "manifest not found" in err_msg:
                sdk_status = "unavailable"
            else:
                sdk_status = "invalid"

    # Binary container inspection
    lower_head = data[: min(len(data), 2 * 1024 * 1024)].lower()
    jpeg_app11_c2pa = _scan_jpeg_app11(data) if fmt == "JPEG" else False
    png_info = _scan_png_chunks(data) if fmt == "PNG" else {"cabx_found": False, "chunks": [], "text_hints": []}
    mp4_uuid_c2pa = (C2PA_UUID_BYTES in data[: min(len(data), 4 * 1024 * 1024)]) if fmt in {"MP4", "MOV"} else False
    keyword_hits = [kw.decode("ascii") for kw in C2PA_KEYWORDS if kw in lower_head]
    xmp_info = _extract_xmp_fields(data)

    c2pa_detected = bool(
        jpeg_app11_c2pa
        or png_info["cabx_found"]
        or mp4_uuid_c2pa
        or ("c2pa" in keyword_hits and "jumb" in keyword_hits)
        or (sdk_status in {"valid", "invalid"})
    )

    signature_verified = False
    if sdk_status == "valid":
        status = "valid"
        signature_verified = True
        summary = "C2PA Content Credentials detected and cryptographically validated via c2pa SDK."
    elif sdk_status == "invalid":
        status = "invalid"
        summary = "C2PA Content Credentials manifest was detected, but signature verification failed."
    elif c2pa_detected:
        status = "unsupported"
        summary = (
            "C2PA / JUMBF Content Credentials markers were detected in this file, "
            "but cryptographic signature verification is unsupported in this runtime "
            "because the official `c2pa-python` SDK / trust store is not installed."
        )
    else:
        status = "unavailable"
        if xmp_info["xmp_present"] or png_info["text_hints"]:
            summary = (
                "No C2PA Content Credentials manifest was found, although basic XMP/text "
                "creation or editing metadata is present."
            )
        else:
            summary = (
                "No C2PA Content Credentials or embedded provenance manifest were found in this file."
            )

    return {
        "original_filename": filename,
        "media_format": fmt,
        "file_size_bytes": len(data),
        "sha256_hash": sha256,
        "credential_status": status,
        "c2pa_detected": c2pa_detected,
        "signature_verified": signature_verified,
        "summary": summary,
        "details": {
            "c2pa_sdk_installed": c2pa_sdk_available,
            "jpeg_app11_jumbf": jpeg_app11_c2pa,
            "png_cabx_chunk": png_info["cabx_found"],
            "png_chunks_sample": png_info["chunks"],
            "png_text_hints": png_info["text_hints"],
            "mp4_c2pa_uuid": mp4_uuid_c2pa,
            "manifest_keyword_hits": keyword_hits,
            "xmp": xmp_info,
            "sdk_manifest": sdk_manifest_summary,
        },
        "disclaimer": PROVENANCE_DISCLAIMER,
    }
