"""Turn an uploaded file into embeddable chunks, respecting Gemini Embedding 2 per-request limits.

Limits (Gemini API docs): 8,192 tokens, 6 images, audio <=180 s (MP3/WAV),
video <=120 s (MP4/MOV), PDF <=6 pages (1 page per request recommended).
"""
import io
import re
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import imageio_ffmpeg
from pypdf import PdfReader, PdfWriter

# extension -> (modality, mime type sent to Gemini)
SUPPORTED: dict[str, tuple[str, str]] = {
    ".txt": ("text", "text/plain"),
    ".md": ("text", "text/markdown"),
    ".csv": ("text", "text/csv"),
    ".json": ("text", "application/json"),
    ".html": ("text", "text/html"),
    ".htm": ("text", "text/html"),
    ".pdf": ("pdf", "application/pdf"),
    ".png": ("image", "image/png"),
    ".jpg": ("image", "image/jpeg"),
    ".jpeg": ("image", "image/jpeg"),
    ".webp": ("image", "image/webp"),
    ".heic": ("image", "image/heic"),
    ".heif": ("image", "image/heif"),
    ".mp3": ("audio", "audio/mpeg"),
    ".wav": ("audio", "audio/wav"),
    ".mp4": ("video", "video/mp4"),
    ".mov": ("video", "video/quicktime"),
}

TEXT_CHUNK_CHARS = 2000   # ~500 tokens, well under the 8,192-token limit
TEXT_OVERLAP = 200
AUDIO_SEGMENT_SEC = 170   # limit 180 s
VIDEO_SEGMENT_SEC = 115   # limit 120 s


@dataclass
class Chunk:
    modality: str
    content_text: str | None = None   # text shown to the LLM / in the GUI
    data: bytes | None = None         # media bytes to embed (None => embed content_text)
    mime_type: str | None = None
    page: int | None = None
    start_sec: float | None = None
    end_sec: float | None = None


def detect(path: Path) -> tuple[str, str]:
    try:
        return SUPPORTED[path.suffix.lower()]
    except KeyError:
        raise ValueError(f"Unsupported file type: {path.suffix}") from None


def load(path: Path) -> list[Chunk]:
    modality, mime = detect(path)
    if modality == "text":
        return _load_text(path)
    if modality == "pdf":
        return _load_pdf(path)
    if modality == "image":
        return [Chunk("image", content_text=path.name, data=path.read_bytes(), mime_type=mime)]
    seg = AUDIO_SEGMENT_SEC if modality == "audio" else VIDEO_SEGMENT_SEC
    return _load_media(path, modality, mime, seg)


def _split_text(text: str) -> list[str]:
    text = text.strip()
    if not text:
        return []
    chunks, start = [], 0
    while start < len(text):
        end = min(start + TEXT_CHUNK_CHARS, len(text))
        if end < len(text):  # prefer to break on whitespace
            ws = text.rfind(" ", start + TEXT_CHUNK_CHARS // 2, end)
            end = ws if ws > 0 else end
        chunks.append(text[start:end].strip())
        if end >= len(text):
            break
        ws = text.find(" ", end - TEXT_OVERLAP, end)  # start the overlap on a word boundary
        start = ws + 1 if ws > 0 else end - TEXT_OVERLAP
    return [c for c in chunks if c]


def _load_text(path: Path) -> list[Chunk]:
    text = path.read_text(encoding="utf-8", errors="replace")
    parts = _split_text(text)
    if not parts:
        raise ValueError("File contains no text")
    return [Chunk("text", content_text=p) for p in parts]


def _load_pdf(path: Path) -> list[Chunk]:
    reader = PdfReader(str(path))
    chunks = []
    for i, page in enumerate(reader.pages, start=1):
        writer = PdfWriter()
        writer.add_page(page)
        buf = io.BytesIO()
        writer.write(buf)
        text = (page.extract_text() or "").strip()
        chunks.append(Chunk("pdf", content_text=text or None, data=buf.getvalue(),
                            mime_type="application/pdf", page=i))
    if not chunks:
        raise ValueError("PDF has no pages")
    return chunks


def _ffmpeg() -> str:
    return imageio_ffmpeg.get_ffmpeg_exe()


def media_duration(path: Path) -> float:
    proc = subprocess.run([_ffmpeg(), "-hide_banner", "-i", str(path)],
                          capture_output=True, text=True, errors="replace")
    m = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", proc.stderr)
    if not m:
        raise ValueError("Could not read media duration")
    h, mnt, s = m.groups()
    return int(h) * 3600 + int(mnt) * 60 + float(s)


MAX_INLINE_BYTES = 15 * 1024 * 1024  # stay under Gemini's ~20 MB inline request limit


def _load_media(path: Path, modality: str, mime: str, seg_len: int) -> list[Chunk]:
    duration = media_duration(path)
    if duration <= seg_len and path.stat().st_size <= MAX_INLINE_BYTES:
        return [Chunk(modality, content_text=f"{path.name} (0s-{duration:.0f}s)", data=path.read_bytes(),
                      mime_type=mime, start_sec=0.0, end_sec=duration)]

    chunks = []
    start = 0.0
    while start < duration - 0.5:
        end = min(start + seg_len, duration)
        data, out_mime = cut_segment(path, modality, start, end)
        if len(data) > MAX_INLINE_BYTES:
            raise ValueError(f"Segment at {start:.0f}s is {len(data) // 2**20} MB after compression; too large to embed")
        chunks.append(Chunk(modality, content_text=f"{path.name} ({start:.0f}s-{end:.0f}s)",
                            data=data, mime_type=out_mime, start_sec=start, end_sec=end))
        start = end
    return chunks


def cut_segment(path: Path, modality: str, start: float, end: float) -> tuple[bytes, str]:
    """Cut [start, end) and re-encode compactly: MP3 128k for audio, <=720p H.264 ~1 Mbps for video."""
    if modality == "audio":
        ext, mime, codec = ".mp3", "audio/mpeg", ["-vn", "-c:a", "libmp3lame", "-b:a", "128k"]
    else:
        ext, mime, codec = ".mp4", "video/mp4", [
            "-vf", "scale=-2:'min(720,ih)'", "-c:v", "libx264", "-preset", "veryfast",
            "-b:v", "1M", "-maxrate", "1M", "-bufsize", "2M", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "96k"]
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / f"seg{ext}"
        cmd = [_ffmpeg(), "-hide_banner", "-loglevel", "error", "-y",
               "-ss", f"{start}", "-t", f"{end - start}", "-i", str(path), *codec, str(out)]
        subprocess.run(cmd, check=True, capture_output=True)
        return out.read_bytes(), mime


def pdf_page(path: Path, page: int) -> bytes:
    """Return a single page (1-based) of a PDF as its own PDF file."""
    writer = PdfWriter()
    writer.add_page(PdfReader(str(path)).pages[page - 1])
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()
