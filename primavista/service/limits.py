"""What the service accepts, and the checks an uploaded file passes before
the reader sees it. The checks open only the file's header (an image's size
and frame count, a PDF's page count and page sizes), so a decompression bomb
is refused before anything is decoded."""
from __future__ import annotations

import os
from dataclasses import asdict, dataclass

from ..export import MODES

FORMATS = ("musicxml", "mxl", "midi", "json")
IMAGE_MAGIC = ((b"\x89PNG\r\n\x1a\n", "png"), (b"\xff\xd8\xff", "jpeg"), (b"II*\x00", "tiff"),
               (b"MM\x00*", "tiff"), (b"BM", "bmp"), (b"RIFF", "webp"))


class Refused(ValueError):
    """An input the service will not read. status: the HTTP status to answer."""

    def __init__(self, message, status=400):
        super().__init__(message)
        self.status = status


def _env(name, default, kind=int):
    v = os.environ.get(name, "").strip()
    if not v:
        return default
    try:
        return kind(v)
    except ValueError:
        raise ValueError(f"${name}={v!r}: not a number") from None


@dataclass(frozen=True)
class Limits:
    max_upload_mb: float = 30.0          # the whole request body
    max_files: int = 20
    max_pages: int = 30                  # all files together (PDF pages, TIFF frames, images)
    max_pixels: int = 60_000_000         # per page image (a 600 dpi A3 page is ~70 Mpx)
    max_pdf_side_pt: float = 5000.0      # a PDF page's longer side (points; A0 is 3370)
    timeout_s: float = 180.0             # one request's reading
    workers: int = 2                     # reader processes
    queue: int = 16                      # requests waiting for a reader before 503
    worker_memory_mb: int = 4096         # memory cap of a reader (Windows: committed, Linux: address space)
    worker_jobs: int = 200               # a reader is replaced after this many requests
    threads: int = 2                     # network threads per reader

    @classmethod
    def from_env(cls):
        d = cls()
        return cls(max_upload_mb=_env("PRIMAVISTA_MAX_UPLOAD_MB", d.max_upload_mb, float),
                   max_files=_env("PRIMAVISTA_MAX_FILES", d.max_files),
                   max_pages=_env("PRIMAVISTA_MAX_PAGES", d.max_pages),
                   max_pixels=_env("PRIMAVISTA_MAX_PIXELS", d.max_pixels),
                   max_pdf_side_pt=_env("PRIMAVISTA_MAX_PDF_SIDE_PT", d.max_pdf_side_pt, float),
                   timeout_s=_env("PRIMAVISTA_TIMEOUT", d.timeout_s, float),
                   workers=_env("PRIMAVISTA_WORKERS", d.workers),
                   queue=_env("PRIMAVISTA_QUEUE", d.queue),
                   worker_memory_mb=_env("PRIMAVISTA_WORKER_MEMORY_MB", d.worker_memory_mb),
                   worker_jobs=_env("PRIMAVISTA_WORKER_JOBS", d.worker_jobs),
                   threads=_env("PRIMAVISTA_THREADS", d.threads))

    @property
    def max_upload_bytes(self):
        return int(self.max_upload_mb * 1024 * 1024)

    def public(self):
        d = asdict(self)
        d.pop("worker_memory_mb")
        d.pop("worker_jobs")
        return d


def kind_of(head: bytes):
    """"pdf" or an image kind from a file's first bytes, else None."""
    if head.startswith(b"%PDF-"):
        return "pdf"
    for magic, kind in IMAGE_MAGIC:
        if head.startswith(magic):
            if kind == "webp" and head[8:12] != b"WEBP":
                return None
            return kind
    return None


def check_image(path, limits: Limits):
    """Pages (frames) of an image file, refusing bombs and oversize frames."""
    import warnings

    from PIL import Image
    Image.MAX_IMAGE_PIXELS = limits.max_pixels
    with warnings.catch_warnings():
        warnings.simplefilter("error", Image.DecompressionBombWarning)
        try:
            with Image.open(path) as im:
                n = getattr(im, "n_frames", 1) or 1
                if n > limits.max_pages:
                    raise Refused(f"{n} pages in one image (at most {limits.max_pages})", 413)
                for k in range(n):
                    if k:
                        im.seek(k)
                    w, h = im.size
                    if w * h > limits.max_pixels:
                        raise Refused(f"an image of {w} x {h} pixels (at most {limits.max_pixels} a page)", 413)
                    if w < 16 or h < 16:
                        raise Refused(f"an image of {w} x {h} pixels is too small to hold music", 422)
        except (Image.DecompressionBombError, Image.DecompressionBombWarning) as e:
            raise Refused(f"image too large ({e})", 413) from None
        except Refused:
            raise
        except Exception as e:  # noqa: BLE001  (PIL raises many kinds on a broken file)
            raise Refused(f"cannot read the image ({type(e).__name__})", 415) from None
    return n


def check_pdf(path, limits: Limits):
    """Pages of a PDF, refusing too many or absurdly large pages."""
    try:
        import pypdfium2 as pdfium
    except ImportError:
        raise Refused("PDF input is not installed on this server (pypdfium2)", 415) from None
    try:
        with open(path, "rb") as f:
            doc = pdfium.PdfDocument(f.read())
    except Exception as e:  # noqa: BLE001
        raise Refused(f"cannot read the PDF ({type(e).__name__})", 415) from None
    try:
        n = len(doc)
        if n == 0:
            raise Refused("the PDF has no pages", 422)
        if n > limits.max_pages:
            raise Refused(f"{n} pages (at most {limits.max_pages})", 413)
        for i in range(n):
            w, h = doc[i].get_size()
            if max(w, h) > limits.max_pdf_side_pt:
                raise Refused(f"page {i + 1} is {w:.0f} x {h:.0f} points (at most "
                              f"{limits.max_pdf_side_pt:.0f} on a side)", 413)
    finally:
        doc.close()
    return n


def check_files(paths, limits: Limits):
    """Refuse the request's files unless every one is a readable image or
    PDF within the limits. Returns the total page count."""
    if not paths:
        raise Refused("no file uploaded", 400)
    if len(paths) > limits.max_files:
        raise Refused(f"{len(paths)} files (at most {limits.max_files})", 413)
    total = 0
    for p in paths:
        with open(p, "rb") as f:
            head = f.read(16)
        kind = kind_of(head)
        if kind is None:
            raise Refused(f"{os.path.basename(p)}: not a PDF or a PNG, JPEG, TIFF, BMP or WebP image", 415)
        total += check_pdf(p, limits) if kind == "pdf" else check_image(p, limits)
        if total > limits.max_pages:
            raise Refused(f"more than {limits.max_pages} pages in all", 413)
    return total


def check_options(fmt, doubt, doubt_below, staves):
    if fmt not in FORMATS:
        raise Refused(f"format {fmt!r}: use one of {', '.join(FORMATS)}", 400)
    if doubt not in MODES:
        raise Refused(f"doubt {doubt!r}: use one of {', '.join(MODES)}", 400)
    if not 0.0 <= doubt_below <= 1.0:
        raise Refused("doubt_below must be between 0 and 1", 400)
    if staves is not None and not 1 <= staves <= 8:
        raise Refused("staves must be between 1 and 8", 400)
