"""The HTTP service: upload pages, get the score back.

    pip install primavista[service]
    python -m primavista.service --port 8000          # or: docker run -p 8000:8000 primavista

    curl -F "files=@page1.png" -F "files=@page2.png" \\
         "http://localhost:8000/v1/read?format=mxl&doubt=color" -o score.mxl

Endpoints (the OpenAPI schema is at /openapi.json, docs/openapi.json in the
repository; interactive docs at /docs):

    GET  /health      liveness and the model in use
    GET  /v1/limits   what a request may hold
    POST /v1/read     files (multipart, one piece, pages in order) ->
                      MusicXML, MXL, MIDI or JSON (report + MusicXML)

Uploads and every file made while reading live in a folder of their own that
is deleted when the request ends; nothing is logged but the request line.
Readings run in separate reader processes (service.workers) with a time
limit. Limits come from PRIMAVISTA_* environment variables (service.limits);
PRIMAVISTA_API_KEY, if set, is required in an X-API-Key header."""
from __future__ import annotations

import contextlib
import os
import re
import secrets
import shutil
import tempfile
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, File, HTTPException, Query, Request, Security, UploadFile
from fastapi.responses import JSONResponse, Response
from fastapi.security import APIKeyHeader
from pydantic import BaseModel

from .. import __version__
from ..export import MEDIA_TYPES, SUFFIXES
from .limits import Limits, Refused, check_options, kind_of
from .workers import Busy, Pool, TimedOut

CHUNK = 1 << 20
API_KEY = APIKeyHeader(name="X-API-Key", auto_error=False,
                       description="needed when the server sets PRIMAVISTA_API_KEY (or send it as a Bearer token)")
EXT = {"pdf": ".pdf", "png": ".png", "jpeg": ".jpg", "tiff": ".tif", "bmp": ".bmp", "webp": ".webp"}


class Health(BaseModel):
    status: str
    version: str
    readers: int
    model: dict


class Problem(BaseModel):
    detail: str


ERRORS = {400: {"model": Problem, "description": "bad options"},
          401: {"model": Problem, "description": "missing or wrong API key"},
          413: {"model": Problem, "description": "upload, pages or pixels over the limits"},
          415: {"model": Problem, "description": "not a PDF or a supported image"},
          422: {"model": Problem, "description": "no music found, or nothing could be read"},
          503: {"model": Problem, "description": "every reader busy"},
          504: {"model": Problem, "description": "reading took longer than the time limit"}}


class BodyLimit:
    """ASGI middleware: refuse a request body over `limit` bytes, by its
    Content-Length or while it streams in (chunked uploads)."""

    def __init__(self, app, limit):
        self.app, self.limit = app, limit

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        for k, v in scope.get("headers") or []:
            if k == b"content-length" and v.isdigit() and int(v) > self.limit:
                return await self._refuse(send)
        seen, tripped = 0, False

        async def counted():
            nonlocal seen, tripped
            msg = await receive()
            if msg["type"] == "http.request":
                seen += len(msg.get("body", b""))
                if seen > self.limit:
                    tripped = True
                    raise _TooLarge()
            return msg

        async def guarded(msg):
            if not tripped:            # past the limit, whatever the app answers is replaced
                await send(msg)
        try:
            await self.app(scope, counted, guarded)
        except _TooLarge:
            pass
        if tripped:
            await self._refuse(send)

    async def _refuse(self, send):
        body = b'{"detail":"upload larger than the limit"}'
        await send({"type": "http.response.start", "status": 413,
                    "headers": [(b"content-type", b"application/json"),
                                (b"content-length", str(len(body)).encode()), (b"connection", b"close")]})
        await send({"type": "http.response.body", "body": body})


class _TooLarge(Exception):
    pass


def _safe_name(name, k, kind):
    stem = os.path.splitext(os.path.basename(str(name or "")).replace("\\", "/").split("/")[-1])[0]
    stem = re.sub(r"[^A-Za-z0-9._ -]+", "_", stem).strip(" .")[:60] or "page"
    return f"{k:02d}-{stem}{EXT[kind]}"


def create_app(limits: Limits | None = None, api_key: str | None = None, work_root: str | None = None,
               start_readers: bool = True) -> FastAPI:
    """The FastAPI application. limits: default Limits.from_env(); api_key:
    default $PRIMAVISTA_API_KEY; work_root: where request folders are made
    (default the system's temporary folder)."""
    limits = limits or Limits.from_env()
    key = (api_key if api_key is not None else os.environ.get("PRIMAVISTA_API_KEY")) or None
    pool = Pool(limits)

    @contextlib.asynccontextmanager
    async def lifespan(app):
        if start_readers:
            await pool.start()
        try:
            yield
        finally:
            await pool.stop()

    app = FastAPI(title="Primavista", version=__version__, lifespan=lifespan,
                  description="Reads pictures of printed sheet music (images, PDFs) into MusicXML, "
                              "compressed MusicXML or MIDI, with a confidence for every bar.",
                  license_info={"name": "MIT"})
    app.state.pool, app.state.limits = pool, limits

    def authorize(request: Request, x_api_key: Annotated[str | None, Security(API_KEY)] = None):
        if key is None:
            return
        got = x_api_key or ""
        auth = request.headers.get("authorization") or ""
        if auth.lower().startswith("bearer "):
            got = got or auth[7:]
        if not secrets.compare_digest(got.encode(), key.encode()):
            raise HTTPException(401, "missing or wrong API key")

    @app.exception_handler(Refused)
    async def refused(request, e: Refused):
        return JSONResponse({"detail": str(e)}, status_code=e.status)

    @app.get("/health", response_model=Health, tags=["service"])
    async def health():
        """Liveness: the version, the reader processes alive and the model."""
        n = pool.alive()
        return Health(status="ok" if n else "starting", version=__version__, readers=n, model=pool.info)

    @app.get("/v1/limits", tags=["service"], dependencies=[Depends(authorize)])
    async def get_limits() -> dict:
        """What one request may hold."""
        return limits.public()

    @app.post("/v1/read", tags=["read"], dependencies=[Depends(authorize)], responses={
        200: {"description": "the score (MusicXML, MXL or MIDI), or for format=json the report and "
                             "the MusicXML",
              "content": {MEDIA_TYPES["musicxml"]: {}, MEDIA_TYPES["mxl"]: {}, MEDIA_TYPES["midi"]: {},
                          "application/json": {}},
              "headers": {"X-Primavista-Systems": {"description": "systems read / found",
                                                   "schema": {"type": "string"}},
                          "X-Primavista-Doubtful-Bars": {"description": "measure numbers of the doubtful bars",
                                                         "schema": {"type": "string"}}}},
        **ERRORS})
    async def read(
        files: Annotated[list[UploadFile], File(description="the pages of one piece, in order: PDFs and "
                                                            "PNG, JPEG, TIFF, BMP or WebP images")],
        format: Annotated[Literal["musicxml", "mxl", "midi", "json"], Query()] = "musicxml",
        doubt: Annotated[Literal["off", "color", "words"],
                         Query(description="mark doubtful bars in the MusicXML")] = "off",
        doubt_below: Annotated[float, Query(ge=0, le=1, description="a bar under this confidence is "
                                                                    "doubtful")] = 0.5,
        staves: Annotated[int | None, Query(ge=1, le=8, description="staves per system, a hint")] = None,
        title: Annotated[str | None, Query(max_length=200)] = None,
        pdf_mode: Annotated[Literal["auto", "vector", "raster"],
                            Query(description="born-digital PDFs: read from their vectors when they name their "
                                              "symbols (auto), whenever they have vector staves (vector), or "
                                              "always from pixels (raster)")] = "auto",
    ):
        """Read the uploaded pages as one piece of music."""
        check_options(format, doubt, doubt_below, staves)
        if len(files) > limits.max_files:
            raise Refused(f"{len(files)} files (at most {limits.max_files})", 413)
        folder = tempfile.mkdtemp(prefix="pv-req-", dir=work_root)
        try:
            paths = []
            for k, f in enumerate(files, 1):
                head = await f.read(16)
                kind = kind_of(head)
                if kind is None:
                    raise Refused(f"file {k}: not a PDF or a PNG, JPEG, TIFF, BMP or WebP image", 415)
                p = os.path.join(folder, _safe_name(f.filename, k, kind))
                with open(p, "wb") as out:
                    out.write(head)
                    while chunk := await f.read(CHUNK):
                        out.write(chunk)
                await f.close()
                paths.append(p)
            job = {"files": paths, "folder": folder, "format": format, "doubt": doubt,
                   "doubt_below": doubt_below, "staves": staves, "title": title, "pdf_mode": pdf_mode}
            try:
                got = await pool.run(job)
            except Busy as e:
                raise HTTPException(503, str(e), headers={"Retry-After": "10"}) from None
            except TimedOut as e:
                raise HTTPException(504, str(e)) from None
        finally:
            shutil.rmtree(folder, ignore_errors=True)
        if got[0] != "ok":
            raise HTTPException(got[1], got[2])
        _, body, report, seconds = got
        read_n = sum(s["read"] for s in report["systems"])
        headers = {"X-Primavista-Systems": f"{read_n}/{len(report['systems'])}",
                   "X-Primavista-Doubtful-Bars": " ".join(str(d["number"]) for d in report["doubtful"]),
                   "X-Primavista-Seconds": f"{seconds:g}", "X-Primavista-Version": __version__,
                   "Cache-Control": "no-store"}
        if format != "json":
            headers["Content-Disposition"] = f'attachment; filename="score{SUFFIXES[format]}"'
        return Response(body, media_type=MEDIA_TYPES[format], headers=headers)

    app.add_middleware(BodyLimit, limit=limits.max_upload_bytes)
    return app


def openapi_schema(app=None) -> dict:
    """The service's OpenAPI document (written to docs/openapi.json)."""
    app = app or create_app(Limits(), api_key="", start_readers=False)
    return app.openapi()
