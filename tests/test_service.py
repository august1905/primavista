"""The HTTP service: a page in, the score out in every format; refusals for
what it must not read (too large, too many pages, decompression bombs, not a
picture); a reading past the time limit answered and its reader replaced; no
file left behind; the API key; the committed OpenAPI schema is current."""
import io
import json
import struct
import xml.etree.ElementTree as ET
import zlib
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
pytest.importorskip("multipart")
from fastapi.testclient import TestClient  # noqa: E402

from primavista.service.app import create_app, openapi_schema  # noqa: E402
from primavista.service.limits import Limits  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
PAGE = ROOT / "examples" / "page.png"
KEY = "test-key"
H = {"X-API-Key": KEY}


@pytest.fixture(scope="module")
def work(tmp_path_factory):
    return tmp_path_factory.mktemp("service-work")


@pytest.fixture(scope="module")
def client(work):
    app = create_app(Limits(workers=1, threads=2, max_pages=3, timeout_s=300), api_key=KEY, work_root=str(work))
    with TestClient(app) as c:
        yield c


def _png_header(w, h):
    """A PNG that claims w x h pixels (a decompression bomb's header)."""
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    ihdr = struct.pack(">IIBBBBB", w, h, 1, 0, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(b"\0" * 64)) + \
        chunk(b"IEND", b"")


def _pdf(pages):
    pdfium = pytest.importorskip("pypdfium2")
    doc = pdfium.PdfDocument.new()
    for _ in range(pages):
        doc.new_page(595, 842)
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def _post(client, files, **params):
    return client.post("/v1/read", params=params, headers=H,
                       files=[("files", (name, data)) for name, data in files])


def test_health_and_limits(client):
    r = client.get("/health")
    assert r.status_code == 200
    h = r.json()
    assert h["status"] == "ok" and h["readers"] == 1 and h["model"]["backend"] in ("onnx", "torch")
    lim = client.get("/v1/limits", headers=H).json()
    assert lim["max_pages"] == 3 and "worker_memory_mb" not in lim


def test_a_page_comes_back_as_marked_musicxml(client):
    r = _post(client, [("my page.png", PAGE.read_bytes())], doubt="color", doubt_below=0.99, title="T")
    assert r.status_code == 200, r.text
    assert r.headers["content-type"].startswith("application/vnd.recordare.musicxml+xml")
    assert r.headers["x-primavista-systems"] == "5/5"
    bad = r.headers["x-primavista-doubtful-bars"].split()
    root = ET.fromstring(r.content)
    assert root.findtext("work/work-title") == "T"
    colored = {m.get("number") for m in root.iter("measure") if any(n.get("color") for n in m.iter("note"))}
    assert colored and colored == set(bad)


def test_the_json_answer_holds_report_and_score(client):
    r = _post(client, [("page.png", PAGE.read_bytes())], format="json")
    assert r.status_code == 200 and r.headers["content-type"] == "application/json"
    js = r.json()
    rep = js["report"]
    assert rep["ok"] and len(rep["systems"]) == 5 and len(rep["bars"]) >= 10
    assert rep["source"] == ["01-page.png"]
    assert ET.fromstring(js["musicxml"].encode()).tag == "score-partwise"


def test_midi_comes_back(client):
    r = _post(client, [("page.png", PAGE.read_bytes())], format="midi")
    assert r.status_code == 200 and r.content[:4] == b"MThd" and r.headers["content-type"] == "audio/midi"
    assert 'filename="score.mid"' in r.headers["content-disposition"]


def test_what_must_not_be_read_is_refused(client):
    assert _post(client, [("x.txt", b"hello, this is not music")]).status_code == 415
    assert _post(client, [("x.png", b"\x89PNG\r\n\x1a\n broken")]).status_code == 415
    r = _post(client, [("bomb.png", _png_header(40000, 40000))])
    assert r.status_code == 413 and "large" in r.json()["detail"]
    r = _post(client, [("long.pdf", _pdf(4))])
    assert r.status_code == 413 and "pages" in r.json()["detail"]
    assert _post(client, [("blank.pdf", _pdf(1))]).status_code == 422          # no music on it
    assert _post(client, [(f"{k}.png", PAGE.read_bytes()) for k in range(25)]).status_code == 413
    assert _post(client, [("p.png", PAGE.read_bytes())], doubt_below=3).status_code == 422
    assert _post(client, [("p.png", PAGE.read_bytes())], format="pdf").status_code == 422
    assert client.post("/v1/read", headers=H).status_code == 422                # no file


def test_the_api_key_is_required(client):
    assert client.get("/v1/limits").status_code == 401
    assert client.post("/v1/read", files=[("files", ("p.png", PAGE.read_bytes()))]).status_code == 401
    assert client.get("/v1/limits", headers={"Authorization": f"Bearer {KEY}"}).status_code == 200
    assert client.get("/health").status_code == 200                              # (no key needed)


def test_an_upload_over_the_limit_is_refused_before_reading(work):
    app = create_app(Limits(max_upload_mb=0.05), api_key="", work_root=str(work), start_readers=False)
    with TestClient(app) as c:
        r = c.post("/v1/read", files=[("files", ("p.png", PAGE.read_bytes()))])
        assert r.status_code == 413


def test_a_reading_past_the_time_limit_is_cut_and_its_reader_replaced(work):
    app = create_app(Limits(workers=1, threads=2, timeout_s=0.5), api_key="", work_root=str(work))
    with TestClient(app) as c:
        r = c.post("/v1/read", files=[("files", ("p.png", PAGE.read_bytes()))])
        assert r.status_code == 504
        r = c.post("/v1/read", files=[("files", ("b.png", _png_header(40000, 40000)))])  # a fresh reader answers
        assert r.status_code == 413
        assert app.state.pool.replaced >= 1


def test_no_file_is_left_behind(client, work):
    _post(client, [("x.png", _png_header(40000, 40000))])
    assert list(work.iterdir()) == []


def _shape(schema):
    """What a client depends on: paths, methods, parameters, status codes
    (not the wording a FastAPI version gives the rest)."""
    out = {}
    for path, ops in schema["paths"].items():
        for method, op in ops.items():
            out[f"{method.upper()} {path}"] = (sorted(p["name"] for p in op.get("parameters", [])),
                                               sorted(op.get("responses", {})))
    return out


def test_the_committed_openapi_schema_is_current():
    committed = json.loads((ROOT / "docs" / "openapi.json").read_text(encoding="utf-8"))
    assert _shape(committed) == _shape(openapi_schema()), \
        "docs/openapi.json is stale: python -m primavista.service --write-openapi docs/openapi.json"
    assert "POST /v1/read" in _shape(committed)
    assert "X-API-Key" in json.dumps(committed["components"]["securitySchemes"])


def test_a_born_digital_pdf_is_read_from_its_vectors(client):
    pytest.importorskip("fontTools")
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import vecpdf_fixture as FX
    pdf = FX.make_pdf(FX.piano_page(), "smufl")
    r = _post(client, [("v.pdf", pdf)], format="json", pdf_mode="vector")
    assert r.status_code == 200, r.text
    assert r.json()["report"]["pages"][0]["read"].startswith("vectors")
    assert _post(client, [("v.pdf", pdf)], pdf_mode="scan").status_code == 422
