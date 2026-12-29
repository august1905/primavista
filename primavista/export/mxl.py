"""Compressed MusicXML (.mxl): a zip holding the score and
META-INF/container.xml naming it (MusicXML 4.0, "compressed file format")."""
from __future__ import annotations

import io
import zipfile

MIMETYPE = "application/vnd.recordare.musicxml"
MEDIA_TYPE = "application/vnd.recordare.musicxml+xml"
_STAMP = (2000, 1, 1, 0, 0, 0)       # fixed file times: the same score gives the same bytes
MAX_ROOT_BYTES = 200 * 1024 * 1024

CONTAINER = f"""<?xml version="1.0" encoding="UTF-8"?>
<container>
  <rootfiles>
    <rootfile full-path="score.musicxml" media-type="{MEDIA_TYPE}"/>
  </rootfiles>
</container>
"""


def _info(name, compress):
    zi = zipfile.ZipInfo(name, _STAMP)
    zi.compress_type = zipfile.ZIP_DEFLATED if compress else zipfile.ZIP_STORED
    zi.external_attr = 0o644 << 16
    return zi


def to_mxl(musicxml):
    """MusicXML text (str or UTF-8 bytes) -> .mxl bytes. The `mimetype`
    entry comes first and uncompressed, as the format asks."""
    data = musicxml.encode("utf-8") if isinstance(musicxml, str) else bytes(musicxml)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr(_info("mimetype", False), MIMETYPE)
        z.writestr(_info("META-INF/container.xml", True), CONTAINER)
        z.writestr(_info("score.musicxml", True), data)
    return buf.getvalue()


def from_mxl(data):
    """.mxl bytes -> the MusicXML text of its root file."""
    import xml.etree.ElementTree as ET
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        root = ET.fromstring(z.read("META-INF/container.xml"))
        rf = root.find("rootfiles/rootfile")
        if rf is None or not rf.get("full-path"):
            raise ValueError("not a compressed MusicXML file (no root file)")
        info = z.getinfo(rf.get("full-path"))
        if info.file_size > MAX_ROOT_BYTES:
            raise ValueError("root file too large")
        return z.read(info).decode("utf-8")
