"""Output formats beside plain MusicXML: compressed MusicXML (.mxl), MIDI,
and the doubt marks and version stamp inside the MusicXML."""
from .doubt import CONFIDENCE_KEYS, DEFAULT_BELOW, MODES, bar_confidence, mark, stamp  # noqa: F401
from .midi import to_midi  # noqa: F401
from .mxl import from_mxl, to_mxl  # noqa: F401

FORMATS = {".musicxml": "musicxml", ".xml": "musicxml", ".mxl": "mxl", ".mid": "midi", ".midi": "midi",
           ".json": "json"}
MEDIA_TYPES = {"musicxml": "application/vnd.recordare.musicxml+xml",
               "mxl": "application/vnd.recordare.musicxml",
               "midi": "audio/midi",
               "json": "application/json"}
SUFFIXES = {"musicxml": ".musicxml", "mxl": ".mxl", "midi": ".mid", "json": ".json"}


def format_of(path):
    """The output format a file name asks for (by its extension)."""
    import os
    ext = os.path.splitext(str(path))[1].lower()
    if ext not in FORMATS:
        raise ValueError(f"{path}: unknown output format {ext or '(no extension)'} "
                         f"(use {', '.join(sorted(FORMATS))})")
    return FORMATS[ext]
