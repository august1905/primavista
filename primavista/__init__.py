"""primavista: reads pictures of printed sheet music into MusicXML.

    import primavista
    score = primavista.read("page.png")
    score.save("page.musicxml")

See primavista.api for the Score it returns and read_many for batches."""
__version__ = "0.1.0"

__all__ = ["read", "read_many", "Score", "System", "Bar", "Note", "ReadError", "__version__"]


def __getattr__(name):
    if name in ("read", "read_many", "Score", "System", "Bar", "Note", "ReadError"):
        from . import api
        return getattr(api, name)
    raise AttributeError(f"module 'primavista' has no attribute {name!r}")
