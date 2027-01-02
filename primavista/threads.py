"""Thread pools Primavista does not need, kept small before they are made.

When NumPy is imported, its OpenBLAS starts a thread per core and commits a
buffer for each: about 24 MB a thread, 0.56 GB of committed memory on a
20-thread CPU, before anything is read. Primavista's own NumPy work is
small matrices, as fast on one BLAS thread; the network's threads (PyTorch,
ONNX Runtime) are set apart from these. cap_blas() must run before NumPy is
first imported: the command line, the service and the bench scripts call it
first. A value already in the environment is kept.

It also sets MIMALLOC_PURGE_DELAY=0 (unless set): PyTorch's allocator on
Windows (mimalloc) keeps freed pages for a while before it returns them,
so a process reading page after page held about 1.9 GB between pages; it
returns them at once, 0.9 GB between pages, for about 4% more time
(24 rendered four-staff pages, one worker). mimalloc reads it when it
starts, so this too must run before the first heavy import.

This module imports nothing heavy (it runs before NumPy loads)."""
from __future__ import annotations

import os
import sys


def cap_blas(n=1):
    """OPENBLAS_NUM_THREADS = n unless it is set. True if NumPy is not loaded
    yet (the cap holds for this process and the processes it starts)."""
    if "numpy" in sys.modules:
        return False
    os.environ.setdefault("OPENBLAS_NUM_THREADS", str(int(n)))
    os.environ.setdefault("MIMALLOC_PURGE_DELAY", "0")
    return True
