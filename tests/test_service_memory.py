"""A service reader's memory cap holds: past it, an allocation fails with
MemoryError in that process (a Windows job object; an address-space limit on
Linux). Needs no web framework."""
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent

CHILD = r"""
import sys
sys.path.insert(0, sys.argv[1])
from primavista.service import workers
workers._cap_memory(int(sys.argv[2]))
small = bytearray(20 * 2 ** 20)            # well under the cap
try:
    big = bytearray(int(sys.argv[3]) * 2 ** 20)
except MemoryError:
    print("capped")
else:
    print("not capped")
"""


@pytest.mark.skipif(sys.platform not in ("win32", "linux"), reason="no memory cap on this system")
def test_a_reader_past_its_memory_cap_gets_memory_error():
    # Linux caps address space, which the interpreter itself already uses a lot of
    cap = 300 if sys.platform == "win32" else 1200
    out = subprocess.run([sys.executable, "-c", CHILD, str(ROOT), str(cap), str(cap + 200)],
                         capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "capped"


def test_without_a_cap_the_same_allocation_succeeds():
    out = subprocess.run([sys.executable, "-c", CHILD, str(ROOT), "0", "500"],
                         capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "not capped"
