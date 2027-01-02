"""python -m primavista.service [--host H] [--port P] [--write-openapi FILE]"""
from __future__ import annotations

import argparse
import json
import sys


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m primavista.service",
                                 description="Serve Primavista over HTTP (see primavista/service/app.py).")
    ap.add_argument("--host", default="127.0.0.1", help="default 127.0.0.1 (0.0.0.0 to serve other machines)")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--write-openapi", metavar="FILE", help="write the OpenAPI schema and exit")
    a = ap.parse_args(argv)
    from ..threads import cap_blas
    cap_blas()                   # before NumPy loads; the reader processes inherit it
    from .app import create_app, openapi_schema
    if a.write_openapi:
        with open(a.write_openapi, "w", encoding="utf-8", newline="\n") as f:
            json.dump(openapi_schema(), f, indent=1, sort_keys=True)
            f.write("\n")
        return 0
    import uvicorn
    uvicorn.run(create_app(), host=a.host, port=a.port, workers=1, log_level="info", access_log=True,
                timeout_keep_alive=5, server_header=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
