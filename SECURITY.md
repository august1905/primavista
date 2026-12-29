# Security

primavista runs on your own computer. It opens no network connections, starts no
other programs, and writes only the output file and, with `--keep`, that folder.

- The model is a `safetensors` file, or an ONNX graph of the same numbers: no
  pickles, so a model file cannot run code. The ONNX file names the checkpoint it
  was made from (its SHA-256); by default it is used only when they match.
- Page images and PDFs are decoded by Pillow, OpenCV and PDFium. Keep those up to
  date if you read files from people you don't trust.

The HTTP service (`python -m primavista.service`) is the one part that listens on
the network. It binds to 127.0.0.1 unless told otherwise, and:

- checks every upload's kind from its first bytes, an image's size from its
  header and a PDF's page count and page sizes, before any image is decoded or
  page rendered (a decompression bomb is refused, not opened; PDF pages are
  rendered at most 7000 pixels on a side);
- reads in separate processes that it kills past a time limit, caps in memory
  (`PRIMAVISTA_WORKER_MEMORY_MB`, 4096: committed memory on Windows, address
  space on Linux) and replaces after a number of requests;
- keeps each request's files in a folder of its own, deleted when the answer is
  sent, whatever happened; it logs only the request line;
- caps the request body, the files, pages and pixels per request
  (`PRIMAVISTA_MAX_*`) and the queue (answering 503 when full);
- requires an `X-API-Key` header when `PRIMAVISTA_API_KEY` is set. It has no TLS
  and no rate limit per client: put it behind a reverse proxy for that.

The Docker image runs as a non-root user and needs no writable disk but `/tmp`.

To report a problem, use "Report a vulnerability" on this repository's Security
tab rather than a public issue.
