# Security

primavista runs on your own computer. It opens no network connections, starts no
other programs, and writes only the output file and, with `--keep`, that folder.

- The model is a `safetensors` file: numbers only. It is never unpickled, so a
  model file cannot run code.
- Page images and PDFs are decoded by Pillow, OpenCV and PDFium. Keep those up to
  date if you read files from people you don't trust.

To report a problem, use "Report a vulnerability" on this repository's Security
tab rather than a public issue.
