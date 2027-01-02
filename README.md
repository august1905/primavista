# primavista

*A prima vista*: Italian for playing music at first sight.

Reads pictures of printed sheet music into MusicXML, which MuseScore, Finale,
Sibelius and Dorico can open. It was built for piano music and for pictures that
aren't clean scans: video frames, screenshots, old prints, phone photos.

A small neural network (a U-Net, 6 million parameters) finds the symbols. A
second step puts them together: which staff and voice a note belongs to, its
pitch from the clef and key, and the rhythm, by looking for the reading where
every bar adds up to the time signature.

## Use

    git clone https://github.com/august1905/primavista
    cd primavista
    pip install .            # or ".[pdf]" to read PDFs too

    primavista examples/page.png -o page.musicxml
    primavista page1.png page2.png -o piece.mxl
    primavista song.pdf --staves 3 --strict --report run.json

The install is light: numpy, OpenCV, Pillow and ONNX Runtime (about 320 MB with
them). PyTorch is needed only to train, or to run the network the old way
(`pip install ".[torch]"`, `--backend torch`). It runs on the CPU: it starts
in under 2 seconds and reads about a line of music a second with 2 threads (a
page of five lines in 7 to 8 seconds; `PRIMAVISTA_THREADS` sets the threads).
`--keep DIR` also saves each line's image and a `.reader.json` with how sure it
is of every bar and note, and other possible readings of the bars it doubts.

The staves of a line are found from the brace, bracket and barlines that join
them, so a page may mix lines of 3 staves (voice and piano) and 2; `--staves N`
is only a hint. A line that can't be read is never dropped: it stays in the
score as a bar marked "not read", with a warning. `--strict` makes that an error
(exit status 3) and `--report FILE` writes what was found and read on each page.

A PDF exported by a notation program (MuseScore, LilyPond, ...) is read from
what it draws, not from its pixels: its music font names every symbol and its
lines are exact, and its text gives the title, tempo, dynamics, chord symbols,
volta numbers and the count of a multi-bar rest. Pages whose symbols can't be
named that way (scans, unknown fonts) are read from pixels as before;
`--pdf-mode raster` or `vector` forces one way. On 120 MuseScore PDFs (PDMX)
against their MusicXML, notes right went from 0.93 to 0.99 (F1) and bars
entirely right from 90% to 95%, at 2 seconds a piece instead of 15.

## What comes out

The file name after `-o` picks the format:

| | |
|---|---|
| `.musicxml`, `.xml` | MusicXML 4.0, for MuseScore, Finale, Sibelius, Dorico |
| `.mxl` | the same, compressed (what most editors save) |
| `.mid` | MIDI: one track per staff, with the tempo, meter and key |
| `.json` | the report alone: pages, systems, bars, how sure it is of each bar |

Every bar gets a confidence between 0 and 1. `--doubt color` paints the notes
of the bars under `--doubt-below` (0.5) red, `--doubt words` puts a red "?"
above them; both are plain MusicXML that editors show. Whatever the option,
each measure has an `id` (`P1-m12`), and the file lists the doubtful ones in
`<miscellaneous-field name="primavista-doubtful-measures">`, so an editor or a
script can jump to them.

## From Python

    import primavista

    score = primavista.read("page.png")             # or a PDF, bytes, an image array, a list of pages
    for bar in score.doubtful_bars():
        print(bar.number, bar.conf, [n.name for n in bar.notes])
    score.save("page.mxl", doubt="color")           # or to_musicxml(), to_mxl(), to_midi(), report()

    for source, result in primavista.read_many(files, workers=4):
        ...                                         # a Score, or the exception for that file

`read` takes the command line's options as keywords (`staves`, `title`,
`pdf_mode`, `backend`, `doubt_below`, `keep`, `split_partial_ties`) and raises `primavista.ReadError`
when there is no music to read. A `Score` has `systems`, `bars` (number,
confidence, notes, where it is on the page), `notes` (pitch, onset and duration
in quarter notes, staff, voice), `pages` (how each was read) and `warnings`.
`read_many` reads files in separate processes.

## As a service

    pip install ".[service]"
    python -m primavista.service --host 0.0.0.0 --port 8000

    curl -F "files=@page1.png" -F "files=@page2.png" \
         "http://localhost:8000/v1/read?format=mxl&doubt=color" -o piece.mxl

Or with Docker: `docker build -t primavista .` and
`docker run -p 8000:8000 --memory 4g primavista`. `POST /v1/read` takes the
pages of one piece and answers MusicXML, MXL, MIDI or JSON (the report and the
MusicXML); `format`, `doubt`, `doubt_below`, `staves`, `title` and `pdf_mode`
are query parameters. The schema is in [docs/openapi.json](docs/openapi.json), and at
`/docs` on a running server.

Uploads are read in separate processes with a time limit and deleted when the
answer is sent; nothing is kept. Files that are not images or PDFs, images too
large to open (decompression bombs) and PDFs with too many or too large pages
are refused before reading. The limits are environment variables:
`PRIMAVISTA_MAX_UPLOAD_MB` (30), `PRIMAVISTA_MAX_FILES` (20), `PRIMAVISTA_MAX_PAGES`
(30), `PRIMAVISTA_MAX_PIXELS` (60 million a page), `PRIMAVISTA_TIMEOUT` (180 s),
`PRIMAVISTA_WORKERS` (2 reader processes), `PRIMAVISTA_THREADS` (2 threads each),
`PRIMAVISTA_WORKER_MEMORY_MB` (4096 per reader).
Set `PRIMAVISTA_API_KEY` to require an `X-API-Key` header.

## How good is it?

On 300 generated lines of music it never saw in training, against
[Audiveris](https://github.com/Audiveris/audiveris), a mature open source
reader, on the same images:

| Images | Notes right (F1), primavista | Audiveris | Bars entirely right, primavista | Audiveris |
|---|---|---|---|---|
| Clean | 0.97 | 0.71 | 90% | 46% |
| Like an old print | 0.90 | 0.64 | 79% | 34% |
| Like a video frame | 0.91 | 0.64 | 81% | 32% |

Each line was read on its own, without the key and time signature of the line
before (`train/eval_notes.py`). A note counts when its pitch and its start are
right. These images were made the same way as the training data, so primavista has a
home advantage. On 8 real piano videos, the bars that don't add up went from 314
with Audiveris to 116.

Audiveris reads much more than this does: other instruments, and it has an
editor. If your scans are clean, try it too.

## What it writes

| | |
|---|---|
| Written | notes, chords, rests, voices, accidentals, clefs and clef changes, key and time signatures, ties, tuplets, grace notes, beams, barlines, repeats, voltas with their printed numbers, multi-bar rests, octave lines (8va, 8vb, 15ma, 15mb), slurs, staccato, accent, tenuto, marcato, fermatas, trills and other ornaments, arpeggios, tremolos, breath marks and caesuras, hairpins, pedal marks, segno and coda; dynamics, tempo marks and metronome marks, other words (D.C., D.S., Fine and To Coda also as jumps), chord symbols, lyrics (with their verses and hyphens) and fingerings, read by a small text reader (which also reads tuplet numbers for the rhythm) |
| Checked, not written | bar numbers (a printed number that differs from the count is reported) |
| Used, not written | braces and brackets (to group staves into lines) |

Ties are written as MusicXML has them, on the tied notes: a chord of which only
some notes are tied on stays one chord. music21 reads that as written, but its
`stripTies` (and its MIDI export) joins ties chord by chord and lengthens the whole
chord; join ties by pitch instead (`Chord.getTie(pitch)`), or use `to_midi()`, which
does. `--split-partial-ties` (`split_partial_ties=True`) writes such ties as
separate notes in voices of their own, for readers that join chord by chord.

## What it doesn't do

- Handwritten music, and fonts that look handwritten (jazz charts), read badly.
- Text is read word by word in the boxes the network finds; titles, credits and
  instrument names are not read.
- More than 3 staves per line, percussion and tablature are not supported.
- Nested tuplets are not read.

## Training

The network learned only from music that a program drew: made-up music, plus
excerpts of public-domain and openly licensed scores, so nothing was labelled by
hand. The code is in [train/](train/README.md). It trains in
PyTorch (`pip install ".[train]"`); the reader runs an ONNX copy of the same
weights, made with `python train/export_onnx.py` (it checks that both read
alike). A test fails when `models/reader.onnx` was not made from
`models/reader.safetensors`, and until then the reader falls back to PyTorch.

## Development

    pip install -e ".[dev,pdf,service,torch]"
    pytest

## License

[MIT](LICENSE), for the code and the model. Part of the training music came
from the corpus of [music21](https://github.com/cuthbertLab/music21), where some
encodings restrict commercial use. That music is not included here; see
[train/README.md](train/README.md#where-the-training-music-came-from).
