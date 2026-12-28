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
    primavista page1.png page2.png -o piece.musicxml
    primavista song.pdf --staves 3 --strict --report run.json

It runs on the CPU, at roughly half a second per line of music. `--keep DIR`
also saves each line's image and a `.reader.json` with how sure it is of every
bar and note, and other possible readings of the bars it doubts.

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

From Python:

    from primavista.cli import read_files
    read_files(["page.png"], "page.musicxml")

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

Audiveris reads much more than this does: other instruments, lyrics, text, and
it has an editor. If your scans are clean, try it too.

## What it writes

| | |
|---|---|
| Written | notes, chords, rests, voices, accidentals, clefs and clef changes, key and time signatures, ties, tuplets, grace notes, beams, barlines, repeats, voltas, octave lines (8va, 8vb, 15ma, 15mb), slurs, staccato, accent, tenuto, marcato, fermatas, trills and other ornaments, arpeggios, tremolos, breath marks and caesuras, hairpins, pedal marks, segno and coda |
| Found, not written yet | dynamics, tempo and other words, chord names, lyrics, fingerings, bar numbers (they need a text reader); the bar count of a multi-bar rest (written as one bar) and the number printed on a volta (voltas are numbered in order) |
| Used, not written | braces and brackets (to group staves into lines) |

## What it doesn't do

- Handwritten music, and fonts that look handwritten (jazz charts), read badly.
- Lyrics, dynamics, fingerings and chord names are not written to the MusicXML.
- More than 3 staves per line, percussion and tablature are not supported.
- Nested tuplets are not read.

## Training

The network learned only from music that a program made up and drew, so nothing
was labelled by hand. The code is in [train/](train/README.md).

## Development

    pip install -e ".[dev,pdf]"
    pytest

## License

[MIT](LICENSE), for the code and the model. About 15% of the training music came
from the corpus of [music21](https://github.com/cuthbertLab/music21), where some
encodings restrict commercial use. That music is not included here; see
[train/README.md](train/README.md#where-the-training-music-came-from).
