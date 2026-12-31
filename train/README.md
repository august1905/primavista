# Training primavista

Nothing here is needed to read music. It makes the training data and trains the
network; training needs an NVIDIA GPU (a laptop 4070 was used).

    pip install -e ".[train,dev]"
    cd train
    python corpus.py index                  # once: list the pieces music21 comes with
    python make_data.py train --count 40000 # about 2 hours with 12 processes, 5 GB
    python make_data.py val --count 1000
    python make_data.py bench               # 300 test images (bench v1)
    python sources.py <data>/sources        # licence manifests of downloaded music
    python make_eval.py bench_v2            # bench v1 without music21's corpus
    python make_eval.py ablation            # 1,000 lines, rare content enriched
    python make_eval.py rareval             # >= 50 objects of every class
    python repair.py train --manifest       # redraw what the checks flagged
    python train_reader.py --run r1 --steps 60000 --bs 16
    python eval_reader.py --ckpt ../data/runs/r1/best.safetensors
    python eval_notes.py --bench <data>/bench_v2 --context   # notes and bars
    python scorecard.py --model FILE        # bench_v2 alone + in context, filed
    python pagebench.py --count 60          # whole pages, scanned / photographed / filmed
    python eval_pages.py                    # read them through the CLI, score per kind
    python make_v3.py pool                  # data v3: licence-clean PDMX pool, once
    python make_v3.py cycle --minutes 28    # one time-boxed chunk of train_v3 (resumable;
                                            # --strata camera: a lane working on some strata only)
    python mscore.py build --split val|train --minutes 28   # MuseScore lines from PDMX's PDFs
    python domain_stats.py real|train|report   # real benchmark crops vs training lines
    python contam.py scan|report|quarantine    # keep real-benchmark pieces out of PDMX-derived data

The text reader (dynamics, words, chord symbols, lyrics, numbers) is a
separate small network, trained on the CPU. Its crops and backgrounds come only
from folders checked against the benchmarks (`train_v3/train_clean`; `train/`
is refused), and its spelling glossary from the checked PDMX pool:

    python text_data.py crops --split train_v3/train_clean --out train_clean --max-systems 20000
    python text_data.py crops --split val --out val
    python train_text.py --run t1 --steps 20000          # a few hours, 2 threads
    python text_glossary.py mine --out counts.json && python text_glossary.py terms --counts counts.json
    python eval_text.py crops --model ../data/text/runs/t1/best.safetensors
    python eval_notes.py --keep out && python eval_marks.py --xml out && python eval_text.py bench out

Data goes to `data/` next to this folder, or to `$PRIMAVISTA_DATA`. Text fonts
come from the Windows font folder, or `$PRIMAVISTA_FONTS`. The music fonts that
draw notes inside text (Leland, Bravura, ...) go in `data/fonts/` as `.ttf`.

`train_reader.py --resume` reads `last_state.pth` from your own run folder.

ReaderNet v2 (the same backbone with more heads and better targets):

    python make_data.py extra --count 4000     # rare symbols made frequent (own folder)
    python make_data.py val_rare --count 600
    python train_reader.py --run r2 --v2 --extra train_v2extra --lowres-scan 0.4 \
        --steps 150000 --schedule wsd --bs 12 --workers 6 \
        --bench-every 25000 --bench-from 75000 --bench-dir <data>/bench_v2 --bench-gate <gate.py>
    python eval_heads.py                    # notehead attributes: network vs assembler

`--v2` keeps symbols cut by the crop or image edge as targets (or as "don't
care" when too little shows), trains octave clefs and ottava marks as their
base class plus an octave attribute, reads beams / stem / staff position / dots
/ grace per notehead (`net.infer(...)["attrs"]`), adds a stride-2 mask head for
lines that need context (tuplet and ending brackets), draws long or tall symbols
with elliptical Gaussians and samples systems with rare classes more often.
An octave clef's target is its base clef's glyph box (the 8 left out, so the
clef channel has one geometry); its octave is taught at points along the box
and read there (checkpoint config `oct_read`): a clef is an octave clef when
any point sees the 8 (`oct_max`), and its box gets the 8 back (`compose_box`).
Checkpoints without these keys read the octave at the centre.
`net.infer` also drops a weaker clef / ottava peak inside half a box of a
stronger one, and does the same for the classes in the checkpoint config
`no_overlap` (default: arpeggio, hairpin, C clef; a tall or long symbol's
heatmap ridge has several peaks).
`--eval-ckpt F` validates any checkpoint with the same code and ground truth;
`--bench-every` scores checkpoints with `eval_notes.py` in the background and
keeps `bench_best.safetensors`.

Training folders can be mixed with shares instead of `train/` + `--extra`
(`--mix train=0.4,train_v2extra=0.1,train_v3/camera=0.2,...`, relative to the
data folder): each draw picks a folder by its share, then a system in it (by
the rare-class repeat factors). A system whose json has `loader_mix` (already
degraded data says `[0, 0, 1]`: clean only) gets that video / scan / clean mix
instead of the loader's. The mask loss's Dice term counts only the mask bits
that have pixels in the batch: on a batch without any, Dice pushed every pixel
of a rare bit far below 0.5 (tuplet and ending bracket masks never fired);
`--dice-on-empty` restores the old loss.

| file | purpose |
|---|---|
| `scoregen.py` | makes up piano scores, as MEI |
| `corpus.py` | excerpts of the pieces that come with music21 |
| `meisem.py` | what a score means: exact notes, onsets and lengths |
| `taxonomy.py` | the symbol classes and mask bits |
| `render.py` | draws a score with Verovio, with the place of every symbol |
| `checks.py`, `repair.py` | check every sample, redraw bad ones |
| `degrade.py` | makes clean images look like video frames or old prints |
| `camera.py`, `warpgt.py` | phone photos of rendered pages; the truth moved through the reader's page step |
| `oldprint.py` | historical prints scanned at 6-13 px (also a loader kind) |
| `make_v3.py`, `domain_stats.py` | training data v3; measuring real images against training lines |
| `mscore.py` | MuseScore-engraved lines from born-digital PDFs, labelled from their vectors |
| `contam.py` | benchmark contamination: music shared with a real benchmark piece |
| `reader_data.py`, `train_reader.py`, `eval_reader.py` | the network |
| `eval_notes.py`, `scoring.py`, `musicxml_events.py` | score the finished music |
| `eval_marks.py` | score the marks and text besides the notes |
| `eval_heads.py` | notehead attributes on the bench, network vs assembler |
| `text_data.py`, `text_synth.py`, `train_text.py`, `eval_text.py` | the text reader |
| `make_eval.py`, `sources.py` | evaluation sets; licences of downloaded music |
| `scorecard.py` | scores a model with confidence intervals, keeps a results table |
| `pagebench.py`, `pagedegrade.py`, `eval_pages.py` | whole pages: render, scan / photograph / curl / film, read and score per kind; the page step alone on real page sets (`--geometry`, `--real`) |

## Where the training music came from

About 85% was made up by `scoregen.py`. The other 15% are excerpts of the corpus
that comes with [music21](https://github.com/cuthbertLab/music21): mostly Bach
chorales, string quartets, Renaissance music and folk tunes. The music itself is
old, but some of those encodings have their own terms, and some of them restrict
commercial use. The corpus is not in this repository. If that matters to you,
train with `make_data.py train --only gen`.

Until December 2026 most corpus excerpts that did not start at bar 1 lost their
key and time signature (music21 keeps the ones in force outside the excerpt's
first measure, and the grand-staff reduction copied measures only), so their
truth held sharps and flats the picture never drew. In the 40,700-line
training set 1,692 of the 6,200 corpus lines fail the new check (1,565 of them
grand-staff reductions), against 1 of 3,000 generated lines; in bench v1, 15
of its 35 corpus lines (7 of them with a lost key signature).
`corpus.carry_part_attributes` fixes new excerpts, and `checks.spelling_problems`
now rejects any line whose truth pitches don't follow from what is drawn.

## Data v3: what real users photograph and scan

The detector reads rendered lines almost perfectly and real photos and old
prints poorly, so `make_v3.py` adds three strata under `<data>/train_v3/`
(and held-out `train_v3/val/<stratum>`), all licence-clean:

* `camera`: a rendered page (or a close-up of 1-3 systems) photographed by
  `camera.py`: a bent, curled or lifted sheet, a tilted and turned camera,
  lens distortion, light falloff, shadows, glare, defocus that varies over the
  frame, motion blur, sensor noise, the phone's denoising and sharpening,
  JPEG, sometimes a messaging app's downscale (a low-quality profile, 25 %,
  matches Camera-GrandStaff's soft, blocky look). The photo then goes through
  `primavista.pages.prepare_page` exactly as a user's photo would, and
  `warpgt.py` replays that step's geometry on coordinate maps, so every
  system crop gets its truth (boxes, lines, notes, masks) moved with it: the
  lines carry the residual curl and tilt the page step leaves.
  No photo blurs a staff line past `camera.BLUR_CAP` (sigma 0.22 staff space,
  Camera-GrandStaff's p99; past ~0.3 the five lines merge), and a crop whose
  staff lines the page step whitened away is dropped; `make_v3.py audit
  --move` moves older lines past either limit to `_excluded/camera_blur`.
* `oldprint`: old-plate engraving options (thin staff lines and stems) and
  `oldprint.py`: ink spread or thin print, faded and broken staff lines,
  worn ink, yellowed textured stained paper, show-through, a 6-13 px scan
  (sometimes bilevel), then the page step's resize, flatten_light and whiten.
  Up to 4,000 of its lines are lines already rendered for `train/`
  (generated music only) put through `oldprint.py` (jobs from 500,000 on):
  ten times cheaper than rendering, same truth. Up to 2,000 more are
  `mscore` lines (below) through the same look: old prints in MuseScore's
  engraving too.
* `engrave`: clean lines with wider layout variation, for the loader's usual
  degradations.
* `mscore` (`mscore.py`): a second engraving style. PDMX ships the PDF
  MuseScore exported for part of its scores; for those in the pool below,
  `primavista.vector_pdf` reads each page from its vectors (every glyph's class
  and exact box from the music font's characters, the line masks from the
  paths, the staff lines measured), and each system crop (the reader's own
  crop box, 20 px per staff space) becomes a clean line. Only pages read
  whole ("vector") are used; dynamics drawn in a text font, a tempo mark's
  note and a chord symbol's flats get labels the reader leaves out; a crop
  whose ink the labels do not explain (ink outside every mask and box above
  1.2 %, or a blob over 0.35 staff spaces squared: titles cut by the crop,
  glissandos) is dropped. Notes carry no attributes (boxes and masks only).

Pre-degraded samples carry `"loader_mix": [0, 0, 1]` (video, scan, clean
shares): the loader should not degrade them again. The `oldprint` and
`camera` looks are also loader kinds (`degrade.degrade(img, rng, "oldprint")`,
`"camera"`: the photo's look without moving anything), for every line.

Music: `scoregen.py`, and PDMX's no-licence-conflict, deduplicated subset
with one or two tracks (49,684 scores: 36,692 public-domain mark, 12,992
CC0; each sample's json names its licence). Left out: every
OpenScore Lieder score (OLiMPiC and Legato's test pages are Lieder songs),
OLiMPiC's score ids, scores titled like a Lieder song, pop / film / game
music, and the composers of GrandStaff's pieces (Camera-GrandStaff is a
benchmark). music21's corpus is not used.

Benchmark contamination (`contam.py`): the same piece in another engraving
is still the benchmark's music. A fingerprint is 8 successive pitch
intervals of a staff's highest or lowest line (it survives layout,
transposition and voicing); fingerprints of OLiMPiC dev/test, GrandStaff
test, Legato's Lieder and quartet pages and the Polish pages are looked up
in every pool score, and a score sharing at least 4 rare ones (found in at
most 25 pool scores) and 5 % of a benchmark piece's rare ones is excluded,
as are GrandStaff composers named in any title field. `make_v3.py` and
`mscore.py` skip excluded scores; `quarantine` moves lines already made
from them out of the training folders. `check-folder` runs the same test
on an older folder's corpus lines (the first training set's music21 lines
include GrandStaff and quartet test pieces), `link-clean` makes a
hard-linked copy without them, and `bench-items` lists the benchmark
items involved, so scores can be given on clean items too.

## Evaluation sets

| set | lines | what |
|---|---|---|
| bench (v1) | 300 | kept as made, for comparison with old numbers |
| bench_v2 | 300 | bench v1's design, ids, seeds and degradations; generated lines cut with the crop rule below (lines it doesn't touch are pixel-identical to v1); the 35 lines from music21's corpus replaced by OpenScore Lieder songs (CC0) |
| ablation | 1,000 | a third each clean / scan / video; strata of octave clefs, ottava marks, tuplets, grace notes, multi-voice, arpeggios, cut edges (80 each), songs (60), ordinary lines (380); every line lists all its features |
| pagebench | 60 pages x 5 | whole made-up pieces (scoregen, licence-clean), 1-3 staves per system, a third one or two systems, at least 3 spaces of paper around the ink; each page clean (another resolution), scanned (skew, bleed-through, spine, 150-400 dpi, sometimes binarized, keeping the staff lines), photographed (perspective, rotation, bend, defocus, uneven light, shadow, glare, table, JPEG), photographed curled, and as a video frame (its top systems); truth = the page's notes, rests and bars; seeds 9,500,000+ |
| rareval | varies | generator knobs turned up in rotation; lines chosen until every class the generator draws often enough has at least 50 objects (rarer ones are listed in `info.json`), for checkpoint selection; an interrupted build resumes |

Every evaluation line passes `checks.spelling_problems` (each truth pitch
follows from the drawn key signature, accidentals and bar memory) and
`checks.cut_problems` (no note or reading symbol cut by the crop; the
ablation stratum `cut_edge` keeps the reader's own cut on purpose). Their
crops keep the system's own notes (`render_score(keep_own=True)`): the band
edge moves past the midpoint to the neighbouring system, up to the layout's
margin, when that midpoint would cut a note.

Song excerpts come from OpenScore Lieder (CC0) scores that PDMX carries as
MusicXML; `sources.py` puts a fifth of them (by id) in an evaluation pool
that training must not use. Seeds: bench_v2 songs 9,500,000+, its new
generated lines 9,600,000+, ablation 20,000,000+, rareval 30,000,000+.

`scorecard.py` reads bench_v2 alone and in context, prints note F1, exact
bars and missed notes per degradation with 95% bootstrap intervals, and the
paired difference to a baseline record; it appends model hash, git commit,
bench versions and scores to `<data>/results/results.jsonl`.

## How a sample is made

1. A score: `scoregen.generate(seed)` (85 %) or `corpus.excerpt(i, rng)` (15 %).
2. `render.random_options` picks the engraving: font (Leipzig, Bravura,
   Leland, Petaluma, Gootville, in rotation), page width 1300-3300 px at
   20 px/space, margins, staff and system spacing, linear/non-linear
   spacing, line widths (staff, stem, barline, thick barline, ledger,
   ledger extension), beam slope, French beams, grace size, tie/slur
   thickness, bracket/hairpin/ottava/ending line widths, lyric size,
   fingering size, multi-rest style, ottava symbols, vertical justification,
   and the text font (Times New Roman, Georgia, Palatino, Garamond, Bookman,
   Century, Cambria, Constantia, Arial, Calibri).
3. Verovio lays out the pages; each page SVG is walked once (`render.Page`):
   every drawn primitive gets a mask class, glyphs get exact boxes from the
   SMuFL metrics of the font (`verovio/data/<font>.xml`), lines are kept as
   geometry.
4. resvg rasterizes the page at exactly 20 px per staff space: the
   anti-aliased image, 5 mask passes (3 classes per pass in separate colour
   channels with multiply blending, so overlapping classes keep all their
   bits; a pixel gets a class when that class covers >= 35 % of it) and a
   flat-colour pass that gives every text its own colour (text boxes).
5. Each system is cut out with `staves.canonicalize`'s math
   (staff bands at the song layout's fixed positions; the layout's staff gap
   is the page's median gap clamped to 4..13 spaces, 15 % of pages jittered
   by up to 1.5 spaces; the band reaches 8.5 spaces above / 6.5 below or the
   midpoint to the neighbouring system, so neighbours intrude as on
   a real page). `render.bands` replicates the band geometry and every sample is
   asserted pixel-identical to `staves.canonicalize` run on the
   same page (staff positions are analytic: S = 20, f = 1, so every band is
   an integer translation and the ground truth moves exactly with it).
6. `checks.check` runs on every sample (results in the json and manifest).

Degradation is NOT baked into train/val: `degrade.degrade(img, rng, kind,
mask)` runs in the data loader. Every kind returns an image on the same
pixel grid, so all geometry and masks stay valid:

- `video`: paper tint/texture, 0-2 player overlays (cursor line with or
  without arrowhead, an erased cursor (white strip with grey edges),
  translucent or colour-removed highlight box), resampled through the
  video's native staff spacing (9-24 px, mostly 9-17) with blur, noise and
  JPEG (quality 18-92, sometimes double-compressed on a shifted grid), gamma,
  then the same level normalization (85 %).
- `scan`: ink spread or thinning, bleed, broken staff lines, paper and
  uneven light, speckle, holes, sub-pixel warp (<= 0.3 px), resampling,
  optional binarization (threshold 140-200), gamma, level normalization.
- `clean`: unchanged.

Bench images are degraded once with fixed seeds.

## Files per sample

- `NNNNNN.png` - uint8 grayscale, 0 = ink, 255 = paper, 20 px per staff space,
  height = the layout height (`8.5 + 4 + gap + 4 + 6.5` spaces for two staves).
- `NNNNNN.mask.png` - uint16 PNG, pixel = OR of `1 << bit` (bits below).
- `NNNNNN.json` - ground truth (below).
- bench only: `NNNN.png` is the degraded image, `NNNN.clean.png` the clean one,
  `NNNN.mask.png` includes bit 15 for synthetic cursor/highlight pixels.

## Mask bits (`taxonomy.MASK_BITS`)

| bit | class | painted by |
|---|---|---|
| 0 | staff_line | staff lines |
| 1 | ledger_line | ledger lines (notes and rests) |
| 2 | stem | stems |
| 3 | beam | beam polygons |
| 4 | barline_thin | thin barlines, system start line |
| 5 | barline_thick | thick barlines |
| 6 | tie | ties |
| 7 | slur | slurs |
| 8 | tuplet_bracket | tuplet brackets |
| 9 | ending_bracket | volta brackets |
| 10 | ottava_line | 8va/8vb/15ma dashed lines and hooks |
| 11 | text | chord symbols, lyrics (+ hyphens), tempo, fingering, measure numbers, ending labels, words, text dynamics |
| 12 | notehead_any | all noteheads (normal and grace) |
| 13 | other_symbol | every other glyph or line: clefs, accidentals, key/time signatures, rests, flags, dots, articulations, dynamics glyphs, hairpins, pedal marks, brace/bracket, arpeggio, ornaments, tremolo, grace slash, tuplet numbers, ottava numbers, repeat dots |
| 14 | grace | any pixel of a grace-note element (head, stem, flag, slash, accidental, dot, grace-only beams), on top of its own class bit |
| 15 | cursor_or_noise | pixels changed by synthetic cursors / highlight boxes / erasures (only set by `degrade.py`, never in clean train/val masks) |

## Object classes (`taxonomy.CLASSES`, ids are stable, append only)

```
 0 notehead_black   1 notehead_half    2 notehead_whole   3 notehead_breve   4 notehead_x
 5 notehead_small_black  6 notehead_small_half  7 notehead_small_whole
 8 rest_whole   9 rest_half  10 rest_quarter  11 rest_8th  12 rest_16th  13 rest_32nd  14 rest_64th  15 rest_multi
16 acc_sharp   17 acc_flat   18 acc_natural   19 acc_double_sharp   20 acc_double_flat
21 clef_G  22 clef_F  23 clef_C  24 clef_G8vb  25 clef_G8va  26 clef_F8vb  27 clef_perc
28-37 ts_0..ts_9   38 ts_common   39 ts_cut
40 dot_augmentation   41 dot_staccato
42 flag_8th_up  43 flag_8th_down  44 flag_16th_up  45 flag_16th_down  46 flag_32nd_up  47 flag_32nd_down
48 flag_64th_up  49 flag_64th_down   50 grace_slash
51 tuplet_2  52 tuplet_3  53 tuplet_4  54 tuplet_5  55 tuplet_6  56 tuplet_7  57 tuplet_9  58 tuplet_other
59 ottava_8va  60 ottava_8vb  61 ottava_15ma  62 ottava_15mb
63 fermata  64 arpeggio  65 trill  66 ornament_other  67 accent  68 tenuto  69 marcato  70 artic_other
71 repeat_dots  72 segno  73 coda  74 ending_number  75 tremolo  76 measure_number
77 dynamic  78 pedal_mark  79 fingering  80 brace  81 breath_caesura
82 chord_symbol  83 lyric  84 tempo_text  85 text_other  86 hairpin
87 parenthesis  88 bracket
```

Object flags: `keysig` (accidental of a key signature), `cautionary`,
`small` (grace accidental/flag), `change` (mid-system clef), `mrest`
(whole-bar rest), `ratio` (tuplet written n:m), `num` (tuplet number),
`foreign` (belongs to a neighbouring system that intrudes into the band),
`clipped` (the visible fraction of the glyph, present only when < 0.98), `split` (box crosses the band boundary
between two staves).

## Ground-truth json

All coordinates are continuous pixel coordinates of the image: pixel
(row r, column c) covers `[c, c+1) x [r, r+1)`. Durations and onsets are exact
fractions of a quarter note written as strings (`"3/2"`), onsets relative to
the start of the bar; graces have `dur "0"` and the onset of the note they
precede. Staff indices are 0-based (0 = top staff of the system).

```
version, size [H, W]
source     {kind gen|corpus, seed, style | path, group, layout, bars, page, system, n_systems_page, n_pages}
render     {font, text_font, all Verovio options used}
layout     {n_staves, gaps (spaces), tops (px of each staff's top line), S: 20,
            cut: {x0 (page px of column 0), bands [[up, lo, y_dst] per staff]}}
staves     [{index, n, lines [5 y, top->bottom], x0, x1, line_width}]
objects    [{cls, name, bbox [x0,y0,x1,y1], c [cx,cy], owner (MEI/SVG id), staff?, flags...,
             text (texts; dynamics: the letters of their glyphs)}]
stems      [{x, y0, y1, w, owner (note or chord id), grace?, foreign?}]
beams      [{poly [[x,y]x4], beam (id), level (0 = outermost), covers [note/chord ids whose stems it spans]}]
barlines   [{x, y0, y1, w, kind thin|thick, measure}]
ledgers    [{x0, x1, y, w, staff}]
ties/slurs [{id, start, end (note ids), p0, p1 (end points or null if cut), bbox}]
tuplet_brackets / ottava_lines / ending_brackets  [{pts [[x,y]...], owner, w}]
measures   [{index (bar index in the score), id, n (printed number), bars (multi-rest count), meter [count, unit, sym],
             key (fifths), len_expected, len (actual content length), pickup (metcon false),
             rep_start, rep_end, ending (volta number or 0), left, right (MEI barline types), x0, x1}]
notes      [{id, measure, staff (head staff), stem_staff, layer_staff, layer, pname, oct (written), oct_ges,
             accid (shown), accid_ges, accid_caut, midi (sounding, = Verovio's MIDI), onset, dur, dots,
             wdur (written MEI dur), grace (null|acc|unacc), slash, chord (id or null), beam, tie_start, tie_stop,
             tuplet (id), tuplet_ratio [num, numbase], tuplet_scale, ottava (+-1/+-2 octaves),
             head (bbox or null when cut away), head_cls, visible, stem_dir up|down|null,
             pos (staff position of the head in the image, half spaces above the bottom line),
             pos_written (from clef + written pitch), band_shift (px the cut moved the head relative to its staff)}]
rests      [{id, kind rest|space|mRest|multiRest, measure, staff, layer, onset, dur, dots, wdur, bars?, bbox, ...}]
clefs      [{staff, bbox, name, change, measure}]    clefs_sem [{staff, measure, onset, shape, line, dis, dis_place}]
keysigs    [{staff, x0, x1, n, type, fifths, measure}]
timesigs   [{staff, x0, x1, glyphs, meter, measure}]
ottavas    [{id, staff, dis, place, x0, x1, startid, endid}]
endings    [{x0, x1, owner}]
checks     {verovio_mismatch [...], unknown_svg {...}, problems [...]}
bench only: degradation {kind, seed}
```

`pos` vs `pos_written`: the cut pastes every staff band at the
layout's fixed position, split at the midpoint between staves. A head that
lies past that midpoint (low notes of the upper staff, high notes of the
lower one) moves with the other staff's band whenever the system's own staff
gap differs from the layout gap; `band_shift` records that move, and
`pos == pos_written - band_shift / 10` holds for every note (checked).

## Coverage and known gaps

Measured over the first 800 training systems (fraction of systems that
contain the class): noteheads black 100 %, half 39 %, whole 12 %, grace 19 %;
rests 8th 50 %, quarter 31 %, whole 23 %, 16th 39 %, 32nd 1 %; sharps/flats
54 %, naturals 38 %, double accidentals 4-5 %; clef G 96 %, F 79 %, G8vb 2 %;
time-signature digits 4-10 %, common/cut 1-2 %; augmentation dots 67 %,
staccato 29 %; flags 8th 50-63 %, 16th 6-9 %; grace slash 13 %; tuplets 3: 12 %,
6: 5 %, 5/7/2/4 under 1 %; ottava 8va 4 %, 8vb 1 %, 15ma/15mb 0.1 %; fermata
19 %, accents/tenuto 20 %, marcato 9 %, trill/arpeggio 2 %; repeats 6 %,
voltas 3 %; tremolo 1 %; measure numbers 62 %, dynamics 23 %, pedal 20 %,
fingering 12 %, chord symbols 55 %, lyrics 6 %, tempo 4 %, hairpins 17 %;
1/2/3 staves 20/74/6 %.

Gaps (classes exist in the taxonomy but are never or almost never drawn):

- never generated: breve and x noteheads, small half/whole (grace) heads,
  percussion clef, segno / coda, `ts_0`, tuplet 9 / other; 32nd and 64th
  notes only occur beamed (no 32nd/64th flags), 64th rests not seen;
  C clefs (alto/tenor) and G8va/F8vb clefs are rare (about 1 % of scores,
  absent from the first 800 systems); multi-bar rests rare (0.2 %).
- no nested tuplets; no cue-size (non-grace) notes; no glissandi.
- slurs and ties carry end points + bbox, not the full curve (the mask has
  the full curve).
- engraving comes from Verovio only (5 SMuFL fonts, text fonts installed on
  this machine): MuseScore's Leland/Bravura look is covered, Finale
  (Maestro), Sibelius (Opus/Helsinki) and Dorico house styles are not
  reproduced exactly.
- corpus: the `.abc` "books" (O'Neill's, Aird's) parse as multi-tune opuses
  and are skipped (Ryan's Mammoth single tunes are used); Roman-numeral
  analysis files (`.rntxt`) are excluded; corpus systems whose voices do not
  sum to the bar are dropped.
