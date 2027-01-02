# The sequence reader: design

Primavista reads a system today by detecting every symbol (ReaderNet), assembling
them, and solving each bar's rhythm exactly. Its pitch is good; what it loses on real
scans is rhythm, voices and structure, the things the best published readers get by
reading the whole line as a sequence with a large model. This document designs the
second reader: an end-to-end model that turns a system image into score tokens, trained
at scale, and **fused** with the detector and the rhythm solver so that each covers the
other's blind spots.

Code: `primavista/seq/` (tokens, model, reading), `train/seq_*.py` (data, augmentation,
training, fusion), the `seq` engine of `train/real_bench.py`.

## 1. Tokens: LMX

The model writes **LMX** (linearized MusicXML, from the OLiMPiC paper, ICDAR 2024),
with OLiMPiC's own converters vendored in `primavista/seq/lmx` (MIT licence kept).
A system is one token sequence:

```
measure key:fifths:-2 time beats:4 beat-type:4 clef:G2 staff:1 clef:F4 staff:2
D4 voice:1 quarter stem:up staff:1 chord F4 quarter ... backup whole
B2 voice:5 quarter stem:down staff:2 chord B3 quarter ... measure ...
```

Why LMX and not **kern / bekern or a format of our own:

| | LMX | bekern (SMT) | custom |
|---|---|---|---|
| scored natively on | OLiMPiC scanned + synthetic, GrandStaff-LMX, Camera-GrandStaff-LMX (SER, TEDn) | GrandStaff, Polish (kern SER / OMR-NED) | nothing |
| converters both ways | reference ones, MIT, stdlib only | kern -> MusicXML needs music21/verovio, lossy (the bench measures ~10 OMR-NED points lost converting) | to write |
| tokens per GrandStaff system (1,500 systems) | mean 271, p95 401 | ~346, p95 513 (1.28x) | – |
| vocabulary | 224 + 4 specials | ~200 sub-tokens, more with BPE | – |
| measure-delimited | yes (`measure`) | yes (`=`) | – |
| explicit voices, staves, durations | yes (`voice:k`, `staff:k`, type + time-modification) | spines; voices implicit in sub-spines | – |

- **Evaluation compatibility decides it.** The numbers we must beat (OLiMPiC scanned SER
  13.67, Camera-GrandStaff SER 2-3) are LMX SER. A model that writes the gold format
  loses nothing to conversion; the detector's MusicXML goes through the same
  linearizer, so both readers are scored identically.
- **Round trip is exact.** OLiMPiC gold LMX -> MusicXML -> LMX gives the identical
  sequence on 300/300 dev systems; our own system splitting (`part_to_system_tokens`)
  reproduces the gold per-system tokens, clefs and key re-stated at each system start.
- **It fits the fusion.** Each bar is self-contained and every note carries its
  duration, voice and staff, so a bar's arithmetic can be checked exactly
  (`tokens.measure_timing`) and a bar can be swapped for the detector's bar.
- **It is shorter** than bekern (above), which makes decoding cheaper.
- It covers piano grand staff, voices 1-8, chords, ties, tuplets (`3in2` + `tuplet:*`),
  grace notes (`grace`, `grace:slash`), beams, stems, slurs, fermatas, staccato, accents,
  tenuto, trills, arpeggios and tremolos.
- **What LMX leaves out**: dynamics, hairpins, octave lines, pedal, text, repeats and
  voltas, lyrics. OLiMPiC does not score them, but OMR-NED (Polish, IMSLP) does, and an
  8va line changes pitches. Plan: an "LMX+" superset with tokens for `octave-shift`,
  dynamics, wedges, repeats and barline styles, stripped before LMX scoring. The model's
  vocabulary is checked at load time, so the extension is a new model version. It is
  not urgent: on the Polish pages, directions, hairpins and octave lines are under 1 %
  of the detector's OMR-NED edits (~1,500 of ~150,000); wrong notes (56 %) and whole
  measures inserted or deleted (28 %) are the rest.

Broken model output always becomes MusicXML: measures the delinearizer cannot read are
dropped one by one (`tokens.tokens_to_part`).

## 2. Architecture

`primavista/seq/model.py`:

- **Input**: the page pipeline's canonical system crop (20 px per staff space, the same
  crop the detector reads), downscaled to `scale` (0.5 = 10 px per space), centred in a
  fixed height (224-352 px by model size; a grand staff fits), any width (padding masked).
- **Encoder**: ConvNeXt stages (depthwise 7x7, inverted bottleneck, layer scale, drop
  path) to stride 16, then 2-4 transformer layers over the flattened map with 2D sine
  positions, so every position sees the whole line (key signature, meter, beams across
  the system). Stride 16 at 10 px/space is ~1.6 map columns per staff space.
- **Decoder**: pre-norm transformer, learned positions, tied input/output embeddings,
  cached self-attention for fast decoding; batched greedy decoding, beam search with a
  constraint hook (`allowed(prefix) -> mask`), and exact rescoring of given sequences
  (`score`), which the fusion uses to ask "how likely is the detector's bar?".
- **Sizes**: `tiny` 3.0M (CPU smoke tests), `small` 8.3M, `pilot` 23.2M
  (laptop GPU), `main` 102M (rented; dims 96-192-384, depths 3-3-12, d 640, 4 encoder
  and 10 decoder layers). Transcoda (58.8M) and Legato 2's trainable part (114M) are the
  reference points; a 100M model at 10 px per space fits a 24-48 GB GPU at batch 32-64.

From the leaders, kept: ConvNeXt encoder and transformer decoder (SMT, Transcoda),
multiple SMuFL fonts and heavy degradation (Transcoda, Zeus: augmentation took Zeus from
SER 59.9 to 17.7 on scans), a format the benchmark scores natively (Zeus), beam search.
Left out on purpose: a frozen billion-parameter VLM encoder (Legato; licence and cost),
whole-page decoding (SMT++ degrades with more systems; our page pipeline already finds
systems), BPE (LMX is already compact).

What we add that they cannot:

1. **The detector and the exact rhythm solver as a second opinion** (section 4).
2. **Decoding checked by bar arithmetic**: among the N best, the first reading whose
   bars add up is taken (`seq_fuse.arith_violations`; 1.4 % of gold bars break the
   rule); pruning such bars inside the beam (`allowed` hook) is the next step.
3. **The same crops the detector reads**, so the two readers' bars line up by index.
4. **Camera geometry in training** (`train/seq_augment.py`): perspective, uneven light,
   defocus, crop jitter, besides the detector's scan and video degradations. The
   detector's degradations must keep pixels in place; a sequence model's targets do
   not move, so it can be shown real camera geometry.

## 3. Training data

`train/seq_data.py` writes system crops with their token targets, cut exactly as the
reader cuts a page, from two engravers:

- **Verovio, rendered here** (the detector's renderer and page geometry,
  `train/render.py`): a random 14-48 bar window of each score, one of 4 engraved SMuFL
  fonts (Leipzig, Bravura, Leland, Gootville; the handwritten Petaluma is left out),
  random engraving options, up to 2 pages. Systems are mapped to measures by Verovio's
  SVG order and kept only if the noteheads drawn on the piano staves equal the tokens'.
  A short, unjustified last system of a window that ends mid-piece is dropped.
- **MuseScore's own PDFs of PDMX pieces** (`--source mscore`): PDMX's MusicXML keeps
  MuseScore's system and page breaks, so the systems the page pipeline cuts from the
  PDF have exact targets; a system is kept when the PDF's vectors (`vector_pdf.py`)
  draw as many noteheads in it as its tokens have. Pieces with multi-bar rests are
  skipped. A second layout engine, font set and text style, for free.
- **Songs are drawn as songs.** OLiMPiC's systems are the piano part of a song page:
  the voice staff, its lyrics and its stems intrude into the top of every crop. Songs
  (OpenScore Lieder, PDMX voice + piano) are drawn with both parts and the piano system
  is cut with the voice staff as the neighbour above (85 % of the time); the target is
  the piano part. Songs are drawn 2-4x more often than solo piano.

Sources (read-only; the licence id is stored with every sample):

| source | scores | licences |
|---|---|---|
| PDMX solo piano (`no_license_conflict`, deduplicated, classical / folk / religious, one part) | 16,310 | public domain, CC0 |
| PDMX voice + piano (same rules, two parts; checked when drawn) | 5,044 | public domain, CC0 |
| OpenScore Lieder (piano part, with the voice above) | 484 | CC0 |
| PDMX pieces with MuseScore's PDF on disk (same genre rules; duplicates of other uploads kept) | 1,683 | public domain, CC0 |

- **Held out, never drawn**: every OLiMPiC dev/test score and the Lieder evaluation
  pool, by MuseScore id, plus PDMX copies matched by composer and title (240 dropped).
  Since 29 Dec `train/seq_exclude.py` applies the detector data's benchmark exclusions
  too (`train/contam.py`): PDMX ids the pool excludes, GrandStaff composers, Lieder
  evaluation titles, the pool's genre rule, and content fingerprints shared with any
  benchmark piece. 884 scores are listed; training and validation skip every sample
  of them, including those already in shards (a test checks this).
  The train/val split is by piece (2 % val), the same for both engravings of a piece.
- **System-level hygiene (31 Dec, `train/seq_contam.py`)**: every training score is
  compared with every benchmark *system or page* (OLiMPiC dev/test systems, GrandStaff
  test systems, which are Camera-GrandStaff's music, and the Lieder, string-quartet and
  Polish pages) with the same rare melodic fingerprints. A score holding >= 25 % (and
  >= 4) of a unit's rare fingerprints is excluded *before use* from every run started
  after the list was written (`seq/contam/exclude_systems.jsonl`; seq_train.py
  `--exclude-extra`, renderings via `excluded_all`; the list is also recorded in the
  benchmark folder next to the detector data's `contaminated_items.txt`). The pilot and
  pilot_scratch were trained before it; their test numbers are reported on the
  systems with no such match too (section 7). The big run uses the list.
- **Normalisation**: layout hints and breaks removed, voices numbered and chords ordered
  as MuseScore writes them, explicit key (the benchmark's normalisation), so the targets
  have the gold's conventions.
- **Degradations are applied while training**, so a shard is reused under many looks;
  on a GPU they run on the GPU (section 5). Since 29 Dec their ranges are set by the
  real benchmarks' measured statistics (`train/domain_stats.py`, p10-p90 after the
  reader's page step) rather than by a list of effects: clean 7 %; **binary** 20 %
  (OLiMPiC's scans are pure black and white: drawn small, 14-42 px per space, and
  thresholded at that size); **scan** 25 % (8.5-30 px per space, the page step's
  flattening and whitening as the reader applies them, page curl, ink and toner
  effects: low ink, bleed-through, roller marks, specks); video 13 %; **camera** 35 %
  (7-17 px per space as Camera-GrandStaff and phone pages are, uneven light and shadow,
  bow up to 0.5 spaces and tilt as the page looks after our dewarp, mild perspective,
  defocus varying across the frame, motion blur, sensor noise with denoise and
  sharpening, and a low-quality branch with JPEG q15-45 twice: real camera lines are
  6.5-9.5 px thick at 20 px per space with soft edges and blocky JPEG). Margin text that
  is not in the target is added to 35 %.
- **Shards**: uncompressed tar of `<key>.png` + `<key>.json` (WebDataset layout, 1,000
  systems per shard, ~38 KB per system), resumable, with `samples.jsonl` (id, source,
  licence, length) beside them. 1M systems = ~38 GB.
- **Throughput** (cores of this PC, measured over the first 10,000 shard systems):
  0.34 CPU-s per system from Verovio, 0.30 from MuseScore PDFs (rasterised with
  pdfium). 1M systems = ~90 core-hours: ~4 h on 24 cores of a rented box, in parallel
  with the training, which picks up new shards as they are written. Rejected scores
  (no piano part; for PDFs, more than one part or over 8 pages) are 14 % of the
  Verovio pieces and 43 % of the MuseScore PDFs (ensemble scores), and cost little.
- **Token mix against the benchmark** (tokens per 1,000, smoke shards vs OLiMPiC dev
  truth): notes, beams, voices, ties, clefs and keys are close; tuplets are rare in our
  data (`3in2` 4.5 vs 24.1, `6in4` 0 vs 5.7), and so are slurs (11 vs 26), rests (9 vs
  25), staccato (1.4 vs 10) and arpeggios (0 vs 8.6; Lieder have them, PDMX rarely).
  Two corrections: `enrich()` gives half the Verovio windows slurs over some beamed
  groups, staccato on others and arpeggio signs on some chords (the picture and the
  tokens come from the same changed score; with every window enriched the rates are 23,
  11 and 8.8 per 1,000, i.e. the benchmark's); and `seq_data.py weights` draws each
  score 1 + 4 x (its tuplet notes per bar / OLiMPiC's 2.1) times, which lifts tuplets
  ~3.5x while keeping ~60 % of the pieces' diversity. Tuplets stay ~4x rarer than in
  the benchmark: the real cure is Lieder-like sources (below).
- **Unmarked tuplets** (found on the pilot, 31 Dec): the scans print the 3 over a
  triplet only on the first groups of a passage, yet the truth writes `3in2` on every
  note. The pilot reads such notes right but as plain eighths in overfull bars: 13.6k
  of its 53.7k errors on olimpic_dev (3.6 SER). The big run's Verovio renderer hides
  the number and bracket (`<tuplet show-number="none" bracket="no">`, tokens
  unchanged) on most groups after the first two of a passage, and on all of them in a
  fifth of the scores with tuplets, so the model learns to infer them from beaming,
  the other voices and the meter. Until then a bar-arithmetic rule after reading
  (`primavista/seq/tuplets.py`) recovers part: 14.21 -> 13.29 on olimpic_dev. A system
  with no time signature whose every bar holds plain threes stays ambiguous (6/8 or
  2/4 in triplets): only context from earlier systems settles it (page reading).

Next sources, by value (each needs the owner's decision, section 6):

1. **The benchmarks' own training splits**: OLiMPiC synthetic train (Lieder piano parts
   engraved by MuseScore, the domain of OLiMPiC scanned) and GrandStaff train. Every
   published number on those benchmarks trains on them. They are CC BY-SA 4.0: whether
   weights trained on share-alike data stay MIT-licensable is the owner's call.
2. **OpenScore Lieder paired with their IMSLP source scans**: the transcriptions copy
   the source's system breaks, so each scanned system has exact truth. That is how
   OLiMPiC built its scanned test; the songs it does not use give real-scan training
   data in exactly the benchmark's domain (a download of a few thousand scans).
3. PDMX pieces without a genre (164k scores; 5,490 more MuseScore PDFs already on
   disk), after a check for arrangements of copyrighted songs.

## 4. Fusion with the detector and the solver

`train/seq_fuse.py` prototypes it on OLiMPiC dev; the reader integration is a later,
optional path.

1. Read the system with both readers from the same crop: the detector + solver bar list,
   and the sequence model's N best (beam search).
2. Convert the detector's MusicXML to tokens with the same normalisation and linearizer;
   split both into bars.
3. **Align bars** (the readers can disagree on the bar count): dynamic programming over
   bar pairs with a cost from note agreement (`tokens.notes_of`: onset, pitch,
   accidental, duration).
4. **Per aligned bar pair, pick a reading** with a logistic rule over:
   - the sequence model's log-probability change when the detector's bar is swapped
     into its reading (`model.score` rescoring of the full system, in context),
   - whether each bar's voices add up to the meter (`measure_timing`),
   - note agreement between the two bars and their length ratio.
   The rule is fitted on OLiMPiC dev with folds grouped by piece (each piece is scored
   by a rule fitted on the others); OLiMPiC test is touched once to measure. The
   result is built from either reading as the base (bars only one reader found come
   from the base); both are reported. With too few labelled bars to fit a rule, the
   base is kept. A sequence reading that fills the decoder's length limit (runaway
   decoding) counts as failed, and the detector's reading is used for that system.
   Still to add: each beam's bar as a candidate, agreement between beams,
   render-and-compare.
5. Report SER for the detector, the sequence model (and its N-best choice by bar
   arithmetic), the fused reading, and the bar **oracle**. The oracle keeps a swap only
   where it lowers the system's edit distance to the truth, so it is never worse than its
   base and bounds what a selection rule over these candidates can reach. A per-bar
   label is not enough: for a long, wrong reading the other reader's bars align to
   arbitrary bars and "improve" them while the system gets worse.

In the reader, the same steps run per system after `reader.read_array`: the chosen bars
replace the detector's where the sequence model is confident and the detector's bar does
not add up, and bars where the readers disagree become doubt flags for the UI.
Render-and-compare (redraw each candidate bar, compare with the pixels) is the next
selection feature.

## 5. Training recipe

`train/seq_train.py`: AdamW (0.9, 0.98), weight decay 0.05, cosine schedule with warm-up,
label smoothing 0.1, gradient clipping 1.0, bf16 autocast on CUDA, gradient accumulation,
EMA of the weights (0.999; the EMA model is evaluated and exported), resumable from
`last.pt` (model, EMA, optimizer, step), validation SER by degradation kind every N steps
with the best EMA weights kept as safetensors. Several shard folders can be mixed
(`--train a,b`, re-listed as shards appear); `--max-minutes` stops cleanly so that a run
can live in the slots of a shared job queue, and `--max-gb` does the same when the
process and its data-loader workers together hold more memory than that (a shared PC
must survive the job, not only the model); `--keep-every` keeps periodic EMA weights so
the checkpoint can be chosen on real scans. Several GPUs: `torchrun --nproc_per_node N`
(data-parallel, each GPU and loader worker reads its own shards; tested with two CPU
processes).

**ImageNet start** (`--pretrained`): the `*_ct` configs use ConvNeXt-tiny's first three
stages (96-192-384 channels, 3-3-9 blocks), so torchvision's ImageNet-1k weights load
into them; the RGB stem is folded to one grey channel with ImageNet's normalisation
(a test checks the trunk reproduces torchvision's features). homr starts from the same
weights. torchvision's code is BSD-3; the weights carry no licence of their own and are
trained on ImageNet-1k, whose terms of access allow non-commercial research use:
shipping weights derived from them is a decision for the owner (models trained from
scratch avoid the question).

**GPU memory is planned, not found by trial.** When a run starts it measures the peak of
one training step at the widest input it can be given (3300 px at the model's scale and
the largest zoom, `max_len` tokens) at micro-batches 2 and 4, with and without
activation checkpointing (every ConvNeXt block, encoder and decoder layer recomputed in
the backward pass), adds the AdamW moments, and picks the largest micro-batch whose
extrapolated peak times 1.4 fits in 75% of the card (at most the card less 2 GB); the
batch is then taken in that many pieces (same token-weighted loss). Recomputation costs
more than small micro-batches, so checkpointing is used only when nothing fits at 2
without it. On the laptop's 8 GB: pilot_ct (24M) runs micro-batches of 4 (20.1 systems/s;
16.0 checkpointed at 16), base_ct (59M) of 2 (13.0; 10.7 checkpointed at 8). The next
batch's degradations run on a side CUDA stream while the current one trains, and the
encoder's feature maps are channels-last (together +9%). PyTorch's allocator is capped
1.5 GB below the card (the CUDA context, cuDNN and cuBLAS hold ~1.2 GB outside it): on
Windows the driver otherwise spills allocations past the card into system RAM. A step
that still runs out of memory is redone in more pieces, the backstop.

**RAM.** Two costs nobody budgets for, measured on the laptop:
(1) On Windows the display driver charges every byte a process holds on the GPU to its
private bytes as well (1 GB on the GPU = 1 GB more private bytes, same working set), so
the RAM guard counts private bytes less the GPU's share. (2) cuDNN keeps an execution
plan per tensor shape in host RAM (PyTorch caches up to 10,000 of about 1 MB each). With
the degradations working on each crop at its own size and batches as wide as their
widest system, every step brought new shapes: +37 MB of RAM per step and half the
speed spent building plans. Now the degradations' blur and motion kernels are summed
shifted copies (no cuDNN), batch widths are rounded up to 128 px and token lengths to
16 (a few dozen shapes), and the plan cache is bounded at 1,000: pilot_ct's process
stays at ~2 GB of RAM and a step takes half the time. The guard (`--max-gb`, default 7)
checks the job's RAM (data-loader workers included) every 10 steps, logs it every 50,
and saves and stops above the limit; a watchdog thread kills the job within seconds 15%
above it, wherever it is (loading, a step slowed by paging).

**A hung GPU.** On 1 Jan 2027 a run stopped making progress for an hour after the laptop
switched to battery: the GPU showed 99 % use at low clocks, one CPU core spun, and no
step finished, so nothing failed and nothing stopped it. Two guards now (`train/run_guard.py`):
the trainers' own thread exits with code 6 when no step (or evaluation batch) has finished
for `--stall-minutes` (default 15); it cannot save, since the weights live in the stuck
CUDA context, so the rerun resumes from `last.pt`. Because a thread only runs if the stuck
call released Python's lock, the ladder also watches each run's `log.jsonl` and kills the
whole process tree when it has not changed for 20 minutes. Either way the ladder reruns
the run at once, at most twice in a row without getting past the step where it stalled;
after that it writes its `PAUSE` file and waits for a person.
GPU jobs also wait while the laptop runs on its battery (`on_battery` in the ladder:
psutil's battery sensor, or Windows' power status without psutil; no battery counts as
plugged in).

**GPU work stays out of the CPU job queue.** The shared queue caps each job's committed
memory at 6 GB. By the same driver accounting, a CUDA process's GPU memory counts against
that cap. The pilot's first gated reading (2 CUDA workers) failed on 967 of 1,438 systems
with allocation errors, and while it waited for slots the GPU stood idle. So the ladder
runs readings and the fusion itself, in a second thread, while the next run trains. Each
reading waits for 2.2 GB of free GPU memory and 3 GB of available RAM. A run that starts
beside a reading plans with a 2.2 GB smaller budget (3.8 GB on 8 GB). When the reading
ends, the ladder drops a `REPLAN` file in the run's folder; the trainer saves and exits with
code 5, and is rerun at once with the whole budget. Only CPU work (scoring) is queued.

**Degradations on the GPU** (`train/seq_gpu_aug.py`, `--aug auto`). On the CPU they cost
~0.3 core-seconds per system at 20 px per space: the laptop GPU would need ~15 cores to
stay busy, an H100 50-90. The data loader now only decodes, adds margin text and
jitters (~10 ms); scan, video and camera degradations run batched on the training
device with the same recipes. JPEG's loss is reproduced exactly (8x8 DCT and IJG-scaled
quantisation, halves rounded as libjpeg does: within 0.02 grey levels of OpenCV's codec
on average, at every quality).

## 6. Rented-compute recipe and decisions for the owner

Nothing below has been rented or paid for. `train/seq_cloud.sh` is the whole run on one
rented GPU; the owner starts the machine.

**What moves.** Up: the repo and `seq_sources.tar` from `seq_data.py pack` (the two
indexes, the ~23k MusicXML files, the MuseScore PDFs, the SMuFL fonts: 24,517 files, 0.34 GB). The
machine renders its own shards (1M systems = ~38 GB would be a slow upload; rendering
them there takes ~6 h on ~20 spare cores, while the GPU trains). Down: the best EMA
weights (~0.4 GB at fp32 for the main model) and the logs; the real benchmarks are
scored here, so no benchmark data leaves this PC.

**Steps** (any provider: an on-demand Linux machine with one H100, a CUDA PyTorch
image, >= 150 GB disk, SSH access; `HOST` is what the provider shows):

```
# here
python train/seq_data.py pack                     # -> $PRIMAVISTA_DATA/seq/upload/seq_sources.tar
git bundle create pv.bundle HEAD
scp pv.bundle $PRIMAVISTA_DATA/seq/upload/seq_sources.tar HOST:
# there (inside tmux, so a dropped connection does not stop it)
git clone pv.bundle primavista && cd primavista
bash train/seq_cloud.sh ~/seq_sources.tar main 120000
# here, during and after the run
scp "HOST:pv_data/seq/runs/main/{log.jsonl,best.safetensors,ema_*.safetensors}" runs/main/
python train/real_bench.py --engine seq --model runs/main/best.safetensors --beam 4 --sets olimpic_dev
```

Stop the machine as soon as the weights are copied back: it bills by the hour.

**Compute.** The main model (102M) costs ~1.0 TFLOP per system (forward + backward,
352 x 1056 input, 272 tokens). The plan is 120k steps x batch 64 = 7.7M systems seen
(~7 epochs over 1M rendered systems, each a new degradation), the order of Zeus (500
epochs of ~17k systems) and well below U-MusT (600k updates on 2 H100). Expected
throughput at 25-35 % of peak bf16, degradations on the GPU included (the script's
300-step timing run measures it before the long run starts):

| GPU (on-demand, 2026-12-28) | systems/s | hours | RunPod | Lambda | Vast.ai (median) |
|---|---|---|---|---|---|
| H100 SXM 80 GB | 200-300 | 7-11 | $4.39/h: $31-47 | $4.89/h: $35-53 | $1.93/h: $14-21 |
| H100 PCIe 80 GB | 150-220 | 10-14 | $2.89/h: $29-41 | $3.79/h: $38-54 | - |
| A100 80 GB | 70-100 | 21-31 | $2.19/h: $46-68 | - | - |
| RTX 4090 24 GB (batch 32 x 2) | 35-50 | 43-61 | $0.89/h: $38-54 | - | ~$0.50/h: $22-31 |

Add ~2 h per run for setup, the first shards and evaluation. **Recommendation**: one
H100 (RunPod or Lambda on-demand: a provider-run machine, so the data stays with a
known company; Vast.ai hosts are third parties, cheaper but less predictable) for a
**budget cap of ~$150**: the main run (~$40-60), a second run with the lessons of the
first (larger data or the benchmarks' train splits), and the evaluations. Several GPUs
in one machine work too (`NGPU=4 bash train/seq_cloud.sh ...` runs `torchrun`,
data-parallel): 8 H100s finish a run in ~1.5-2 h for a little more money (~$50-70), and 4 RTX
4090s on Vast.ai (~$2/h together) do it in ~11-15 h for ~$25-30. The rendering must then
keep up: ~6 CPU cores per GPU for loading, the rest render (an 8-GPU run needs its 1M
systems rendered before it starts, ~1.5 h on 64 cores).

**What it should reach.** The anchors are published runs of the same shape. Zeus, a
smaller CNN-LSTM, trained 500 epochs on OLiMPiC's 15k synthetic Lieder systems with
augmentation reaches SER 17.7 on OLiMPiC scanned (14.5 when U-MusT re-ran it; 59.9
without augmentation); U-MusT's 12+12-layer d=1024 transformer gets 24.6 from images alone and 13.7
with YouTube audio; Transcoda (59M, 6 h on one RTX 5090, 310k synthetic pages from
PDMX, GrandStaff and OpenScore) is the closest recipe to ours. So, on OLiMPiC scanned:
- main run on our own sources only (no benchmark train split): SER ~16-24, i.e.
  homr's 18.6 within reach, not yet the best published;
- with OLiMPiC synthetic in the mix (decision 2): ~12-16, the level of the best
  published (13.7) without audio;
- fused with the detector and the solver (section 4): the per-bar oracle on the first
  trained model (section 7) bounds what fusion adds; we expect 15-30 % fewer errors than the better
  of the two readings, which is what clears 13.7 (milestone B).
On Camera-GrandStaff, every low published number trains on GrandStaff itself (Zeus
3.0, SMT 6.2); zero-shot we expect ~8-15, with its train split ~3-5. These are
estimates from the anchors: no model of ours is trained yet (section 7).

**Decisions only the owner can make**

1. The GPU rental itself (provider, account, budget cap). Nothing is set up.
2. Training on the benchmarks' own train splits (OLiMPiC synthetic, GrandStaff;
   CC BY-SA 4.0): standard for every published number, but share-alike on weights is
   unsettled for an MIT project.
3. Downloading the IMSLP scans of the OpenScore Lieder songs (real-scan training data
   with exact truth, OLiMPiC's recipe).
4. PDMX pieces without a genre (164k scores, 5,490 MuseScore PDFs already on disk), after
   a check for arrangements of copyrighted songs.
5. GPU time on this PC for the 23M pilot once the detector's runs are done (section 7),
   or straight to the rented run. A CPU pilot is not worth the shared CPU (section 7).
6. Caveat for public claims: GrandStaff and Polish pieces may exist in PDMX under other
   uploads (held out by composer and title only); a melody-level deduplication should
   come before a published number.

## 7. Pilot results (31 Dec 2026)

`pilot_ct` (24M parameters, ImageNet ConvNeXt-tiny start), 8,000 steps x 32 = 256k
samples from 156,824 distinct licence-clean rendered systems (23,504 scores), ~3
GPU-hours on the laptop's RTX 4070. Read with beam 4, systems alone:

| olimpic_dev, all 1,438 scanned systems | LMX SER |
|---|---|
| detector r3 + solver (the shipped reader), same systems | 18.01 (CI 16.2-20.3) |
| sequence pilot | **14.21** (CI 12.1-16.4) |
| sequence pilot + tuplet rule (`primavista/seq/tuplets.py`) | **13.29** |
| fused: pilot + rule, the detector's bar where only it adds up (`seq_fuse.py --choose swap`) | **12.25** |
| fused: logistic rule, cross-validated by piece, pilot rescoring, pilot base | 12.31 |
| ceiling: best bar of either reading (bar oracle, pilot + rule base) | 9.71 |

Its gate was <= 20 and the prediction 22 (16-35). For scale (olimpic_test, so not
paired): homr 18.6, Zeus 17.7, U-MusT 13.67, the best published. Its largest error is
unmarked triplets (section 3); the rest is spread over pitch, duration and
voice/backup tokens, where the detector makes more errors in every category but
tuplets.

The swap fusion is 1.95 SER better than the pilot (95% CI by piece 0.73-3.30), 1.04
better than pilot + rule (0.31-1.86) and 5.76 better than the detector (4.35-7.17).
It needs no fitting, so it carries to a test set unchanged. The bar oracle shows
how much more a better chooser (render-and-compare, learned costs) could get from
the same two readings: 2.5 SER. That gap is the next fusion step, after the test
measurement: a learned bar selector (features of both bars, the sequence model's
scores of each, bar arithmetic, the detector's confidences; trained on rendered
systems read by both, never on benchmark data), then render-and-compare between the
two bars where they disagree.

### olimpic_test, measured once (all 1,493 scanned systems)

| Reading | LMX SER | paired vs detector r3 (95% CI by piece) |
|---|---|---|
| detector r3 + solver | 17.40 | |
| sequence pilot | 12.80 | -4.60 (-6.17..-3.09) |
| pilot + tuplet rule | 12.79 | -4.62 (-6.16..-3.15) |
| **fused (swap, chosen on dev)** | **12.39** | -5.02 (-6.19..-3.83) |

The official tools give the fused reading 12.387 (CI 10.88-14.14), the same as our
scorer. **Headline, on the 1,422 test systems with no near-duplicate in training**
(no training score holds >= 25 % of their rare fingerprints): **fused 12.44**, pilot
12.87, detector r3 17.51 (fused -5.07, CI -6.29..-3.85); 12.39 on all systems. 71 test
systems (25 pieces) were flagged; every reader does better on them (r3 14.92, fused
11.19), so they do not carry the result. 122 systems have too few rare fingerprints
to check and stay in.

Published best on this test set: U-MusT 13.67 (their number, not paired). On the 260
test systems homr read, paired: homr 18.43, fused 10.48 (-7.95, CI -9.71..-6.22). The
tuplet rule was neutral on test (-0.02, CI -0.25..+0.18) after -0.91 on dev, so it
fitted dev more than the music; hidden tuplet numbers in the training data are the
real fix (section 3). The swap gained 0.40 over pilot + rule on test (CI -1.01..+0.20).
OLiMPiC dev and test pieces were held out of training by MuseScore id and by
composer and title (`train/seq_data.py`, `held_out`).

## 7a. Pilot status before training (29 Dec 2026)

**No model is trained yet, so there are no accuracy numbers of our own.** What is
proven, on the CPU: training (resume, validation SER by degradation kind, EMA
checkpoints, data-parallel with two processes, clean `--max-minutes` / `--max-gb`
stops, out-of-memory recovery, the ImageNet start) and real benchmark images end to
end through the job queue (the `seq` engine, the detector, the fusion, whose two bugs a
deliberately untrained model exposed and tests now cover). A CPU pilot is not worth
it: ~2 systems/s in 2.3 GB for a 3M model, against the ~1M systems a model needs
before its real-image SER means anything.

**The laptop ladder** (`train/seq_ladder.py`) runs everything on the laptop GPU once the
detector's runs leave it, one job at a time, each resumable, and only while the GPU is
free (a game or another run makes it wait):
1. timing of the three sizes (150 steps each), then one number of training systems per
   run so that all of it fits ~30 GPU-hours;
2. **the pilot**: `pilot_ct` (24M) from ImageNet weights on all the data rendered when
   it starts (pinned: every later run trains on the same set, and each result records
   its number of distinct systems); read on
   all of olimpic_dev, and on 500 GrandStaff and 500 Camera-GrandStaff systems (beam 4);
   **gate: olimpic_dev SER <= ~20** (Zeus 17.7, homr 18.6 on the scanned test);
3. **fusion** with the detector's reading of olimpic_dev (learned solver costs): first
   the per-bar ceiling, then the fused result; gate: >= 2 SER better than both;
4. the same model from scratch (what the ImageNet start is worth);
5. **the scaling ladder**: 11M / 24M / 59M x a quarter / all of the pinned data, each
   read on the same 500 olimpic_dev systems. The
   predicted SER of each run is written down before it starts, and the fitted curve
   decides the big run.

**Data on disk** (29 Dec, before the overnight rendering): 8,197 training systems
(4,033 Verovio-engraved, 4,164 from MuseScore PDFs) and 2,143 validation systems.
Rendering continues through the shared job queue (three loops, so a chunk is always
waiting); what is rendered after the pilot starts serves the next, larger run. A pilot
that misses its gate on fewer than ~60k distinct systems is rerun once the data exists
before the recipe is judged.
