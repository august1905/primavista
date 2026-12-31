"""The reader's semantic model of one system: measures of events (chords and
rests) with their candidate durations, filled in by assemble.py, timed by
rhythm.py and written by musicxml.py."""
from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction as F

TYPES = ["breve", "whole", "half", "quarter", "eighth", "16th", "32nd", "64th", "128th"]
TYPE_DUR = {t: F(8) / (2 ** i) for i, t in enumerate(TYPES)}   # quarters
STEPS = "CDEFGAB"
SEMI = [0, 2, 4, 5, 7, 9, 11]


def dotted(base, dots):
    return base * (2 - F(1, 2 ** dots))


def type_of_beams(n):
    """Type of a black note with n beams/flags."""
    return TYPES[min(len(TYPES) - 1, 3 + max(0, n))]


def diatonic(step, octave):
    return octave * 7 + STEPS.index(step)


def midi(step, octave, alter):
    return 12 * (octave + 1) + SEMI[STEPS.index(step)] + int(alter)


@dataclass
class Note:
    """One notehead of a chord. step/octave/alter: SOUNDING pitch (ottava
    applied); acc: displayed accidental ('sharp', 'flat', 'natural',
    'double-sharp', 'flat-flat') or None."""
    step: str = "C"
    octave: int = 4
    alter: int = 0
    acc: str | None = None
    staff: int = 1
    x: float = 0.0
    y: float = 0.0
    sstep: int = 0               # staff step (0 = bottom line)
    head: str = "black"          # black | half | whole | breve | x
    tie_start: bool = False
    tie_stop: bool = False
    conf: float = 1.0            # the head's detection score
    pconf: float = 1.0           # confidence in the pitch (head, its line or space, accidental)
    psrc: str = "key"            # where the alteration comes from: acc | unison | carry | tie | key
    pfeat: dict | None = None    # what pconf was computed from
    gid: object = None           # detection / truth id
    ottava: int = 0              # octaves applied (+1 = 8va)

    @property
    def midi(self):
        return midi(self.step, self.octave, self.alter)


@dataclass
class Cand:
    """A candidate written duration of an event."""
    base: F                      # undotted type duration (quarters)
    dots: int = 0
    cost: float = 0.0
    why: str = ""
    feat: dict | None = None     # the features of its cost (costs.py): cost = w . feat

    @property
    def written(self):
        return dotted(self.base, self.dots)

    @property
    def type(self):
        for t, d in TYPE_DUR.items():
            if d == self.base:
                return t
        return "quarter"


@dataclass
class Event:
    """A chord (notes) or a rest of one voice."""
    kind: str = "chord"          # chord | rest
    notes: list = field(default_factory=list)
    staff: int = 1               # staff of the event (rests; chords: of its stem side)
    x: float = 0.0               # column x (px): centre of the normally placed heads / rest
    x_left: float = 0.0          # left edge (px) for default-x
    y: float = 0.0
    stem: str | None = None      # up | down | None
    stem_x: float | None = None
    stem_y: tuple | None = None  # (top, bottom) rows
    beams: int = 0               # beams (or flags) at this stem
    flags: int = 0
    dots: int = 0
    beam_group: int | None = None
    grace: bool = False
    grace_slash: bool = False
    measure_rest: bool = False
    cands: list = field(default_factory=list)
    tuplet_hint: object = None   # TupletHint the event belongs to (detected number/bracket)
    chain: int | None = None     # voice chain index within the measure
    voice: int = 1
    conf: float = 1.0
    gid: object = None
    # solved
    onset: F | None = None
    dur: F | None = None
    cand: Cand | None = None
    ratio: F = F(1)              # tuplet ratio (sounding / written), e.g. 2/3
    tuplet: tuple | None = None  # (actual, normal) of the chosen tuplet
    tuplet_pos: str | None = None   # start | stop | None
    beam_tags: list = field(default_factory=list)   # [(number, begin|continue|end|forward hook|backward hook)]
    principal: object = None     # grace: the event it leads into
    graces: list = field(default_factory=list)      # graces leading into this event
    # marks.py: what is printed on the event besides its notes
    marks: list = field(default_factory=list)       # [Mark] articulations, fermata, ornaments, ...
    lyrics: list = field(default_factory=list)      # text.py: [(verse, syllabic, text, extend)]
    slurs: list = field(default_factory=list)       # [(type "start"|"stop", number, placement)]

    @property
    def is_rest(self):
        return self.kind == "rest"


@dataclass
class Mark:
    """A notation printed on an event (written in its first note's
    <notations>, an arpeggio on every note of the chord). kind:
    articulation (name: staccato, accent, tenuto, strong-accent,
    other-articulation, breath-mark, caesura) | fermata (name: upright,
    inverted) | ornament (name: trill-mark, other-ornament) | tremolo
    (name: single, start, stop; value: strokes) | arpeggiate | technical
    (name: fingering; value: its text)."""
    kind: str
    name: str = ""
    placement: str | None = None   # above | below
    value: int | None = None
    number: int | None = None      # arpeggiate across staves
    score: float = 1.0
    note: object = None            # the one note of a chord it is for (a fingering), else None


@dataclass
class Direction:
    """A <direction> of a measure, written where its anchor event is (before
    or after it, in that event's voice) or, with no anchor, at the bar's
    start. kind: wedge (attrs type crescendo|diminuendo|stop, number) |
    pedal (type start|stop) | octave-shift (type up|down|stop, size,
    number) | segno | coda; text (text.py, written by textxml.py): words
    (text; attrs font-style, sound) | dynamics (attrs value: p, mf, sfz ...)
    | tempo (attrs text.parse_tempo) | harmony (a chord symbol; attrs
    text.parse_chord)."""
    kind: str
    attrs: dict = field(default_factory=dict)
    staff: int = 1
    anchor: object = None          # Event
    where: str = "before"          # before | after
    placement: str | None = None
    text: str | None = None
    x: float = 0.0


@dataclass
class TupletHint:
    num: int                     # printed number
    x: float
    y: float
    staff: int
    events: list = field(default_factory=list)   # events it spans
    bracket: bool = False
    score: float = 1.0
    read: bool = False           # the text reader read this number in its box
    alt: int = 0                 # the other reading where the network's class and the text reader disagree (0: none)


@dataclass
class Measure:
    x0: float = 0.0
    x1: float = 0.0
    events: list = field(default_factory=list)
    graces: list = field(default_factory=list)
    clefs: list = field(default_factory=list)    # [(staff, x, (sign, line, octave_change))] changes in this bar
    key: int | None = None       # key signature printed at its start (fifths)
    time: tuple | None = None    # time signature printed at its start
    time_symbol: str | None = None  # common | cut
    nominal: F | None = None     # bar length from the time signature in effect
    cur_time: tuple | None = None  # the time signature in effect (num, den)
    ts_unsure: tuple | None = None  # (reading or None, readings to try): printed, not read for sure
    all_events: list = field(default_factory=list)  # before the solver dropped any
    left_bar: str | None = None  # bar-style of a printed left barline (heavy-light ...)
    right_bar: str = "regular"
    rep_start: bool = False
    rep_end: bool = False
    ending: tuple | None = None  # (number, start?, stop?)
    pickup: bool = False
    tempo: float | None = None
    # solved
    length: F | None = None
    cost: float = 0.0
    conf: float = 1.0
    alternatives: list = field(default_factory=list)
    # the next readings (rhythm.Solution) that SOUND different from the
    # chosen one, best first, and the solver input they apply to
    # ((sev, groups)): the recording may pick one (assemble.reading_result)
    readings: list = field(default_factory=list)
    solver_input: tuple | None = None
    status: str = ""
    divisions_needed: int = 1
    # marks.py
    directions: list = field(default_factory=list)  # [Direction]
    multi_rest: int | None = None  # first bar of a multi-bar rest of this many bars
    right_fermata: str | None = None  # a fermata over the right barline (upright | inverted)
    placeholder: str | None = None  # a bar standing for music that could not be read (why)


@dataclass
class SystemResult:
    measures: list = field(default_factory=list)
    n_staves: int = 2
    interline: float = 20.0
    clefs: list = field(default_factory=list)   # initial clef per staff (sign, line, octave_change)
    key: int | None = None
    time: tuple | None = None
    time_symbol: str | None = None
    printed_time: bool = False
    time_inferred: bool = False  # no time signature printed or carried: read from the bar lengths
    meter_open: bool = False     # the meter was chosen here from the bars' evidence, not yet settled
    printed_key: bool = False
    printed_clefs: list = field(default_factory=list)
    clef_src: list = field(default_factory=list)   # per staff: printed | carried | default (a guess)
    clef_seen: list = field(default_factory=list)  # per staff: a clef read anywhere on it
    log: list = field(default_factory=list)
    texts: list = field(default_factory=list)       # text.py: the TextItems read
    bar_numbers: list = field(default_factory=list)  # text.py: printed bar numbers vs the count
