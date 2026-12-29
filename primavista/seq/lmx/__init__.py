"""Linearized MusicXML (LMX): the token format of the OLiMPiC benchmark.

Vendored from https://github.com/ufal/olimpic-icdar24 (commit f4f45ac,
app/linearization and app/symbolic), MIT licence, copyright 2024 Jiri Mayer:
see LICENSE.txt in this folder. Only the import lines were changed (the files
sit in one package here). Using the benchmark's own linearizer means the
sequence reader learns exactly the token sequence OLiMPiC scores, and its
delinearizer turns the reader's tokens back into MusicXML.

Format: docs in the upstream repository (docs/linearized-musicxml.md).
"""
from .Delinearizer import Delinearizer
from .Linearizer import Linearizer
from .part_to_score import part_to_score
from .split_part_to_systems import split_part_to_systems
from .vocabulary import ALL_TOKENS, NOTE_TYPE_TO_QUARTER_MULTIPLE, PITCH_TOKENS

__all__ = ["Delinearizer", "Linearizer", "part_to_score", "split_part_to_systems", "ALL_TOKENS",
           "NOTE_TYPE_TO_QUARTER_MULTIPLE", "PITCH_TOKENS"]
