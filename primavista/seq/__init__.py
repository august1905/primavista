"""The sequence reader: image of one system -> score tokens (LMX), the second
reader beside the detector + rhythm solver (see docs/seq-reader.md).

    from primavista.seq import tokens          # tokens <-> MusicXML, no torch
    from primavista.seq import model           # the network (needs torch)
"""
