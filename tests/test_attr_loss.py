"""The attribute loss of ReaderNet v2 (train/train_reader.attr_loss)."""
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
TRAIN = Path(__file__).resolve().parents[1] / "train"
sys.path.insert(0, str(TRAIN))
rd = pytest.importorskip("reader_data")
tr = pytest.importorskip("train_reader")
from primavista import net as rnet  # noqa: E402


def _model():
    cfg = dict(rnet.DEFAULT_CONFIG)
    cfg.update({"attrs": [[n, k] for n, k in zip(rd.ATTR_NAMES, rd.ATTR_SIZES)], "side_mask": 8,
                "compose": rd.COMPOSE_DECODE})
    return rnet.ReaderNet(rd.N_CLASSES, rd.N_MASKS, cfg).train()


def test_octave_is_taught_along_the_box():
    """A clef's octave label reaches cells along its box and around its centre
    (so the head must read the 8 itself), a notehead's attributes only its
    centre."""
    torch.manual_seed(0)
    model = _model()
    hh, hw = 48, 40
    C = model.point_head.c1.conv.in_channels
    attrs = torch.full((1, 2, 6), -1, dtype=torch.long)
    attrs[0, 0, 5] = 2                                   # a clef_G8vb: octave 8vb
    attrs[0, 1, :5] = torch.tensor([1, 1, 4, 0, 0])      # a notehead
    ok = torch.tensor([[True, True]])
    ind = torch.tensor([[10 * hw + 10, 10 * hw + 30]])
    d2 = torch.randn(1, C, hh, hw, requires_grad=True)
    box_h = torch.tensor([[50.0, 6.0]])                  # the clef's box: 50 cells tall
    loss = tr.attr_loss(model, d2, ok, ind, attrs, hw, box_h=box_h)
    loss.backward()
    g = d2.grad.abs().sum(1)[0]                          # (hh, hw)
    # 0.6 * 50 = 30 rows below the clef's centre (row 10 -> 40): where a treble clef's 8 is
    assert g[40, 8:13].sum() > 0 and g[43:, 8:13].sum() == 0
    # rows above the clef's centre clamp at the map's top edge
    assert g[0:3, 8:13].sum() > 0
    # nothing far from the notehead (its own patch: rows 8-12)
    assert g[20:, 28:33].sum() == 0 and g[8:13, 28:33].sum() > 0
    assert (0.0, 0, 0) not in tr.OCT_POINTS and len(tr.OCT_POINTS) == 30


def test_attr_loss_without_octave_targets():
    model = _model()
    hw = 40
    attrs = torch.full((1, 2, 6), -1, dtype=torch.long)      # two noteheads (BatchNorm needs > 1)
    attrs[0, 0, :5] = torch.tensor([0, 2, 1, 1, 0])
    attrs[0, 1, :5] = torch.tensor([1, 1, 3, 0, 0])
    d2 = torch.randn(1, model.point_head.c1.conv.in_channels, 24, hw)
    loss = tr.attr_loss(model, d2, torch.tensor([[True, True]]), torch.tensor([[5 * hw + 5, 9 * hw + 20]]), attrs, hw)
    assert torch.isfinite(loss) and loss > 0
