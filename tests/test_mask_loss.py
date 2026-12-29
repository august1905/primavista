"""The mask loss of train_reader: BCE + soft Dice per bit; Dice only for bits
that have pixels in the batch."""
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "train"))
tr = pytest.importorskip("train_reader")


def _batch():
    torch.manual_seed(0)
    x = torch.randn(2, 3, 16, 20) - 6.0                   # mostly "off", like sparse bits
    t = torch.zeros(2, 3, 16, 20)
    t[0, 0, 4:6, 3:15] = 1                                  # bit 0 has pixels, bits 1 and 2 none
    w = torch.tensor([1.5, 1.5, 1.0])
    pw = torch.tensor([3.0, 3.0, 1.5])
    return x, t, w, pw


@pytest.mark.parametrize("on_empty", [False, True])
def test_custom_gradient_matches_reference(monkeypatch, on_empty):
    monkeypatch.setattr(tr, "DICE_ON_EMPTY", on_empty)
    x, t, w, pw = _batch()
    a = x.clone().requires_grad_()
    la, pa = tr.mask_loss_ref(a, t, w, pw)
    la.backward()
    b = x.clone().requires_grad_()
    lb, pb = tr._MaskLoss.apply(b, t, w, pw)
    lb.backward()
    assert torch.allclose(la, lb, atol=1e-5) and torch.allclose(pa, pb, atol=1e-5)
    assert torch.allclose(a.grad, b.grad, atol=1e-7, rtol=1e-4)


def test_no_dice_for_bits_absent_from_the_batch(monkeypatch):
    """A bit without pixels gets only BCE's (tiny, calibrating) gradient; the
    old loss pushed it down ~1e5 times harder, so tuplet and volta bracket
    masks sat near logit -14 and never fired."""
    x, t, w, pw = _batch()
    grads = {}
    for on_empty in (True, False):
        monkeypatch.setattr(tr, "DICE_ON_EMPTY", on_empty)
        a = x.clone().requires_grad_()
        loss, per_bit = tr.mask_loss_ref(a, t, w, pw)
        loss.backward()
        grads[on_empty] = a.grad.clone()
        if not on_empty:
            bce_only = tr.W_BCE * torch.nn.functional.binary_cross_entropy_with_logits(
                x[:, 1], t[:, 1], pos_weight=pw[1]).item()
            assert per_bit[1].item() == pytest.approx(bce_only, rel=1e-5)
    # the bit with pixels: unchanged
    assert torch.allclose(grads[True][:, 0], grads[False][:, 0])
    # the empty bits: pushed down far less (the ratio grows with the pixels in
    # a batch, N / (4 (P + 1)^2): ~10 here, ~1e5 for a training batch)
    assert grads[False][:, 1].sum() > 0 and grads[True][:, 1].sum() > 5 * grads[False][:, 1].sum()


def _cpu_kernels(name):
    """CPU stand-ins of the CUDA jiterator kernels of _MaskJit."""
    F = torch.nn.functional

    def fwd(x, t, pw):
        p = torch.sigmoid(x)
        return pw * t * F.softplus(-x) + (1 - t) * F.softplus(x), p * t, p

    def bwd(x, t, pw, cb, S, J, cd):
        p = torch.sigmoid(x)
        d_bce = p * (pw * t + 1 - t) - pw * t
        d_dice = -(2 * t * S - J) / (S * S) * p * (1 - p)
        return cb * d_bce + cd * d_dice
    return {"mask_fwd": fwd, "mask_bwd": bwd}[name]


@pytest.mark.parametrize("on_empty", [False, True])
def test_gpu_loss_wiring_matches_reference(monkeypatch, on_empty):
    """_MaskJit (the CUDA path) assembles the same loss and gradient, with the
    jiterator kernels replaced by CPU equivalents."""
    monkeypatch.setattr(tr, "DICE_ON_EMPTY", on_empty)
    monkeypatch.setattr(tr, "_jit", _cpu_kernels)
    x, t, w, pw = _batch()
    a = x.clone().requires_grad_()
    la, pa = tr.mask_loss_ref(a, t, w, pw)
    la.backward()
    b = x.clone().requires_grad_()
    lb, pb = tr._MaskJit.apply(b, t, w, pw)
    lb.backward()
    assert torch.allclose(la, lb, atol=1e-5) and torch.allclose(pa, pb, atol=1e-5)
    assert torch.allclose(a.grad, b.grad, atol=1e-7, rtol=1e-4)
