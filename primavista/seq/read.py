"""Reading with the sequence model: canonical system crops (the page
pipeline's, 20 px per staff space) -> LMX tokens -> MusicXML.

    model = seq.model.load(path)
    readings = read_crops(crops, model, beam=4)   # per crop: [(tokens, log-prob), ...] best first
    xml = tokens_to_musicxml(join_systems([r[0][0] for r in readings]))
"""
import numpy as np

from . import tokens as T


def to_input(img, cfg, rng=None, max_w=None):
    """uint8 canonical crop (0 = ink) -> float32 (h, w), paper = 1, at
    cfg.scale (x U(0.92, 1.08) when rng is given), shrunk to fit cfg.height
    and max_w."""
    import cv2
    s = cfg.scale * (rng.uniform(0.92, 1.08) if rng is not None else 1.0)
    h, w = img.shape
    s = min(s, cfg.height / h, (max_w or 4096) / w)
    nh, nw = max(16, int(round(h * s))), max(16, int(round(w * s)))
    x = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    return x.astype(np.float32) / 255.0


def batch_images(arrs, height, mult=16):
    """float32 (h, w) arrays -> (B, 1, height, W) padded with paper (images
    centred vertically) and the stride-16 padding mask (True = padding)."""
    W = int(np.ceil(max(a.shape[1] for a in arrs) / mult) * mult)
    out = np.ones((len(arrs), 1, height, W), np.float32)
    mask = np.ones((len(arrs), height // 16, W // 16), bool)
    for i, a in enumerate(arrs):
        h, w = a.shape
        y0 = (height - h) // 2
        out[i, 0, y0:y0 + h, :w] = a
        mask[i, y0 // 16:int(np.ceil((y0 + h) / 16)), :int(np.ceil(w / 16))] = False
    return out, mask


def read_crops(crops, model, beam=1, device=None, batch=8, max_len=None, bar_penalty=0.0):
    """Canonical crops -> per crop a list of (tokens, log-prob), best first
    (one entry when beam = 1). bar_penalty > 0 (beam search only): closing a
    bar that is too short costs that many nats (constrain.bar_closing_bias)."""
    import torch
    device = device or next(model.parameters()).device
    xs = [to_input(c, model.cfg) for c in crops]
    out = []
    for i in range(0, len(xs), batch):
        img, mask = batch_images(xs[i:i + batch], model.cfg.height)
        img, mask = torch.from_numpy(img).to(device), torch.from_numpy(mask).to(device)
        if beam <= 1:
            for ids, lp in model.greedy(img, mask, max_len=max_len):
                out.append([(T.decode(ids + [T.EOS]), lp)])
        else:
            bias = None
            if bar_penalty > 0:
                from .constrain import bar_closing_bias
                bias = bar_closing_bias(bar_penalty)
            for hyps in model.generate(img, mask, beam=beam, max_len=max_len, bias=bias):
                out.append([(T.decode(ids + [T.EOS]), lp) for ids, lp, _ in hyps])
    return out


def join_systems(systems):
    """Token lists of consecutive systems -> one part's tokens. Each system
    after the first re-states clefs and key; the delinearizer accepts that,
    and LMX scoring of a page compares measures, so they are kept."""
    return [t for s in systems for t in s]


def system_crop(gray):
    """One photographed / scanned system (any scale) -> (canonical crop,
    number of systems found): the page pipeline's crop nearest the image
    centre, as the detector reader gets it on the benchmark."""
    from .. import pages
    H, W = gray.shape
    py, px = int(0.6 * H), int(0.05 * W)
    padded = np.full((H + 2 * py, W + 2 * px), 255, np.uint8)
    padded[py:py + H, px:px + W] = gray
    page = pages.prepare_page(pages.PageSource("system", padded), 2)
    crops = page.crops()
    if not crops:
        raise ValueError("no system found")
    cy = page.img.shape[0] / 2
    k = min(range(len(crops)), key=lambda i: abs((page.boxes[i][0] + page.boxes[i][1]) / 2 - cy))
    return crops[k], len(crops)


def read_system_image(gray, model, beam=1, bar_penalty=0.0):
    """One system image -> (readings of its central system, info)."""
    crop, n = system_crop(gray)
    return read_crops([crop], model, beam, bar_penalty=bar_penalty)[0], {"crops": n, "crop": crop}
