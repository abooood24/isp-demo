"""A minimal camera ISP: black level -> demosaic -> white balance -> colour matrix -> gamma.

RAW data is a single-channel Bayer mosaic (RGGB by default) stored as uint16.
All intermediate images are float32 in [0, 1] (linear light) until the gamma stage.
"""
import numpy as np
import cv2

STAGES = ["RAW mosaic", "Black level", "Demosaic", "White balance", "Colour matrix", "Gamma (final)"]


def bayer_masks(shape, pattern="RGGB"):
    h, w = shape
    masks = {c: np.zeros((h, w), bool) for c in "RGB"}
    for k, c in enumerate(pattern):
        dy, dx = divmod(k, 2)
        masks[c][dy::2, dx::2] = True
    return masks


def subtract_black_level(raw, black, white):
    return np.clip((raw.astype(np.float32) - black) / (white - black), 0, 1)


def demosaic_bilinear(mosaic, pattern="RGGB"):
    """From-scratch bilinear demosaicing via normalised convolution."""
    m = bayer_masks(mosaic.shape, pattern)
    k = np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]], np.float32) / 4.0
    out = np.zeros(mosaic.shape + (3,), np.float32)
    for i, c in enumerate("BGR"):  # OpenCV channel order
        sparse = np.where(m[c], mosaic, 0).astype(np.float32)
        weight = m[c].astype(np.float32)
        num = cv2.filter2D(sparse, -1, k, borderType=cv2.BORDER_REFLECT)
        den = cv2.filter2D(weight, -1, k, borderType=cv2.BORDER_REFLECT)
        out[..., i] = np.where(m[c], mosaic, num / np.maximum(den, 1e-6))
    return out


def demosaic_opencv(mosaic, method="ea", pattern="RGGB"):
    """OpenCV demosaicing (edge-aware or VNG) for comparison. Needs a 16-bit input."""
    # OpenCV names Bayer codes after the 2nd row/column, so use the explicit *RGGB* aliases
    codes = {"RGGB": (cv2.COLOR_BayerRGGB2BGR_EA, cv2.COLOR_BayerRGGB2BGR_VNG, cv2.COLOR_BayerRGGB2BGR)}
    ea, vng, bil = codes[pattern]
    m16 = np.clip(mosaic * 65535, 0, 65535).astype(np.uint16)
    if method == "vng":  # VNG only supports 8-bit
        return cv2.cvtColor((mosaic * 255).astype(np.uint8), vng).astype(np.float32) / 255
    code = ea if method == "ea" else bil
    return cv2.cvtColor(m16, code).astype(np.float32) / 65535


def gray_world_gains(rgb, clip_pct=99):
    """Gains that make the scene average neutral (ignoring clipped highlights)."""
    flat = rgb.reshape(-1, 3)
    ok = flat.max(1) < np.percentile(flat.max(1), clip_pct)
    means = flat[ok].mean(0)
    return means[1] / np.maximum(means, 1e-6)  # normalise to green


def white_balance(rgb, gains):
    return np.clip(rgb * np.asarray(gains, np.float32), 0, 1)


# a typical sensor -> sRGB colour correction matrix (rows sum to 1, BGR order)
DEFAULT_CCM = np.array([[1.55, -0.40, -0.15],
                        [-0.25, 1.50, -0.25],
                        [-0.10, -0.45, 1.55]], np.float32)


def colour_matrix(rgb, ccm=DEFAULT_CCM):
    return np.clip(rgb @ ccm.T, 0, 1)


def srgb_gamma(lin):
    a = 0.055
    return np.where(lin <= 0.0031308, 12.92 * lin, (1 + a) * np.power(lin, 1 / 2.4) - a)


def run_pipeline(raw, meta, demosaic="bilinear", wb="gray_world", gains=None, use_ccm=True):
    """Return a dict stage_name -> displayable uint8 BGR image, plus the WB gains used."""
    out = {}
    black, white, pattern = meta["black_level"], meta["white_level"], meta.get("pattern", "RGGB")
    vis = lambda x: (np.clip(x, 0, 1) * 255).astype(np.uint8)
    out["RAW mosaic"] = cv2.cvtColor(vis(raw.astype(np.float32) / white), cv2.COLOR_GRAY2BGR)
    lin = subtract_black_level(raw, black, white)
    out["Black level"] = cv2.cvtColor(vis(lin), cv2.COLOR_GRAY2BGR)
    rgb = demosaic_bilinear(lin, pattern) if demosaic == "bilinear" else demosaic_opencv(lin, demosaic, pattern)
    out["Demosaic"] = vis(rgb)
    if wb == "gray_world":
        gains = gray_world_gains(rgb)
    elif wb == "as_shot":
        gains = np.array(meta["as_shot_gains"], np.float32)
    rgb = white_balance(rgb, gains)
    out["White balance"] = vis(rgb)
    if use_ccm:
        rgb = colour_matrix(rgb, np.array(meta.get("ccm", DEFAULT_CCM), np.float32))
    out["Colour matrix"] = vis(rgb)
    out["Gamma (final)"] = vis(srgb_gamma(rgb))
    return out, gains


def psnr(a, b):
    mse = np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2)
    return 10 * np.log10(255 ** 2 / max(mse, 1e-9))
