"""Make simulated-Bayer RAW bundles (.npz) by running an ISP *backwards* on rendered scenes.

Each bundle holds: raw (uint16 RGGB mosaic, 10-bit, black level 64), meta (JSON) and the
'camera JPEG' reference. Replace with real DNGs from a phone's Pro/RAW mode for the project.
"""
import json
from pathlib import Path
import numpy as np
import cv2

OUT = Path(__file__).parent
rng = np.random.default_rng(2)
CCM = np.array([[1.55, -0.40, -0.15], [-0.25, 1.50, -0.25], [-0.10, -0.45, 1.55]], np.float32)


def srgb_to_linear(x):
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def scene_desk(W=960, H=720):
    img = np.full((H, W, 3), (200, 215, 225), np.uint8)
    # colour checker (24 patches, approx. sRGB values, BGR order)
    patches = [(68, 82, 115), (130, 150, 194), (157, 122, 98), (67, 108, 87), (177, 128, 133), (170, 189, 103),
               (44, 126, 214), (166, 91, 80), (99, 90, 193), (108, 60, 94), (64, 188, 157), (46, 163, 224),
               (150, 61, 56), (73, 148, 70), (60, 54, 175), (31, 199, 231), (149, 86, 187), (161, 133, 8),
               (242, 243, 243), (200, 200, 200), (160, 160, 160), (121, 122, 122), (85, 85, 85), (52, 52, 52)]
    for k, c in enumerate(patches):
        r, q = divmod(k, 6)
        x, y = 40 + q * 75, 40 + r * 75
        cv2.rectangle(img, (x, y), (x + 65, y + 65), c, -1)
    # resolution wedge and fine stripes (demosaicing stress test)
    for i in range(0, 300, 6):
        cv2.line(img, (520 + i, 40), (520 + i // 2 + 150, 340), (20, 20, 20), 1)
    for y in range(380, 680, 4):
        cv2.line(img, (40, y), (480, y), (30, 30, 30) if (y // 4) % 2 else (240, 240, 240), 2)
    cv2.putText(img, "CSE381 ISP", (520, 450), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (40, 40, 160), 4)
    cv2.circle(img, (700, 580), 90, (40, 160, 60), -1)
    cv2.circle(img, (700, 580), 50, (20, 120, 230), -1)
    return img


def scene_outdoor(W=960, H=720):
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    img = np.zeros((H, W, 3), np.float32)
    img[:] = np.stack([230 - 0.15 * yy, 190 - 0.1 * yy, 120 + 0.05 * yy], -1)  # sky (BGR)
    ground = yy > 430
    img[ground] = np.array([90, 150, 190])
    for x0 in range(60, W, 180):  # palm-ish trees
        cv2.rectangle(img, (x0 + 40, 300), (x0 + 55, 470), (40, 70, 100), -1)
        cv2.ellipse(img, (x0 + 48, 290), (70, 35), 0, 0, 360, (50, 130, 60), -1)
    tex = rng.normal(0, 6, img.shape)
    return np.clip(img + tex, 0, 255).astype(np.uint8)


def make_raw(srgb8, wb_gains_bgr, black=64, white=1023, noise=0.004):
    """Inverse ISP: un-gamma -> inverse CCM -> inverse WB -> RGGB mosaic -> add black + noise."""
    lin = srgb_to_linear(srgb8.astype(np.float32) / 255)
    cam = np.clip(lin @ np.linalg.inv(CCM).T, 0, 1)
    cam = cam / np.asarray(wb_gains_bgr, np.float32)  # the illuminant tints the sensor data
    h, w = cam.shape[:2]
    mosaic = np.zeros((h, w), np.float32)
    mosaic[0::2, 0::2] = cam[0::2, 0::2, 2]  # R
    mosaic[0::2, 1::2] = cam[0::2, 1::2, 1]  # G
    mosaic[1::2, 0::2] = cam[1::2, 0::2, 1]  # G
    mosaic[1::2, 1::2] = cam[1::2, 1::2, 0]  # B
    mosaic = mosaic + rng.normal(0, noise, mosaic.shape) * np.sqrt(mosaic + 0.01)
    raw = np.clip(black + mosaic * (white - black), 0, white).astype(np.uint16)
    return raw


if __name__ == "__main__":
    for name, scene, gains in (("desk_scene", scene_desk(), (1.45, 1.0, 1.9)),
                               ("outdoor_scene", scene_outdoor(), (1.7, 1.0, 1.6))):
        raw = make_raw(scene, gains)
        meta = {"black_level": 64, "white_level": 1023, "pattern": "RGGB", "bits": 10,
                "as_shot_gains": list(gains), "ccm": CCM.tolist()}
        np.savez_compressed(OUT / f"{name}.npz", raw=raw, meta=json.dumps(meta), reference=scene)
    print("wrote samples/desk_scene.npz and samples/outdoor_scene.npz")
