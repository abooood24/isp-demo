"""Load RAW-like inputs: our .npz bundles, or real DNG/CR2/NEF files via rawpy if installed."""
import json
from pathlib import Path
import numpy as np


def load(path):
    path = Path(path)
    if path.suffix == ".npz":
        d = np.load(path, allow_pickle=False)
        meta = json.loads(str(d["meta"]))
        return d["raw"], meta, (d["reference"] if "reference" in d.files else None)
    try:
        import rawpy
    except ImportError as e:
        raise RuntimeError("install rawpy to open camera RAW files (pip install rawpy)") from e
    with rawpy.imread(str(path)) as r:
        raw = r.raw_image_visible.copy()
        pattern = "".join("RGBG"[i] for i in r.raw_pattern.ravel())
        meta = {"black_level": float(np.mean(r.black_level_per_channel)), "white_level": float(r.white_level),
                "pattern": pattern.replace("RGBG", "RGGB"),
                "as_shot_gains": [r.camera_whitebalance[2] / r.camera_whitebalance[1], 1.0,
                                  r.camera_whitebalance[0] / r.camera_whitebalance[1]]}
        ref = r.postprocess(use_camera_wb=True)[..., ::-1]  # camera's own rendering for comparison
    return raw, meta, ref
