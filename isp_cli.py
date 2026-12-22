"""Run the ISP from the command line: writes every stage and a comparison strip.

    python isp_cli.py --raw samples/desk_scene.npz --output results/
    python isp_cli.py --raw samples/desk_scene.npz --compare     # PSNR of each demosaic method
"""
import argparse
from pathlib import Path
import cv2
import numpy as np

from src.isp import STAGES, run_pipeline, psnr
from src.raw_io import load


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw", required=True)
    ap.add_argument("--output", default="results")
    ap.add_argument("--demosaic", default="bilinear", choices=["bilinear", "ea", "vng"])
    ap.add_argument("--wb", default="gray_world", choices=["gray_world", "as_shot"])
    ap.add_argument("--compare", action="store_true")
    args = ap.parse_args()
    raw, meta, ref = load(args.raw)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    stages, gains = run_pipeline(raw, meta, args.demosaic, args.wb)
    name = Path(args.raw).stem
    for i, s in enumerate(STAGES):
        cv2.imwrite(str(out / f"{name}_{i}_{s.split()[0].lower()}.png"), stages[s])
    tiles = [cv2.resize(stages[s], (320, 240)) for s in STAGES]
    for t, s in zip(tiles, STAGES):
        cv2.putText(t, s, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
        cv2.putText(t, s, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    cv2.imwrite(str(out / f"{name}_stages.jpg"), np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:])]))
    print(f"{name}: WB gains R={gains[2]:.2f} G={gains[1]:.2f} B={gains[0]:.2f}; stages written to {out}/")
    if args.compare and ref is not None:
        for dm in ("bilinear", "ea", "vng"):
            for wb in ("gray_world", "as_shot"):
                final = run_pipeline(raw, meta, dm, wb)[0]["Gamma (final)"]
                print(f"  demosaic={dm:8s} wb={wb:10s}  PSNR vs camera JPEG {psnr(final, ref):5.2f} dB")


if __name__ == "__main__":
    main()
