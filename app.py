"""Build-Your-Own-ISP: step through a camera pipeline in the browser.

    streamlit run app.py
"""
from pathlib import Path
import numpy as np
import streamlit as st
import cv2

from src.isp import STAGES, run_pipeline, psnr
from src.raw_io import load

st.set_page_config(page_title="Build-Your-Own ISP", layout="wide")
st.title("Build-Your-Own ISP")
st.caption("Black level → demosaic → white balance → colour matrix → gamma. Move the slider to watch each stage.")

samples = sorted(Path("samples").glob("*.npz"))
choice = st.sidebar.selectbox("Sample RAW", [p.name for p in samples])
upload = st.sidebar.file_uploader("…or upload a .npz RAW bundle / DNG", type=["npz", "dng"])
demosaic = st.sidebar.radio("Demosaic", ["bilinear", "ea", "vng"],
                            format_func={"bilinear": "Bilinear (from scratch)", "ea": "Edge-aware (OpenCV)",
                                         "vng": "VNG (OpenCV)"}.get)
wb = st.sidebar.radio("White balance", ["gray_world", "as_shot", "manual"])
gains = None
if wb == "manual":
    r = st.sidebar.slider("Red gain", 0.5, 3.0, 1.8, 0.05)
    b = st.sidebar.slider("Blue gain", 0.5, 3.0, 1.5, 0.05)
    gains = np.array([b, 1.0, r], np.float32)  # BGR
use_ccm = st.sidebar.checkbox("Colour correction matrix", True)

if upload is not None:
    tmp = Path("/tmp") / upload.name
    tmp.write_bytes(upload.getvalue())
    raw, meta, ref = load(tmp)
else:
    raw, meta, ref = load(Path("samples") / choice)


@st.cache_data
def cached(raw_bytes, shape, meta_items, demosaic, wb, gains_t, use_ccm):
    raw_arr = np.frombuffer(raw_bytes, np.uint16).reshape(shape)
    return run_pipeline(raw_arr, dict(meta_items), demosaic, wb,
                        None if gains_t is None else np.array(gains_t, np.float32), use_ccm)


meta_items = tuple((k, tuple(v) if isinstance(v, list) else v) for k, v in meta.items() if k != "ccm")
outs, used_gains = cached(raw.astype(np.uint16).tobytes(), raw.shape, meta_items, demosaic, wb,
                          None if gains is None else tuple(gains), use_ccm)
stage = st.select_slider("Pipeline stage", options=STAGES, value=STAGES[-1])
left, right = st.columns(2)
with left:
    st.subheader(stage)
    st.image(cv2.cvtColor(outs[stage], cv2.COLOR_BGR2RGB), width="stretch")
    st.caption(f"WB gains (R, G, B): {used_gains[2]:.2f}, {used_gains[1]:.2f}, {used_gains[0]:.2f}")
with right:
    st.subheader("Camera's own JPEG")
    if ref is not None:
        st.image(cv2.cvtColor(ref, cv2.COLOR_BGR2RGB), width="stretch")
        st.metric("PSNR of your ISP vs camera JPEG", f"{psnr(outs['Gamma (final)'], ref):.1f} dB")
    else:
        st.info("No reference JPEG bundled with this RAW.")
with st.expander("Zoom: demosaicing artefacts (centre crop, 4×)"):
    h, w = outs["Demosaic"].shape[:2]
    crop = outs["Gamma (final)"][h // 2 - 40:h // 2 + 40, w // 2 - 60:w // 2 + 60]
    st.image(cv2.cvtColor(cv2.resize(crop, None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST),
                          cv2.COLOR_BGR2RGB))
