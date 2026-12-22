# Build-Your-Own-ISP Demo

An interactive web app that shows what happens inside a camera between the sensor and the JPEG. Pick a RAW image and drag a slider to watch each Image Signal Processor stage being applied: black level, demosaicing, white balance, colour correction and gamma. Then compare the result with the camera's own JPEG. It turns the Lab 9 mini-ISP into something a visitor can play with.

![demo](results/demo.jpg)

*Every stage of the pipeline on the simulated "desk" RAW. The wedge and stripes are a deliberate demosaicing stress test: watch the colour moiré appear.*

## Result
Outdoor scene: **30.1 dB** PSNR against the camera's reference rendering (bilinear demosaic, as-shot white balance). The desk scene scores 17–21 dB overall because its stripe and wedge patterns sit right at the sensor's Nyquist limit, so every demosaicer aliases there (VNG does best at 20.5 dB); the colour-checker region alone reaches 25 dB.

## Pipeline (`src/isp.py`)
1. **Black level** subtraction and normalisation (10-bit, black = 64, white = 1023).
2. **Demosaicing** of the RGGB Bayer mosaic: bilinear, written from scratch with normalised convolution, or OpenCV edge-aware / VNG for comparison.
3. **White balance**: gray-world estimate, the camera's as-shot gains, or manual sliders.
4. **Colour correction matrix**: sensor RGB → sRGB primaries.
5. **sRGB gamma** encoding.

Stretch goal: side-by-side comparison with the phone's own JPEG plus a PSNR readout, and a 4× zoom panel for demosaicing artefacts.

## How to run
```bash
git clone https://github.com/<username>/isp-demo
cd isp-demo
pip install -r requirements.txt
python samples/make_samples.py          # two simulated-Bayer RAW bundles (.npz)
streamlit run app.py                    # opens http://localhost:8501
python isp_cli.py --raw samples/desk_scene.npz --output results/ --compare   # same pipeline, no browser
```
Real RAW files: `pip install rawpy`, then upload a `.dng` from your phone's Pro/RAW mode in the app.

## Deploy for free (Hugging Face Spaces)
Create a new Space with the **Streamlit** SDK, push this repository to it (including `samples/*.npz`), and it builds automatically. Put the Space link at the top of this README.

## Project structure
```
app.py                   Streamlit UI: stage slider, demosaic/WB options, JPEG comparison, zoom
isp_cli.py               command-line version, writes every stage + PSNR comparison
src/isp.py               the ISP stages (from scratch) + OpenCV demosaic baselines
src/raw_io.py            loads .npz bundles or real camera RAW via rawpy
samples/make_samples.py  inverse ISP: turns rendered scenes into realistic Bayer RAW + reference JPEG
```

## What I learned
Building the RAW samples meant running the ISP backwards, which showed which steps are invertible and which aren't: saturated colours fall outside the sensor gamut and get clipped, so no ISP can recover them exactly. Demosaicing is where most of the visible artefacts come from, and fine patterns near the pixel pitch defeat every interpolation method.

## Built with
Python · OpenCV · NumPy · Streamlit — CSE381 Computer Vision, MSA University
