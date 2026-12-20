[README.md](https://github.com/user-attachments/files/36620776/README.md)
<div align="center">

# GlassVision AI

**Automated assessment of optical distortion in glass and insulating glass units  
using computer vision**

![Python](https://img.shields.io/badge/Python-3.10%2B-2ee6a6?style=flat-square&logo=python)
![OpenCV](https://img.shields.io/badge/OpenCV-4.x-22a7f0?style=flat-square&logo=opencv)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ff3d8b?style=flat-square&logo=pytorch)
![Status](https://img.shields.io/badge/status-prototype-ffb020?style=flat-square)
![GOST](https://img.shields.io/badge/GOST-33003--2014-7fffd4?style=flat-square)
![License](https://img.shields.io/badge/license-MIT-2ee6a6?style=flat-square)

*Individual research project · Yuri Chesnokov · Grade 10 SF*

</div>

---

## About

Optical distortion of glass is regulated by **GOST 111-2014**, **GOST 30826-2014** and **GOST 24866-2014**, and all of them refer to a single test method — **GOST 33003-2014**. The traditional procedure is visual: an operator observes a reference screen (zebra or brick wall) through the specimen while rotating it, and records the angle at which the pattern distortion is still invisible. The method is subjective, depends on eyesight and fatigue, leaves no digital trace and cannot be integrated into a quality-management system.

**GlassVision AI** automates the *execution* of that same standard method: the operator's eye is replaced by a numerical metric — the root-mean-square displacement of the screen pattern. The output is the **angle of absence of distortion**, a verdict against the product requirement, and a digital test protocol.

> ⚠️ **Status.** Software prototype with model-based validation. The measurement procedure is **not certified**; real-specimen tests are planned (see [Validation](#validation)). Numeric thresholds not set by the standard are explicitly marked as project assumptions.

---

## The problem

The existing standard method does not provide:

- an objective **quantitative** measurement of the angle (manual error ≈ 5°);
- automatic documentation and archiving of results;
- reproducibility when the operator changes;
- algorithmic separation of unacceptable geometric distortion from permitted optical phenomena (anisotropy, interference).

---

## Method

```
Rotation video of the specimen
        ↓
Reference frame (specimen perpendicular to camera, θ = 90°)
        ↓
Dense displacement field u(x, y) — Farnebäck optical flow
        ↓
RMS per frame with local defects excluded (cl. 6.4 GOST 33003)
        ↓
RMS crossing the visibility threshold τ  →  angle of absence of distortion θ*
        ↓
Verdict against the requirement + JSON / CSV protocol
```

**Distortion metric:**

```
RMS = √( (1/N) · Σ ‖uᵢ‖² ),   i ∈ region outside the local-defect mask
```

**Computer-vision tools**

| Method | Purpose |
|---|---|
| Hough transform | Straight lines of the zebra screen and their curvature: `ρ = x·cos θ + y·sin θ` |
| Harris / Shi–Tomasi | Fiducials — corners of the brick-wall rectangles: `R = det M − k·trace²M` |
| Farnebäck optical flow | Dense displacement field between the reference and the frame seen through glass |
| RMS metric | Mean-square displacement; local defects covering < 5 % of the frame are excluded |

**Separation principle:** geometric distortion changes the **pattern** of the screen; permitted optical phenomena change only **colour and brightness**. RMS responds to the first and ignores the second.

---

## Standards

| Standard | Product | Screen | Requirement |
|---|---|---|---|
| GOST 111-2014 | Flat glass M0, M1 (thickness < 3 mm) | Zebra | Angle of absence of distortion **≥ 45°** |
| GOST 111-2014 | Flat glass M0, M1 (thickness ≥ 3 mm) | Zebra | Angle of absence of distortion **≥ 50°** |
| GOST 111-2014 | Flat glass, grade M4 | Brick wall | Angle of absence of distortion **≥ 45°** |
| GOST 30826-2014 / GOST 24866-2014 | Laminated glass & insulating units | Brick wall | **No distortion** at angles ≤ 30° |

The **angle of absence of distortion** is the maximum viewing angle (0° to 90° between the specimen plane and the screen plane) at which no bending, breaks, blurring or ragged edges of the pattern are visible.

### Reference screens

| Screen | Geometry | Illuminance |
|---|---|---|
| Zebra | Alternating black and white stripes (25 ± 1) mm at (45 ± 1)° | ≥ 1000 lx |
| Brick wall | Outlines of 250 × 65 mm rectangles, 10 mm gap, 3 mm line | 400–500 lx |

---

## Causes and classification

| Cause | Appearance on the screen |
|---|---|
| **Wedge** — thickness non-uniformity | Linear stripe shift growing towards the specimen edge |
| **Waviness** — forming defects | Smooth periodic deviations of the raster lines |
| **Lensing** — pane deflection in an IGU | Radial displacement spot in the centre of the unit |
| **Residual stress** — temper anisotropy | Coloured "leopard spots" without any line shift |

| Phenomenon | Status | Reference |
|---|---|---|
| Brewster fringes | ✅ Permitted on insulating units | cl. 5.1.6.2 GOST 24866-2014 |
| Anisotropy | ✅ Permitted on tempered glass inside laminated glass and IGUs | cl. 5.1.1 GOST 30698-2014 |
| Newton's rings | ❌ Not permitted — unacceptable pane contact | cl. 9.21 GOST 24866-2014 |
| Local defects (bubbles, inclusions) | ⚠️ Excluded from the angle assessment | cl. 6.4 GOST 33003-2014 |

---

## Why it beats the manual method

| Criterion | Manual inspection | GlassVision AI |
|---|---|---|
| Angle measurement | Subjective, error ≈ 5° | Numerical RMS metric |
| Repeatability | Depends on eyesight and fatigue | One frame → one answer |
| Phenomena separation | By eye, risk of a false reject | Geometry versus colour |
| Documentation | No digital trace | JSON protocol + CSV + frames |
| QMS integration | Practically impossible | Open format, API |
| Deployment cost | Minimal, but labour-intensive | A camera and an ordinary PC |

Industrial float-line inspectors (ISRA VISION, Dr. Schenk) detect local surface defects but do **not** measure the angle to GOST 33003 and do not check finished insulating units. This project fills exactly that gap — incoming and acceptance inspection at small and medium plants.

---

## Repository layout

```
glassvision-ai/
├── index.html            # web prototype: overview, video analysis, standards
├── style.css
├── script.js             # streaming analysis, export, model API client
├── infer_video.py        # rotation record -> protocol (OpenCV core)
├── train_detector.py     # YOLOv8n training (optional server module)
├── train_angle.py        # ResNet-50 viewing-angle regressor (optional)
├── requirements.txt
├── .gitignore
├── LICENSE
└── docs/
    └── project_report.md # full write-up
```

---

## Quick start

### Web prototype

```bash
# any static server will do
python -m http.server 8000
# -> http://localhost:8000
```

No dependencies and no trained weights are required: the analysis runs locally in the browser with the geometric method. The **Synthetic record** button generates a rotation sequence with known specimen parameters, so the whole pipeline can be completed end to end immediately.

### Python prototype

```bash
pip install -r requirements.txt

# Geometry only — no weights required, perpendicular -> tilt -> perpendicular
python infer_video.py --video data/sweep.mp4 --rotation return --theta-min 15 \
    --product m0thin --no-display --out runs/infer

# Linear sweep
python infer_video.py --video data/sweep.mp4 --rotation sweep \
    --theta-start 90 --theta-end 20 --product m4

# Per-frame angles from the rotary encoder
python infer_video.py --video data/sweep.mp4 --angles-csv data/encoder.csv --product triplex

# Hybrid: geometry + neural layer (requires trained weights)
python infer_video.py --video data/sweep.mp4 --mode hybrid \
    --detector runs/detector/weights/best.pt \
    --angle-weights runs/angle/angle_model_best.pth
```

Output: `protocol.json` (test protocol) and `frames.csv` (per-frame RMS values).

### Training the optional modules

```bash
python train_detector.py --data dataset/data.yaml --epochs 50 --batch 8
python train_angle.py --train-csv crops_train.csv --val-csv crops_val.csv --epochs 30
```

---

## Rotation profile

The record is split over a **36,000-frame grid**, rotation follows:

```
perpendicular to camera (90°)  ->  maximum tilt theta_min  ->  perpendicular to camera (90°)
```

The reference is the first perpendicular frame. Returning to perpendicular at the end is a **repeatability check**: the metric must come back to zero, and the difference between the forward and return stroke at the same angle shows measurement stability.

Frames are processed as a stream and never accumulated in memory: only scalar series are kept, and the 36,000-row table is virtualised, so the page layout never stretches.

---

## Project assumptions

Values **not set by the standard**, to be calibrated against reference specimens:

| Parameter | Value | Comment |
|---|---|---|
| Visibility threshold τ | 2.0 px of the reference raster (≈ 2.8 mm) | Converts RMS into a binary "visible / not visible" |
| Reference raster | 0.72 px/mm (720 px across a 1000 mm screen) | Makes the threshold transferable between cameras |
| Local-defect limit | < 5 % of the frame area | cl. 6.4 requires ignoring local defects but sets no number |

Rescaling for a different camera: `RMS_mm = RMS_px / k`, where `k = W_px / 1000 mm`; `τ_px = τ_mm · k`.

The browser implementation uses **block matching** with sub-pixel refinement — a simplified analogue of dense flow. The Python prototype performs the same step with `cv2.calcOpticalFlowFarneback`.

---

## Validation

**Done**
- model experiment on synthetic records with known specimen parameters — checks the whole chain "image → displacement field → metric → angle";
- control pass on a finer raster (320×200) to estimate metric divergence;
- repeatability check via the return to the perpendicular position.

**Planned**
- physical rig: holder with a limb and an encoder, illuminance calibration (1000 / 400–500 lx);
- calibration of τ against reference specimens;
- **blind comparison** with an operator's visual assessment on a series of real specimens;
- uncertainty evaluation and certification of the measurement procedure.

Prototype acceptance targets (plan): angle MAE ≤ 2° on model data, repeatability σ ≤ 1°, divergence from the operator ≤ 5° — at the level of the manual method's own error.

> Training metrics of YOLOv8n and ResNet-50 on a project-specific dataset **have not been obtained yet** and are not pre-filled anywhere in the interface. COCO / ImageNet figures of the base models are not project results.

---

## Architecture

**The core is classical computer vision (Python + OpenCV).** It produces an interpretable value that can be presented in a test protocol and works standalone.

**The neural module is an optional add-on** attached through an API:

| Module | Role |
|---|---|
| YOLOv8n (~3.2 M parameters) | Fast localisation of distortion zones and local defects |
| ResNet-50 + sin θ / cos θ head | Viewing-angle estimate without an encoder — archive or hand-held footage |

On a rig the angle is known from the holder, so the angle of absence of distortion is derived from the **RMS metric**, not predicted by a network. The regressor is used where the angle is absent from the metadata and is validated against the encoder.

API contract:

```
GET  /health          -> {status, models:{detector, regressor}}
POST /api/v1/analyze  -> multipart: file, rotation_profile, theta_min, frames,
                                  product, tau, mask_local_defects, screen
                      <- {theta_star, found, frames:[{theta, rms, blocks, excluded}], model}
```

If the server is unavailable the analysis continues locally.

---

## Roadmap

- [x] Web prototype: method description, standards, streaming record analysis
- [x] Geometric core: displacement field, RMS, defect mask, angle search
- [x] Model validation and control pass
- [x] JSON / CSV protocol export
- [ ] Physical rig with an encoder and illuminance calibration
- [ ] Dataset annotation and training of the optional modules
- [ ] Blind comparison with an operator on real specimens
- [ ] Newton's-rings detector on real images
- [ ] QMS integration, batch passport
- [ ] Certification of the measurement procedure

---

## Limitations

- Model simulation **is not a test of glass**.
- τ and the 5 % limit are not certified; without calibration the verdict has no metrological force.
- Aperture problem: displacement along a uniform structure is locally undefined — handled by texture-based block selection and Hough features.
- Search saturation: very large displacements fall outside the search window; such frames are flagged and excluded from interpolation.
- Distortion in **reflected** light is not covered by this version.

---

## References

1. GOST 33003-2014. Glass and glass products. Methods for determination of optical distortion.
2. GOST 111-2014. Clear flat glass. Specifications.
3. GOST 30826-2014. Laminated glass. Specifications.
4. GOST 24866-2014. Insulating glass units. Specifications.
5. GOST 30698-2014. Tempered glass. Specifications.
6. Farnebäck G. Two-Frame Motion Estimation Based on Polynomial Expansion. SCIA, LNCS 2749, 2003.
7. Harris C., Stephens M. A Combined Corner and Edge Detector. Alvey Vision Conference, 1988.
8. Shi J., Tomasi C. Good Features to Track. IEEE CVPR, 1994.
9. Hough P.V.C. Method and means for recognizing complex patterns. US Patent 3,069,654, 1962.
10. OpenCV Documentation — Feature Detection, Video Analysis, Camera Calibration.

---

## Author

**Yuri Chesnokov** · Grade 10 SF · individual research project  
Topic: *Automated assessment of optical distortion in glass and insulating glass units using computer vision*

## License

MIT — see [LICENSE](LICENSE).
