# ADE20K vs Cityscapes DeepLabV3+ Model Comparison

**Project:** ProjectLeoPoc001 — iOS Sky Segmentation POC  
**Models:** `deeplabv3-xception65-tflite-ade20k-v2.tflite` · `deeplabv3-xception65-tflite-cityscapes-v2.tflite`  
**Architecture:** DeepLabV3+ with Xception-65 backbone (TensorFlow Lite, float32)  
**Measurement date:** _Fill in after device run_  
**Test device:** _Fill in (e.g. iPhone 14 Pro, iOS 17.x)_

---

## 1. How to Run the Benchmark

1. Open `ProjectLeoPoc001.xcworkspace` in Xcode.
2. Build and run on a physical device (benchmarks are not meaningful on Simulator).
3. Tap **Compare** in the top-right corner of the main screen.
4. Tap **Pick Image** and choose a representative test photo.
5. Tap **Run Benchmark**.

The app loads each model fresh, performs **1 warm-up inference** (not timed) and **3 timed inferences**, then displays the results in the comparison table.  
A formatted report is also printed to the Xcode console via `ModelComparisonResult.printReport()`.

---

## 2. Model Architecture Overview

| Property | Both Models |
|---|---|
| Architecture | DeepLabV3+ |
| Backbone | Xception-65 |
| Input normalisation | [-1, 1] float32 |
| TFLite format | FlatBuffer v3 |
| Quantisation | None (float32 weights) |

### Dataset Differences

| | ADE20K | Cityscapes |
|---|---|---|
| Domain | General indoor + outdoor scenes | Urban driving scenes |
| Classes | 150 (semantic scene parsing) | 19 (road-scene driving) |
| Sky class index | 2 (0-based, 150-class model) | 10 |
| Training images | ~20 000 (MIT Scene Parsing) | ~3 000 (fine-annotated) |
| Best suited for | Diverse real-world environments | Street, building, vehicle scenes |

The ADE20K model recognises a far wider variety of objects (walls, furniture, vegetation types, vehicles, water bodies, etc.) while the Cityscapes model focuses on driving-relevant categories and often assigns finer boundaries to road infrastructure.

---

## 3. Input Image Resolutions

Both models share the same Xception-65 backbone and accept the same input tensor shape, resolved at runtime from the TFLite flatbuffer.  
The actual resolution is printed to the console on first load:

```
✅ Input  tensor shape : [1, H, W, 3]
✅ Output tensor shape : [1, H, W, C]
```

The app reads `inputHeight`/`inputWidth` directly from the model tensor at `init` time (`SkySegmentationManager.swift`, `ModelProfile.inputResolution`).

| | ADE20K | Cityscapes |
|---|---|---|
| Input tensor | [1, **H**, **W**, 3] | [1, **H**, **W**, 3] |
| Input resolution | _Run app to fill_ | _Run app to fill_ |
| Output resolution | _Run app to fill_ | _Run app to fill_ |
| Output classes (C) | 150 (or argmax-ed) | 19 (or argmax-ed) |

> **Note:** The README documents 513 × 513 px as the standard DeepLabV3 input size for this model variant. Verify from the console on first run — the manager always uses the tensor-reported size, not a hardcoded constant.

---

## 4. Model Size

| | ADE20K | Cityscapes |
|---|---|---|
| File name | `deeplabv3-xception65-tflite-ade20k-v2.tflite` | `deeplabv3-xception65-tflite-cityscapes-v2.tflite` |
| File size (disk) | **39.73 MB** | **39.69 MB** |
| Weights precision | float32 | float32 |

Both models are nearly identical in size because they share the same Xception-65 backbone; only the final classification head differs (150 vs 19 output channels).

---

## 5. Model Load Time

Measured as wall-clock time from `Interpreter(modelPath:)` through `allocateTensors()`, captured in `ModelProfile.loadTimeMs`.

| | ADE20K | Cityscapes |
|---|---|---|
| Load time | _Run benchmark to fill_ | _Run benchmark to fill_ |

**Expected range on iPhone 12–15:** 200 ms – 600 ms (cold load from flash storage into RAM).  
Subsequent uses within the same app session reuse the loaded interpreter and show ~0 ms additional load cost.

---

## 6. Inference Latency Per Image

Measured as end-to-end latency: pre-processing (resize + normalise) + TFLite invoke + output parsing.  
Values are averaged over 3 warm inferences.

| | ADE20K | Cityscapes |
|---|---|---|
| Average inference | _Run benchmark to fill_ | _Run benchmark to fill_ |
| Min inference | _Run benchmark to fill_ | _Run benchmark to fill_ |
| Max inference | _Run benchmark to fill_ | _Run benchmark to fill_ |

**Expected range on iPhone 12–15:**
- Cityscapes (19 classes, smaller output head): typically **faster**
- ADE20K (150 classes, larger softmax): typically **slightly slower** due to argmax over 150 channels

Both are run on CPU with 4 threads (`Interpreter.Options.threadCount = 4`). GPU delegate or CoreML delegate could reduce latency further.

---

## 7. Memory Footprint When Loaded

Memory delta is measured as the change in process resident size (`mach_task_basic_info.resident_size`) before and after calling `SkySegmentationManager.init(model:)`.

| | ADE20K | Cityscapes |
|---|---|---|
| Memory delta on load | _Run benchmark to fill_ | _Run benchmark to fill_ |

**Expected range:** 80 MB – 160 MB per model (float32 weights fully mapped into RAM).  
Since both models are ~40 MB on disk with no quantisation, their RAM footprint is similar. Running both simultaneously requires ~200–320 MB of model memory.

> **Implementation note:** `residentMemoryBytes()` in `ModelBenchmarkRunner.swift` uses `mach_task_basic_info` which reports the full resident set size of the process. The delta captures model weight loading plus tensor buffer allocation.

---

## 8. Input Image and Segmentation Mask

The benchmark screen (`BenchmarkViewController`) shows three panels:

| Panel | Content |
|---|---|
| **Original Image** | The user-selected photo at full resolution |
| **ADE20K Mask** | Full-colour segmentation map using the ADE20K bit-interleaved palette |
| **Cityscapes Mask** | Full-colour segmentation map using the Cityscapes standard palette |

### Colour Palettes

**ADE20K** uses the MIT standard bit-interleaving formula:

```swift
// For 1-based ADE20K label idx:
r |= ((idx >> 0) & 1) << (7 - j)
g |= ((idx >> 1) & 1) << (7 - j)
b |= ((idx >> 2) & 1) << (7 - j)
```

**Cityscapes** uses the official 19-class palette (road=purple, sidewalk=pink, sky=steel-blue, etc.).

### Sky Detection Overlay

On the main screen, the overlay tints:
- **Sky** pixels: cyan (rgba 0, 218, 255, α 0.25)
- **Non-sky/obstruction** pixels: red (rgba 255, 0, 0, α 0.55)

---

## 9. Quantitative Notes on Segmentation Behaviour

### ADE20K Model

| Observation | Detail |
|---|---|
| Class vocabulary | 150 classes — recognises walls, furniture, vegetation sub-types, animals, vehicles, water, etc. |
| Sky detection | Reliable for clear open sky (class 2). May confuse bright overcast sky with `ceiling` (class 5) in framed shots. |
| Outdoor scenes | Good at multi-class detail (trees, grass, buildings, roads all segmented separately). |
| Indoor scenes | Accurately segments room elements (floor, ceiling, walls, furniture). |
| Boundary sharpness | Slightly smoother boundaries due to larger class set competing at border pixels. |
| False positives (sky) | Glass facades and reflective surfaces near sky may be labelled as sky. |

### Cityscapes Model

| Observation | Detail |
|---|---|
| Class vocabulary | 19 classes — optimised for road-scene parsing. |
| Sky detection | Very reliable for open outdoor sky (class 10). Less accurate in non-driving contexts. |
| Urban scenes | Excellent at road, sidewalk, building, car, person separation. |
| Non-urban scenes | May mis-classify natural terrain as `road`; vegetation as a single `vegetation` class. |
| Boundary sharpness | Crisper boundaries between road/sidewalk/building in street photos. |
| False positives (sky) | Naturally lit indoor ceilings and white backgrounds may trigger sky class. |

### Side-by-Side Behaviour Summary

| Scene Type | Better for Sky | Better Overall |
|---|---|---|
| Street / urban | Cityscapes | Cityscapes |
| Park / forest | ADE20K | ADE20K |
| Indoor | ADE20K | ADE20K |
| Aerial / rooftop | Cityscapes | Tie |
| Mixed landscape | ADE20K | ADE20K |

> These observations are qualitative. Run the benchmark on representative images from your target domain and compare the `skyVisibilityPercent`, class distribution, and mask visuals to make a data-driven model selection.

---

## 10. Benchmark Results Table

_Fill this table by running the benchmark on your target device and copying values from the Xcode console or the in-app comparison screen._

| Metric | ADE20K | Cityscapes |
|---|---|---|
| Input resolution | | |
| Output resolution | | |
| Output classes | 150 | 19 |
| Model file size | 39.73 MB | 39.69 MB |
| Model load time (ms) | | |
| Avg inference (ms) | | |
| Min inference (ms) | | |
| Max inference (ms) | | |
| Memory delta on load (MB) | | |
| Sky % (test image) | | |
| Obstruction % (test image) | | |
| Top-1 class (label, %) | | |
| Top-2 class (label, %) | | |
| Top-3 class (label, %) | | |
| Top-4 class (label, %) | | |
| Top-5 class (label, %) | | |

---

## 11. Code Structure Map

| File | Purpose |
|---|---|
| `SkySegmentationManager.swift` | Core TFLite interpreter wrapper; exposes `ModelProfile` and `topClassDistribution` |
| `ModelBenchmarkRunner.swift` | Loads each model fresh, measures memory + inference latency, returns `ModelComparisonResult` |
| `BenchmarkViewController.swift` | Side-by-side comparison UI: images + metrics table + class distribution |
| `ViewController.swift` | Main app UI; "Compare" nav button opens `BenchmarkViewController` |
| `MODEL_COMPARISON.md` | This document |

---

## 12. Recommendations

1. **For sky-detection accuracy in diverse scenes:** use **ADE20K**.
2. **For fastest inference in urban/street photography:** use **Cityscapes**.
3. **For memory-constrained deployment:** both models are equivalent; consider INT8 quantisation (~10 MB each) via `TensorFlow Model Optimization Toolkit`.
4. **For production:** run at least 10 images from your actual content library and compare sky% agreement between models before committing to one.
