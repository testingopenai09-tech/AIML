# Benchmark Formulas — Platform-Agnostic Reference

Reference for all calculations used in the segmentation model benchmark.  
Pseudocode is intentionally language-neutral.  
iOS source: `ModelBenchmarkRunner.swift`, `SkySegmentation001-iOSPOC_Core_SkySegmentationManager.swift`

---

## 1. Model File Size (MB)

```
fileSizeMB = fileSizeBytes / 1_048_576
```

- `fileSizeBytes` — size of the `.tflite` file on disk (bytes)
- `1_048_576` = 2²⁰ = 1024 × 1024

---

## 2. Model Load Time (ms)

```
loadTimeMs = (timestampAfterAllocateTensors - timestampBeforeInterpreterInit) * 1000
```

- Measure wall-clock time from the moment interpreter construction starts  
  to the moment `allocateTensors()` returns.
- Multiply by 1000 to convert seconds → milliseconds.

---

## 3. Memory Footprint on Load

### 3a. Memory delta (bytes)

```
memoryDeltaBytes = residentMemoryAfterLoad - residentMemoryBeforeLoad
```

- Snapshot the process resident set size **before** constructing the interpreter.
- Snapshot again **after** `allocateTensors()` completes.
- Subtract to isolate the memory cost of loading one model.

| Platform | API to read resident memory |
|---|---|
| iOS | `mach_task_basic_info.resident_size` via `task_info()` |
| Android | `/proc/self/status` → `VmRSS` field (kB) |

### 3b. Memory delta (MB)

```
memoryDeltaMB = memoryDeltaBytes / 1_048_576
```

---

## 4. Inference Latency per Image

Run **warmupRuns** inferences first (results discarded), then **measureRuns** timed inferences.

```
times = []
for i in 0 ..< measureRuns:
    t0 = currentTimeMs()
    result = model.runInference(image)
    times.append(currentTimeMs() - t0)
```

### 4a. Average inference (ms)

```
averageInferenceMs = sum(times) / count(times)
```

### 4b. Minimum inference (ms)

```
minInferenceMs = min(times)
```

### 4c. Maximum inference (ms)

```
maxInferenceMs = max(times)
```

---

## 5. Input Image Preprocessing

Scale the source image to the model's required input size, then normalise each channel to `[-1, 1]`.

### 5a. Resize

```
resizedPixels = bilinearResize(sourceImage, targetWidth, targetHeight)
```

- `targetWidth`  = model input tensor dimension W  (e.g. 513 or 1025)
- `targetHeight` = model input tensor dimension H  (e.g. 513 or 1025)

### 5b. Pixel normalisation (per channel, per pixel)

```
floatValue = (uint8Value / 127.5) - 1.0
```

- `uint8Value` ∈ [0, 255] for R, G, or B channel
- `floatValue` ∈ [-1.0, 1.0]
- Applied identically to R, G, B channels; alpha is discarded.
- Output tensor layout: `[1, H, W, 3]` (batch=1, float32)

---

## 6. Segmentation Output Parsing

### 6a. Logits output  `[1, H, W, C]`  → argmax class map

For each pixel position `p` in the flattened `H×W` grid:

```
base = p * numClasses
maxVal = outputBuffer[base]
maxIdx = 0

for c in 1 ..< numClasses:
    val = outputBuffer[base + c]
    if val > maxVal:
        maxVal = val
        maxIdx = c

classMap[p] = maxIdx
```

### 6b. Already-argmaxed output  `[1, H, W]`

When the model outputs a single integer class index per pixel (int32 or int64):

```
classMap = outputBuffer[0 ..< H*W]   // direct copy / cast to int32
```

---

## 7. Sky Pixel Percentage

```
skyPixelCount = count(pixel in classMap where pixel == skyClassIndex)
totalPixels   = H * W
skyPercent    = (skyPixelCount / totalPixels) * 100.0
```

### Sky class indices per model

| Model | Sky class index | Notes |
|---|---|---|
| Cityscapes (19 classes) | **10** | Fixed |
| ADE20K 150-class (0-indexed) | **2** | ADE20K label 3 − offset 1 |
| ADE20K 151-class (1-indexed, bg=0) | **3** | ADE20K label 3, no offset |

---

## 8. Obstruction Percentage

```
obstructionPercent = 100.0 - skyPercent
```

Equivalently:

```
obstructionPercent = ((totalPixels - skyPixelCount) / totalPixels) * 100.0
```

---

## 9. Class Pixel Distribution (Top-N)

```
frequency = {}
for pixel in classMap:
    frequency[pixel] += 1

sortedClasses = sort(frequency.entries(), by: value descending)

for (classIndex, count) in sortedClasses[0 ..< N]:
    percent = (count / totalPixels) * 100.0
    emit(classIndex, humanReadableLabel(classIndex), percent)
```

---

## 10. Colour Palette Formulas

### 10a. ADE20K — MIT bit-interleaving palette

Converts a **1-based ADE20K label** to an RGB colour.

```
// labelIndex is 1-based (e.g. sky = 3)
// For a 0-indexed 150-class model: labelIndex = modelClassIndex + 1
// For a 1-indexed 151-class model: labelIndex = modelClassIndex

r = 0, g = 0, b = 0
idx = labelIndex          // must be >= 1

for j in 0 ..< 8:
    r = r | (((idx >> 0) & 1) << (7 - j))
    g = g | (((idx >> 1) & 1) << (7 - j))
    b = b | (((idx >> 2) & 1) << (7 - j))
    idx = idx >> 3

colour = RGB(r, g, b)     // each channel ∈ [0, 255]
```

Special case: `labelIndex == 0` (background) → black `RGB(0, 0, 0)`

### 10b. Cityscapes — 19-class fixed palette

| Index | Class | R | G | B |
|---|---|---|---|---|
| 0 | road | 128 | 64 | 128 |
| 1 | sidewalk | 244 | 35 | 232 |
| 2 | building | 70 | 70 | 70 |
| 3 | wall | 102 | 102 | 156 |
| 4 | fence | 190 | 153 | 153 |
| 5 | pole | 153 | 153 | 153 |
| 6 | traffic light | 250 | 170 | 30 |
| 7 | traffic sign | 220 | 220 | 0 |
| 8 | vegetation | 107 | 142 | 35 |
| 9 | terrain | 152 | 251 | 152 |
| **10** | **sky** | **70** | **130** | **180** |
| 11 | person | 220 | 20 | 60 |
| 12 | rider | 255 | 0 | 0 |
| 13 | car | 0 | 0 | 142 |
| 14 | truck | 0 | 0 | 70 |
| 15 | bus | 0 | 60 | 100 |
| 16 | train | 0 | 80 | 100 |
| 17 | motorcycle | 0 | 0 | 230 |
| 18 | bicycle | 119 | 11 | 32 |

---

## 11. Sky / Obstruction Overlay Composite

Blend a colour overlay onto the original image at output resolution.

```
// For each pixel p in the output class map:
if classMap[p] == skyClassIndex:
    overlayR, overlayG, overlayB = 0,   217, 255    // cyan   α=0.25  (64/255)
    overlayA = 64
else:
    overlayR, overlayG, overlayB = 255,   0,   0    // red    α=0.55  (140/255)
    overlayA = 140

// Alpha-composite overlay over source pixel (src already in output grid coords):
outR = srcR * (255 - overlayA) / 255  +  overlayR * overlayA / 255
outG = srcG * (255 - overlayA) / 255  +  overlayG * overlayA / 255
outB = srcB * (255 - overlayA) / 255  +  overlayB * overlayA / 255
```

---

## 12. Summary of Constants

| Constant | Value | Description |
|---|---|---|
| `BYTES_PER_MB` | `1_048_576` | Used in file-size and memory-delta conversions |
| `MS_PER_SECOND` | `1_000` | Used in load-time and inference-time conversions |
| `PIXEL_NORM_SCALE` | `127.5` | Divides uint8 before normalisation |
| `PIXEL_NORM_OFFSET` | `1.0` | Subtracted after division; result ∈ [-1, 1] |
| `SKY_CLASS_CITYSCAPES` | `10` | Cityscapes sky class index |
| `SKY_CLASS_ADE20K_150` | `2` | ADE20K 150-class (0-indexed) sky class index |
| `SKY_CLASS_ADE20K_151` | `3` | ADE20K 151-class (1-indexed) sky class index |
| Overlay sky RGBA | `(0, 217, 255, 64)` | Cyan, α≈0.25 |
| Overlay obstruction RGBA | `(255, 0, 0, 140)` | Red, α≈0.55 |
