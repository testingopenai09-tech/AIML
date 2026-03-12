# SkySegmentation001-iOSPOC

On-device **sky segmentation iOS app** using TensorFlow Lite DeepLabV3 (Cityscapes).

Detects sky vs obstructions, returning:
- 🌤 **Sky Visibility %**
- 🔴 **Obstruction %**
- Masked output image (🔴 red = obstructions · 🩵 cyan = sky)

---

## Requirements
- Xcode 14+, iOS 15+, Swift 5.7+

## Setup

### 1. Clone
```bash
git clone https://github.com/PrasadNesargi/SkySegmentation001-iOSPOC.git
```

### 2. Add TFLite Model ⚠️
1. Download from [Kaggle DeepLabV3 Cityscapes](https://www.kaggle.com/models/spsayakpaul/deeplabv3-xception65/tfLite/cityscapes)
2. Rename → `deeplabv3_cityscapes.tflite`
3. Drag into Xcode project → check **Add to target**

### 3. Resolve SPM
**File → Packages → Resolve Package Versions**

### 4. Build & Run
Select iOS 15+ device/simulator → `Cmd+R`

---

## How It Works
- Input image resized to 513×513, normalized to [-1, 1]
- DeepLabV3 outputs a segmentation map (513×513) — each pixel = Cityscapes class index 0–18
- **Sky = class index 10**
- Sky % and obstruction % calculated from pixel counts
- Red/cyan overlay composited onto original image