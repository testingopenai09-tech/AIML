import UIKit
import TensorFlowLite

// MARK: - Segmentation Model
enum SegmentationModel: String, CaseIterable {
    case cityscapes = "deeplabv3-xception65-tflite-cityscapes-v2"
    case ade20k     = "deeplabv3-xception65-tflite-ade20k-v2"

    var displayName: String {
        switch self {
        case .cityscapes: return "Cityscapes"
        case .ade20k:     return "ADE20K"
        }
    }
}

// MARK: - Result Model
struct SkySegmentationResult {
    let originalImage: UIImage
    let maskedImage: UIImage
    let skyVisibilityPercent: Float
    let obstructionPercent: Float
    let segmentationMask: UIImage
    let inferenceTimeMs: Double
    /// Top-N class distribution (label, raw class index, % of pixels).
    let classDistribution: [(label: String, classIndex: Int32, percent: Float)]
}

// MARK: - Model Profile
/// Static facts about a loaded TFLite model — captured once at init time.
struct ModelProfile {
    let modelName: String
    let displayName: String
    let inputWidth: Int
    let inputHeight: Int
    let outputWidth: Int
    let outputHeight: Int
    /// Number of segmentation classes in the output tensor (0 = already argmax-ed).
    let outputClasses: Int
    /// Size of the .tflite file on disk, in bytes.
    let fileSizeBytes: Int64
    /// Wall-clock time from `Interpreter(modelPath:)` to `allocateTensors()` completing, in ms.
    let loadTimeMs: Double

    var inputResolution: String   { "\(inputWidth) × \(inputHeight) px" }
    var outputResolution: String  { "\(outputWidth) × \(outputHeight) px" }
    var fileSizeMB: String        { String(format: "%.2f MB", Double(fileSizeBytes) / 1_048_576) }
    var loadTimeFormatted: String { String(format: "%.1f ms", loadTimeMs) }
}

// MARK: - Cityscapes Class Labels (19 classes)
enum CityscapesClass: Int, CaseIterable {
    case road = 0, sidewalk, building, wall, fence, pole
    case trafficLight, trafficSign, vegetation, terrain
    case sky        // Index 10
    case person, rider, car, truck, bus, train, motorcycle, bicycle

    var description: String { String(describing: self) }
}

// MARK: - ADE20K Class Labels (150 classes, 0-indexed as output by the TFLite model)
enum ADE20KClass: Int, CaseIterable {
    // 0-9
    case wall = 0, building, sky, floor, tree
    case ceiling, road, bed, windowpane, grass
    // 10-19
    case cabinet, sidewalk, person, earth, door
    case table, mountain, plant, curtain, chair
    // 20-29
    case car, water, painting, sofa, shelf
    case house, sea, mirror, rug, field
    // 30-39
    case armchair, seat, fence, desk, rock
    case wardrobe, lamp, bathtub, railing, cushion
    // 40-49
    case base, box, column, signboard, chestOfDrawers
    case counter, sand, sink, skyscraper, fireplace
    // 50-59
    case refrigerator, grandstand, path, stairs, runway
    case displayCase, poolTable, pillow, screenDoor, stairway
    // 60-69
    case river, bridge, bookcase, blind, coffeeTable
    case toilet, flower, book, hill, bench
    // 70-79
    case countertop, stove, palmTree, kitchenIsland, computer
    case swivelChair, boat, bar, arcadeMachine, hovel
    // 80-89
    case bus, towel, lightSource, truck, tower
    case chandelier, awning, streetlight, booth, tv
    // 90-99
    case airplane, dirtTrack, apparel, pole, land
    case bannister, escalator, ottoman, bottle, buffet
    // 100-109
    case poster, stage, van, ship, fountain
    case conveyerBelt, canopy, washer, plaything, swimmingPool
    // 110-119
    case stool, barrel, basket, waterfall, tent
    case bag, minibike, cradle, oven, ball
    // 120-129
    case food, step, tank, tradeName, microwave
    case pot, animal, bicycle, lake, dishwasher
    // 130-139
    case screen, blanket, sculpture, hood, sconce
    case vase, trafficLight, tray, ashcan, fan
    // 140-149
    case pier, crtScreen, plate, monitor, bulletinBoard
    case shower, radiator, glass, clock, flag

    var description: String { String(describing: self) }
}

// MARK: - Sky Segmentation Manager
final class SkySegmentationManager {

    // MARK: - Configuration
    // Pre-computed RGBA byte values for the overlays — safe to access from any
    // thread without going through UIColor, which requires the UIKit main-thread
    // trait environment and can deadlock when called from a background queue.
    //   obstructionOverlay: UIColor(red:1.0, green:0.0, blue:0.0, alpha:0.55)
    //   skyOverlay:         UIColor(red:0.0, green:0.85, blue:1.0, alpha:0.25)
    private static let obstructionR: UInt8 = 255, obstructionG: UInt8 = 0,
                       obstructionB: UInt8 = 0,   obstructionA: UInt8 = 140   // 0.55×255
    private static let skyR: UInt8 = 0,   skyG: UInt8 = 217,
                       skyB: UInt8 = 255, skyA: UInt8 = 64                    // 0.25×255
    // Keep UIColor versions only for callers that need them for UI rendering on main thread.
    static let obstructionOverlayColor = UIColor(red: 1.0, green: 0.0,  blue: 0.0,  alpha: 0.55)
    static let skyOverlayColor         = UIColor(red: 0.0, green: 0.85, blue: 1.0,  alpha: 0.25)

    // MARK: - Model Profile (public read-only)
    private(set) var modelProfile: ModelProfile!

    // MARK: - Private — resolved at init time from the actual model tensors
    private let activeModel: SegmentationModel
    private var interpreter: Interpreter
    private var inputWidth: Int    = 0
    private var inputHeight: Int   = 0
    private var outputWidth: Int   = 0
    private var outputHeight: Int  = 0
    private var outputClasses: Int = 0
    private var outputDataType: Tensor.DataType = .float32
    /// Sky class index resolved from the actual model output shape at init time.
    private var resolvedSkyClassIndex: Int32 = 0
    /// Offset added to a 0-based model class index to obtain the 1-based ADE20K label
    /// used by the standard bit-interleaving colour palette.
    /// = 1  when model is 0-indexed (150 classes, no background)
    /// = 0  when model keeps original 1-based ADE20K labels (151 classes, 0 = background)
    private var ade20kLabelOffset: Int32 = 1

    // MARK: - Init
    init(model: SegmentationModel = .cityscapes) throws {
        let loadStart = Date()
        self.activeModel = model
        guard let modelPath = Bundle.main.path(forResource: model.rawValue, ofType: "tflite") else {
            throw SkySegError.modelNotFound(model.rawValue)
        }
        var options = Interpreter.Options()
        options.threadCount = 4
        interpreter = try Interpreter(modelPath: modelPath, options: options)
        try interpreter.allocateTensors()

        // ── Read ACTUAL tensor shapes from the model at runtime ──────────────
        let inputTensor  = try interpreter.input(at: 0)
        let outputTensor = try interpreter.output(at: 0)

        let inDims  = inputTensor.shape.dimensions   // e.g. [1, 1025, 2049, 3]
        let outDims = outputTensor.shape.dimensions  // e.g. [1, 1025, 2049, 19]

        print("✅ Input  tensor shape : \(inDims)")
        print("✅ Output tensor shape : \(outDims)")
        print("✅ Output tensor dtype : \(outputTensor.dataType)")

        // Store input size for use in preprocessing
        if inDims.count >= 3 {
            inputHeight = inDims[1]
            inputWidth  = inDims[2]
        }

        // outDims = [batch, height, width, classes]  — or [batch, height, width] for argmax models
        guard outDims.count >= 3 else {
            throw SkySegError.unexpectedOutputShape(outDims)
        }

        outputDataType = outputTensor.dataType

        if outDims.count == 4 {
            // [1, H, W, C] — logits per class
            outputHeight  = outDims[1]
            outputWidth   = outDims[2]
            outputClasses = outDims[3]
        } else {
            // [1, H, W] — already argmax-ed (e.g. int64/int32 output)
            outputHeight  = outDims[1]
            outputWidth   = outDims[2]
            outputClasses = 0   // 0 = already argmaxed
        }

        print("✅ Resolved output grid : \(outputWidth) × \(outputHeight), classes: \(outputClasses)")

        // ── Resolve sky class index and ADE20K colour offset from actual output shape ──
        switch model {
        case .cityscapes:
            resolvedSkyClassIndex = 10   // Cityscapes: always class 10 (19-class output)
            ade20kLabelOffset     = 1    // unused for Cityscapes
        case .ade20k:
            if outputClasses == 151 {
                // Model keeps original 1-based ADE20K labels; class 0 = background
                // sky = ADE20K label 3 (1-based) → output index 3
                resolvedSkyClassIndex = 3
                ade20kLabelOffset     = 0   // class index IS already the ADE20K label
            } else {
                // 150-class model: 0-indexed, no background class
                // sky = ADE20K label 3 → output index 2 (label - 1)
                resolvedSkyClassIndex = 2
                ade20kLabelOffset     = 1   // add 1 to convert 0-based → 1-based ADE20K label
            }
        }
        print("✅ Sky class index resolved to: \(resolvedSkyClassIndex) (model \(model.displayName), \(outputClasses) output classes)")

        // ── Capture Model Profile ────────────────────────────────────────────
        var fileSizeBytes: Int64 = 0
        if let attrs = try? FileManager.default.attributesOfItem(atPath: modelPath),
           let size  = attrs[.size] as? Int64 {
            fileSizeBytes = size
        }
        let loadMs = Date().timeIntervalSince(loadStart) * 1_000
        modelProfile = ModelProfile(
            modelName:    model.rawValue,
            displayName:  model.displayName,
            inputWidth:   inputWidth,
            inputHeight:  inputHeight,
            outputWidth:  outputWidth,
            outputHeight: outputHeight,
            outputClasses: outputClasses,
            fileSizeBytes: fileSizeBytes,
            loadTimeMs:   loadMs
        )
        print(String(format: "✅ [%@] Loaded in %.1f ms | File: %@",
                     model.displayName, loadMs, modelProfile.fileSizeMB))
    }

    // MARK: - Main Entry
    func analyze(image: UIImage) throws -> SkySegmentationResult {
        let (inputData, _)        = try preprocessImage(image)
        let (segMap, inferenceMs) = try runInferenceAndTime(inputData: inputData)
        let (skyPct, obstructPct) = calculatePercentages(segMap: segMap)
        let maskedImage           = try generateMaskedImage(originalImage: image, segMap: segMap)
        let segColorMap           = generateColorSegmentationMap(segMap: segMap)
        let classDist             = topClassDistribution(segMap: segMap, topN: 5)

        return SkySegmentationResult(
            originalImage:       image,
            maskedImage:         maskedImage,
            skyVisibilityPercent: skyPct,
            obstructionPercent:  obstructPct,
            segmentationMask:    segColorMap,
            inferenceTimeMs:     inferenceMs,
            classDistribution:   classDist
        )
    }

    // MARK: - Class Distribution (used by BenchmarkRunner)
    /// Returns the top-N most frequent segmentation classes in `segMap` with their pixel percentages.
    func topClassDistribution(segMap: [Int32], topN: Int = 5)
        -> [(label: String, classIndex: Int32, percent: Float)] {
        let total = Float(segMap.count)
        guard total > 0 else { return [] }
        var freq = [Int32: Int]()
        for idx in segMap { freq[idx, default: 0] += 1 }
        return freq.sorted { $0.value > $1.value }
            .prefix(topN)
            .map { (classLabel(for: $0.key), $0.key, Float($0.value) / total * 100.0) }
    }

    // MARK: - Preprocessing
    private func preprocessImage(_ image: UIImage) throws -> (Data, CGSize) {
        let targetSize = CGSize(width: inputWidth, height: inputHeight)
        // Use CGImage directly — avoids UIGraphicsImageRenderer which is not
        // safe to call concurrently with UIKit main-thread operations.
        guard let cgImage = image.cgImage else {
            throw SkySegError.preprocessingFailed
        }

        let width  = Int(targetSize.width)
        let height = Int(targetSize.height)

        var rawBytes = [UInt8](repeating: 0, count: width * height * 4)
        guard let context = CGContext(
            data: &rawBytes,
            width: width, height: height,
            bitsPerComponent: 8,
            bytesPerRow: width * 4,
            space: CGColorSpaceCreateDeviceRGB(),
            bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue
        ) else { throw SkySegError.preprocessingFailed }

        // Draw the source image scaled to the model's input size in one CG pass.
        context.interpolationQuality = .high
        context.draw(cgImage, in: CGRect(x: 0, y: 0, width: width, height: height))

        // Normalize → Float32 in range [-1, 1]
        var floatData = [Float32](repeating: 0, count: width * height * 3)
        for i in 0..<(width * height) {
            let r = i * 4
            floatData[i * 3 + 0] = (Float32(rawBytes[r + 0]) / 127.5) - 1.0
            floatData[i * 3 + 1] = (Float32(rawBytes[r + 1]) / 127.5) - 1.0
            floatData[i * 3 + 2] = (Float32(rawBytes[r + 2]) / 127.5) - 1.0
        }

        return (Data(bytes: floatData,
                     count: width * height * 3 * MemoryLayout<Float32>.size),
                targetSize)
    }

    // MARK: - Inference
    private func runInferenceAndTime(inputData: Data) throws -> (segMap: [Int32], inferenceMs: Double) {
        let start = Date()
        let segMap = try runInference(inputData: inputData)
        let inferenceMs = Date().timeIntervalSince(start) * 1000
        print(String(format: "⏱ Inference time: %.1f ms", inferenceMs))
        return (segMap, inferenceMs)
    }

    private func runInference(inputData: Data) throws -> [Int32] {
        try interpreter.copy(inputData, toInputAt: 0)
        try interpreter.invoke()
        let outputTensor = try interpreter.output(at: 0)
        let segMap = parseOutputTensor(outputTensor)

        // ── Debug: print the top-5 most frequent class indices ───────────────
        var freq = [Int32: Int]()
        for idx in segMap { freq[idx, default: 0] += 1 }
        let top5 = freq.sorted { $0.value > $1.value }.prefix(5)
        let total = segMap.count
        print("📊 [\(activeModel.displayName)] Top class indices (label → pixels):")
        for (cls, count) in top5 {
            let pct = Float(count) / Float(total) * 100
            let label = classLabel(for: cls)
            print("   class \(cls) (\(label)): \(count) px (\(String(format: "%.1f", pct))%)")
        }
        print("   Sky class index = \(resolvedSkyClassIndex), sky pixels = \(freq[resolvedSkyClassIndex] ?? 0)")

        return segMap
    }

    /// Human-readable label for a class index in the active model.
    private func classLabel(for index: Int32) -> String {
        switch activeModel {
        case .cityscapes:
            return CityscapesClass(rawValue: Int(index))?.description ?? "unknown"
        case .ade20k:
            // Convert model output index to 0-based ADE20K index for enum lookup
            let enumIdx = Int(index) - Int(ade20kLabelOffset == 0 ? 1 : 0)
            return ADE20KClass(rawValue: enumIdx)?.description ?? (index == 0 && ade20kLabelOffset == 0 ? "background" : "unknown")
        }
    }

    // MARK: - Output Parsing — safe, shape-aware
    private func parseOutputTensor(_ tensor: Tensor) -> [Int32] {
        let pixelCount = outputWidth * outputHeight
        let rawData    = tensor.data

        // ── Case A: Already-argmaxed output [1, H, W] ──────────────────────
        if outputClasses == 0 {
            switch tensor.dataType {
            case .int64:
                return rawData.withUnsafeBytes { ptr -> [Int32] in
                    let buf = ptr.bindMemory(to: Int64.self)
                    // Skip batch offset — first element is batch index
                    return (0..<pixelCount).map { Int32(buf[$0]) }
                }
            case .int32:
                return rawData.withUnsafeBytes { ptr -> [Int32] in
                    Array(ptr.bindMemory(to: Int32.self).prefix(pixelCount))
                }
            default:
                return [Int32](repeating: 0, count: pixelCount)
            }
        }

        // ── Case B: Logits output [1, H, W, C] — compute argmax safely ─────
        // Total expected floats = 1 (batch) * H * W * C
        let expectedFloats = pixelCount * outputClasses
        guard tensor.dataType == .float32 else {
            // Fallback for unexpected dtype
            return rawData.withUnsafeBytes { ptr -> [Int32] in
                Array(ptr.bindMemory(to: Int32.self).prefix(pixelCount))
            }
        }

        return rawData.withUnsafeBytes { (rawPtr: UnsafeRawBufferPointer) -> [Int32] in
            let buf = rawPtr.bindMemory(to: Float32.self)

            // Safety check: ensure buffer is large enough
            guard buf.count >= expectedFloats else {
                print("⚠️ Buffer too small: got \(buf.count), expected \(expectedFloats)")
                return [Int32](repeating: 0, count: pixelCount)
            }

            var result = [Int32](repeating: 0, count: pixelCount)
            for pixel in 0..<pixelCount {
                let base   = pixel * outputClasses   // offset into [H*W*C] flat array
                var maxVal = buf[base]
                var maxIdx: Int32 = 0
                for c in 1..<outputClasses {
                    let val = buf[base + c]
                    if val > maxVal {
                        maxVal = val
                        maxIdx = Int32(c)
                    }
                }
                result[pixel] = maxIdx
            }
            return result
        }
    }

    // MARK: - Percentages
    private func calculatePercentages(segMap: [Int32]) -> (skyPct: Float, obstructPct: Float) {
        let total    = Float(segMap.count)
        guard total > 0 else { return (0, 100) }
        let skyCount = Float(segMap.filter { $0 == resolvedSkyClassIndex }.count)
        let skyPct   = (skyCount / total) * 100.0
        return (skyPct, 100.0 - skyPct)
    }

    // MARK: - Masked Image
    private func generateMaskedImage(originalImage: UIImage, segMap: [Int32]) throws -> UIImage {
        let origSize = originalImage.size
        let w = outputWidth
        let h = outputHeight

        var maskPixels = [UInt8](repeating: 0, count: w * h * 4)

        // Use pre-baked UInt8 constants — avoids UIColor.getRed on a background thread.
        let (oR, oG, oB, oA) = (SkySegmentationManager.obstructionR, SkySegmentationManager.obstructionG,
                                 SkySegmentationManager.obstructionB, SkySegmentationManager.obstructionA)
        let (sR, sG, sB, sA) = (SkySegmentationManager.skyR, SkySegmentationManager.skyG,
                                 SkySegmentationManager.skyB, SkySegmentationManager.skyA)

        for i in 0..<(w * h) {
            let p = i * 4
            if segMap[i] == resolvedSkyClassIndex {
                maskPixels[p]   = sR
                maskPixels[p+1] = sG
                maskPixels[p+2] = sB
                maskPixels[p+3] = sA
            } else {
                maskPixels[p]   = oR
                maskPixels[p+1] = oG
                maskPixels[p+2] = oB
                maskPixels[p+3] = oA
            }
        }

        guard let maskCGImage = makeCGImage(from: maskPixels, width: w, height: h) else {
            throw SkySegError.maskGenerationFailed
        }

        // Composite at MODEL output resolution (w × h), not original image resolution.
        // Using the full original resolution would allocate a huge bitmap on every inference
        // call (e.g. ~47 MB for a 12 MP photo × 4 runs = ~188 MB pressure), causing a hang.
        // The result is displayed in a scaleAspectFit image view, so output resolution is fine.
        var compositePixels = [UInt8](repeating: 0, count: w * h * 4)
        guard let ctx = CGContext(
            data: &compositePixels,
            width: w, height: h,
            bitsPerComponent: 8,
            bytesPerRow: w * 4,
            space: CGColorSpaceCreateDeviceRGB(),
            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
        ) else { throw SkySegError.maskGenerationFailed }

        if let origCG = originalImage.cgImage {
            ctx.interpolationQuality = .medium
            ctx.draw(origCG, in: CGRect(x: 0, y: 0, width: w, height: h))
        }
        ctx.draw(maskCGImage, in: CGRect(x: 0, y: 0, width: w, height: h))

        guard let compositeCG = ctx.makeImage() else { throw SkySegError.maskGenerationFailed }
        return UIImage(cgImage: compositeCG)
    }

    // MARK: - Full Color Segmentation Map (debug)
    private func generateColorSegmentationMap(segMap: [Int32]) -> UIImage {
        let w = outputWidth
        let h = outputHeight
        var pixels = [UInt8](repeating: 255, count: w * h * 4)
        for i in 0..<(w * h) {
            let c: (r: UInt8, g: UInt8, b: UInt8)
            switch activeModel {
            case .cityscapes: c = cityscapesColor(for: segMap[i])
            case .ade20k:     c = ade20kColor(for: segMap[i])
            }
            pixels[i*4+0] = c.r
            pixels[i*4+1] = c.g
            pixels[i*4+2] = c.b
            pixels[i*4+3] = 255
        }
        return UIImage(cgImage: makeCGImage(from: pixels, width: w, height: h)!)
    }

    // MARK: - CGImage Helper
    private func makeCGImage(from pixels: [UInt8], width: Int, height: Int) -> CGImage? {
        var p = pixels
        guard let ctx = CGContext(
            data: &p,
            width: width, height: height,
            bitsPerComponent: 8,
            bytesPerRow: width * 4,
            space: CGColorSpaceCreateDeviceRGB(),
            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
        ) else { return nil }
        return ctx.makeImage()
    }

    // MARK: - ADE20K Palette
    // Standard MIT ADE20K bit-interleaving formula applied to the 1-based ADE20K label.
    // `ade20kLabelOffset` bridges the TFLite model's 0-based or 1-based class index:
    //   offset=1 → 150-class model (0-indexed): idx = classIndex + 1
    //   offset=0 → 151-class model (original 1-based labels): idx = classIndex
    private func ade20kColor(for classIndex: Int32) -> (r: UInt8, g: UInt8, b: UInt8) {
        guard classIndex >= 0 else { return (0, 0, 0) }
        var r = 0, g = 0, b = 0
        var idx = Int(classIndex) + Int(ade20kLabelOffset)
        if idx == 0 { return (0, 0, 0) }   // background class → black
        for j in 0..<8 {
            r |= ((idx >> 0) & 1) << (7 - j)
            g |= ((idx >> 1) & 1) << (7 - j)
            b |= ((idx >> 2) & 1) << (7 - j)
            idx >>= 3
        }
        return (UInt8(r), UInt8(g), UInt8(b))
    }

    // MARK: - Cityscapes Palette
    private func cityscapesColor(for classIndex: Int32) -> (r: UInt8, g: UInt8, b: UInt8) {
        let palette: [(UInt8, UInt8, UInt8)] = [
            (128, 64,  128),  // 0  road
            (244, 35,  232),  // 1  sidewalk
            (70,  70,  70 ),  // 2  building
            (102, 102, 156),  // 3  wall
            (190, 153, 153),  // 4  fence
            (153, 153, 153),  // 5  pole
            (250, 170, 30 ),  // 6  traffic light
            (220, 220, 0  ),  // 7  traffic sign
            (107, 142, 35 ),  // 8  vegetation
            (152, 251, 152),  // 9  terrain
            (70,  130, 180),  // 10 sky  ← blue
            (220, 20,  60 ),  // 11 person
            (255, 0,   0  ),  // 12 rider
            (0,   0,   142),  // 13 car
            (0,   0,   70 ),  // 14 truck
            (0,   60,  100),  // 15 bus
            (0,   80,  100),  // 16 train
            (0,   0,   230),  // 17 motorcycle
            (119, 11,  32 ),  // 18 bicycle
        ]
        let idx = Int(classIndex)
        guard idx >= 0, idx < palette.count else { return (50, 50, 50) }
        return palette[idx]
    }
}

// MARK: - Errors
enum SkySegError: LocalizedError {
    case modelNotFound(String)
    case preprocessingFailed
    case maskGenerationFailed
    case unexpectedOutputShape([Int])

    var errorDescription: String? {
        switch self {
        case .modelNotFound(let n):       return "TFLite model '\(n).tflite' not found in bundle."
        case .preprocessingFailed:        return "Failed to preprocess input image."
        case .maskGenerationFailed:       return "Failed to generate segmentation mask."
        case .unexpectedOutputShape(let d): return "Unexpected output tensor shape: \(d)."
        }
    }
}
