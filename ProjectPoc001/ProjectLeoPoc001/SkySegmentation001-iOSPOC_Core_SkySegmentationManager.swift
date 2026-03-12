import UIKit
import TensorFlowLite

// MARK: - Result Model
struct SkySegmentationResult {
    let originalImage: UIImage
    let maskedImage: UIImage
    let skyVisibilityPercent: Float
    let obstructionPercent: Float
    let segmentationMask: UIImage
}

// MARK: - Cityscapes Class Labels (19 classes)
enum CityscapesClass: Int, CaseIterable {
    case road = 0, sidewalk, building, wall, fence, pole
    case trafficLight, trafficSign, vegetation, terrain
    case sky        // Index 10
    case person, rider, car, truck, bus, train, motorcycle, bicycle
}

// MARK: - Sky Segmentation Manager
final class SkySegmentationManager {

    // MARK: - Configuration
    static let modelInputSize    = CGSize(width: 2049, height: 1025)
    static let skyClassIndex: Int32 = 10
    static let obstructionOverlayColor = UIColor(red: 1.0, green: 0.0,  blue: 0.0,  alpha: 0.55)
    static let skyOverlayColor         = UIColor(red: 0.0, green: 0.85, blue: 1.0,  alpha: 0.25)

    // MARK: - Private — resolved at init time from the actual model tensors
    private var interpreter: Interpreter
    private var outputWidth: Int  = 0
    private var outputHeight: Int = 0
    private var outputClasses: Int = 0
    private var outputDataType: Tensor.DataType = .float32
    // MARK: - Init
    init(modelName: String = "deeplabv3-xception65-tflite-cityscapes-v2") throws {
        guard let modelPath = Bundle.main.path(forResource: modelName, ofType: "tflite") else {
            throw SkySegError.modelNotFound(modelName)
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
    }

    // MARK: - Main Entry
    func analyze(image: UIImage) throws -> SkySegmentationResult {
        let (inputData, _)        = try preprocessImage(image)
        let segMap                = try runInference(inputData: inputData)
        let (skyPct, obstructPct) = calculatePercentages(segMap: segMap)
        let maskedImage           = try generateMaskedImage(originalImage: image, segMap: segMap)
        let segColorMap           = generateColorSegmentationMap(segMap: segMap)

        return SkySegmentationResult(
            originalImage: image,
            maskedImage: maskedImage,
            skyVisibilityPercent: skyPct,
            obstructionPercent: obstructPct,
            segmentationMask: segColorMap
        )
    }

    // MARK: - Preprocessing
    private func preprocessImage(_ image: UIImage) throws -> (Data, CGSize) {
        let targetSize = SkySegmentationManager.modelInputSize
        guard let resized = image.resized(to: targetSize),
              let cgImage = resized.cgImage else {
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
    private func runInference(inputData: Data) throws -> [Int32] {
        try interpreter.copy(inputData, toInputAt: 0)
        try interpreter.invoke()
        let outputTensor = try interpreter.output(at: 0)
        return parseOutputTensor(outputTensor)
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
        let skyCount = Float(segMap.filter { $0 == SkySegmentationManager.skyClassIndex }.count)
        let skyPct   = (skyCount / total) * 100.0
        return (skyPct, 100.0 - skyPct)
    }

    // MARK: - Masked Image
    private func generateMaskedImage(originalImage: UIImage, segMap: [Int32]) throws -> UIImage {
        let origSize = originalImage.size
        let w = outputWidth
        let h = outputHeight

        var maskPixels = [UInt8](repeating: 0, count: w * h * 4)

        var oR: CGFloat = 0, oG: CGFloat = 0, oB: CGFloat = 0, oA: CGFloat = 0
        SkySegmentationManager.obstructionOverlayColor.getRed(&oR, green: &oG, blue: &oB, alpha: &oA)

        var sR: CGFloat = 0, sG: CGFloat = 0, sB: CGFloat = 0, sA: CGFloat = 0
        SkySegmentationManager.skyOverlayColor.getRed(&sR, green: &sG, blue: &sB, alpha: &sA)

        for i in 0..<(w * h) {
            let p = i * 4
            if segMap[i] == SkySegmentationManager.skyClassIndex {
                maskPixels[p]   = UInt8(sR * 255)
                maskPixels[p+1] = UInt8(sG * 255)
                maskPixels[p+2] = UInt8(sB * 255)
                maskPixels[p+3] = UInt8(sA * 255)
            } else {
                maskPixels[p]   = UInt8(oR * 255)
                maskPixels[p+1] = UInt8(oG * 255)
                maskPixels[p+2] = UInt8(oB * 255)
                maskPixels[p+3] = UInt8(oA * 255)
            }
        }

        guard let maskCGImage = makeCGImage(from: maskPixels, width: w, height: h) else {
            throw SkySegError.maskGenerationFailed
        }

        let maskImage = UIImage(cgImage: maskCGImage)
        return UIGraphicsImageRenderer(size: origSize).image { _ in
            originalImage.draw(in: CGRect(origin: .zero, size: origSize))
            maskImage.draw(in: CGRect(origin: .zero, size: origSize),
                           blendMode: .normal, alpha: 1.0)
        }
    }

    // MARK: - Full Color Segmentation Map (debug)
    private func generateColorSegmentationMap(segMap: [Int32]) -> UIImage {
        let w = outputWidth
        let h = outputHeight
        var pixels = [UInt8](repeating: 255, count: w * h * 4)
        for i in 0..<(w * h) {
            let c = cityscapesColor(for: segMap[i])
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
