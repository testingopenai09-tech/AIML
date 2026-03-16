//
//  ModelBenchmarkRunner.swift
//  ProjectLeoPoc001
//
//  Runs both segmentation models on the same image and captures
//  the quantitative metrics needed for the ADE20K vs Cityscapes comparison.
//

import UIKit
import Darwin   // mach_task_basic_info

// MARK: - Memory Helper

private func residentMemoryBytes() -> UInt64 {
    var info = mach_task_basic_info()
    var count = mach_msg_type_number_t(MemoryLayout<mach_task_basic_info>.size) / 4
    let result: kern_return_t = withUnsafeMutablePointer(to: &info) {
        $0.withMemoryRebound(to: integer_t.self, capacity: 1) {
            task_info(mach_task_self_, task_flavor_t(MACH_TASK_BASIC_INFO), $0, &count)
        }
    }
    return result == KERN_SUCCESS ? info.resident_size : 0
}

// MARK: - Per-Model Benchmark Result

/// All measurements collected for **one model** over one or more inference runs.
struct ModelBenchmarkResult {
    let model: SegmentationModel
    let profile: ModelProfile

    /// Resident memory before the model was loaded (bytes).
    let memoryBeforeLoadBytes: UInt64
    /// Resident memory after the model was loaded and tensors allocated (bytes).
    let memoryAfterLoadBytes: UInt64

    /// Individual inference times in milliseconds (warm runs only).
    let inferenceTimesMs: [Double]

    /// Segmentation results from the last inference run (holds images + distribution).
    let lastResult: SkySegmentationResult

    // MARK: - Derived
    var memoryDeltaBytes: Int64 { Int64(memoryAfterLoadBytes) - Int64(memoryBeforeLoadBytes) }
    var memoryDeltaMB: Double   { Double(memoryDeltaBytes) / 1_048_576 }

    var averageInferenceMs: Double {
        guard !inferenceTimesMs.isEmpty else { return 0 }
        return inferenceTimesMs.reduce(0, +) / Double(inferenceTimesMs.count)
    }
    var minInferenceMs: Double { inferenceTimesMs.min() ?? 0 }
    var maxInferenceMs: Double { inferenceTimesMs.max() ?? 0 }
}

// MARK: - Side-by-Side Comparison Result

struct ModelComparisonResult {
    let testImageSize: CGSize
    let ade20k: ModelBenchmarkResult
    let cityscapes: ModelBenchmarkResult
}

// MARK: - Benchmark Runner

/// Loads each model fresh, measures memory delta and inference latency, then returns a
/// `ModelComparisonResult` for UI display and documentation.
///
/// Always run on a **background thread** — TFLite inference is CPU-bound.
final class ModelBenchmarkRunner {

    /// - Parameters:
    ///   - image:       The test image to segment with both models.
    ///   - warmupRuns:  Number of throw-away inferences before timing starts (default 1).
    ///   - measureRuns: Number of timed inference runs to average (default 3).
    static func run(
        image: UIImage,
        warmupRuns: Int = 1,
        measureRuns: Int = 3
    ) throws -> ModelComparisonResult {

        let ade20k     = try benchmark(.ade20k,     image: image, warmup: warmupRuns, measure: measureRuns)
        let cityscapes = try benchmark(.cityscapes, image: image, warmup: warmupRuns, measure: measureRuns)

        return ModelComparisonResult(
            testImageSize: image.size,
            ade20k:        ade20k,
            cityscapes:    cityscapes
        )
    }

    // MARK: - Private

    private static func benchmark(
        _ model: SegmentationModel,
        image: UIImage,
        warmup: Int,
        measure: Int
    ) throws -> ModelBenchmarkResult {

        // ── 1. Memory snapshot before load ──────────────────────────────────
        let memBefore = residentMemoryBytes()

        // ── 2. Load model (captures profile + load time inside init) ─────────
        let manager = try autoreleasepool { try SkySegmentationManager(model: model) }
        let memAfter = residentMemoryBytes()

        // ── 3. Warm-up runs (not timed) ──────────────────────────────────────
        for _ in 0..<warmup {
            _ = try autoreleasepool { try manager.analyze(image: image) }
        }

        // ── 4. Timed measurement runs ────────────────────────────────────────
        var times: [Double] = []
        var lastResult: SkySegmentationResult!
        for _ in 0..<measure {
            let t0     = Date()
            let result = try autoreleasepool { try manager.analyze(image: image) }
            times.append(Date().timeIntervalSince(t0) * 1_000)
            lastResult = result
        }

        return ModelBenchmarkResult(
            model:                model,
            profile:              manager.modelProfile,
            memoryBeforeLoadBytes: memBefore,
            memoryAfterLoadBytes:  memAfter,
            inferenceTimesMs:      times,
            lastResult:            lastResult
        )
    }
}

// MARK: - Console Report

extension ModelComparisonResult {

    /// Prints a formatted comparison table to the Xcode console.
    func printReport() {
        let divider = String(repeating: "─", count: 62)
        print("\n\(divider)")
        // Use %@ (NSObject/Swift String) not %s (C char*) — %s with a Swift String
        // passes a dangling pointer and causes EXC_BAD_ACCESS.
        print(String(format: "  %-32@  %-12@  %-12@",
                     "Metric", "ADE20K", "Cityscapes"))
        print(divider)

        func row(_ label: String, _ a: String, _ c: String) {
            print(String(format: "  %-32@  %-12@  %-12@", label, a, c))
        }

        row("Input resolution",
            ade20k.profile.inputResolution,
            cityscapes.profile.inputResolution)

        row("Output resolution",
            ade20k.profile.outputResolution,
            cityscapes.profile.outputResolution)

        row("Output classes",
            "\(ade20k.profile.outputClasses == 0 ? "argmax" : "\(ade20k.profile.outputClasses)")",
            "\(cityscapes.profile.outputClasses == 0 ? "argmax" : "\(cityscapes.profile.outputClasses)")")

        row("Model file size",
            ade20k.profile.fileSizeMB,
            cityscapes.profile.fileSizeMB)

        row("Model load time",
            ade20k.profile.loadTimeFormatted,
            cityscapes.profile.loadTimeFormatted)

        row("Avg inference (ms)",
            String(format: "%.1f ms", ade20k.averageInferenceMs),
            String(format: "%.1f ms", cityscapes.averageInferenceMs))

        row("Min/Max inference",
            String(format: "%.0f / %.0f ms", ade20k.minInferenceMs, ade20k.maxInferenceMs),
            String(format: "%.0f / %.0f ms", cityscapes.minInferenceMs, cityscapes.maxInferenceMs))

        row("Memory delta (load)",
            String(format: "%.1f MB", ade20k.memoryDeltaMB),
            String(format: "%.1f MB", cityscapes.memoryDeltaMB))

        row("Sky %",
            String(format: "%.1f%%", ade20k.lastResult.skyVisibilityPercent),
            String(format: "%.1f%%", cityscapes.lastResult.skyVisibilityPercent))

        row("Obstruction %",
            String(format: "%.1f%%", ade20k.lastResult.obstructionPercent),
            String(format: "%.1f%%", cityscapes.lastResult.obstructionPercent))

        print(divider)
        print("  Test image: \(Int(testImageSize.width)) × \(Int(testImageSize.height)) px")
        print(divider)

        print("\nADE20K  – Top classes:")
        for item in ade20k.lastResult.classDistribution {
            print(String(format: "  [%3d] %-22@  %.1f%%", item.classIndex, item.label, item.percent))
        }

        print("\nCityscapes – Top classes:")
        for item in cityscapes.lastResult.classDistribution {
            print(String(format: "  [%3d] %-22@  %.1f%%", item.classIndex, item.label, item.percent))
        }
        print("\(divider)\n")
    }
}
