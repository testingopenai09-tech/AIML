//
//  BenchmarkViewController.swift
//  ProjectLeoPoc001
//
//  Side-by-side comparison of the ADE20K and Cityscapes DeepLabV3 models.
//  Tap "Run Benchmark" after picking an image to populate the metrics table.
//

import UIKit
import PhotosUI

// MARK: - BenchmarkViewController

final class BenchmarkViewController: UIViewController {

    // MARK: - State
    private var selectedImage: UIImage?
    private var comparisonResult: ModelComparisonResult?

    // MARK: - UI

    private let scrollView: UIScrollView = {
        let sv = UIScrollView()
        sv.translatesAutoresizingMaskIntoConstraints = false
        return sv
    }()

    private let contentStack: UIStackView = {
        let sv = UIStackView()
        sv.axis = .vertical
        sv.spacing = 20
        sv.translatesAutoresizingMaskIntoConstraints = false
        return sv
    }()

    // Segmentation image panels
    private let originalImageView    = BenchmarkViewController.makeImageView(label: "Original")
    private let ade20kMaskImageView  = BenchmarkViewController.makeImageView(label: "ADE20K Mask")
    private let cityscapesMaskView   = BenchmarkViewController.makeImageView(label: "Cityscapes Mask")

    private let statusLabel: UILabel = {
        let l = UILabel()
        l.text = "Pick an image, then tap Run Benchmark."
        l.textAlignment = .center
        l.numberOfLines = 0
        l.font = .systemFont(ofSize: 14)
        l.textColor = .secondaryLabel
        l.translatesAutoresizingMaskIntoConstraints = false
        return l
    }()

    private let activityIndicator: UIActivityIndicatorView = {
        let a = UIActivityIndicatorView(style: .medium)
        a.hidesWhenStopped = true
        a.translatesAutoresizingMaskIntoConstraints = false
        return a
    }()

    private let metricsTable: BenchmarkTableView = {
        let t = BenchmarkTableView()
        t.translatesAutoresizingMaskIntoConstraints = false
        return t
    }()

    private let topClassesTable: ClassDistributionView = {
        let t = ClassDistributionView()
        t.translatesAutoresizingMaskIntoConstraints = false
        return t
    }()

    private let pickImageButton: UIButton = {
        var config = UIButton.Configuration.bordered()
        config.title = "Pick Image"
        config.image = UIImage(systemName: "photo.on.rectangle")
        config.imagePadding = 6
        config.cornerStyle = .medium
        let b = UIButton(configuration: config)
        b.translatesAutoresizingMaskIntoConstraints = false
        return b
    }()

    private let runBenchmarkButton: UIButton = {
        var config = UIButton.Configuration.filled()
        config.title = "Run Benchmark"
        config.image = UIImage(systemName: "chart.bar.xaxis")
        config.imagePadding = 6
        config.cornerStyle = .medium
        config.baseBackgroundColor = .systemBlue
        let b = UIButton(configuration: config)
        b.isEnabled = false
        b.translatesAutoresizingMaskIntoConstraints = false
        return b
    }()

    // MARK: - Lifecycle

    override func viewDidLoad() {
        super.viewDidLoad()
        title = "Model Comparison"
        view.backgroundColor = .systemBackground
        pickImageButton.addTarget(self, action: #selector(pickImage), for: .touchUpInside)
        runBenchmarkButton.addTarget(self, action: #selector(runBenchmark), for: .touchUpInside)
        setupLayout()
    }

    // MARK: - Layout

    private func setupLayout() {
        view.addSubview(scrollView)
        scrollView.addSubview(contentStack)

        // Button row — sits at the top of the scroll content
        let buttonRow = makeButtonRow()

        // Image row
        let imageRow = makeImageRow()

        // Mask row
        let maskRow = makeMaskRow()

        [buttonRow, imageRow, maskRow,
         statusLabel, activityIndicator,
         metricsTable, topClassesTable].forEach { contentStack.addArrangedSubview($0) }

        contentStack.setCustomSpacing(8, after: statusLabel)
        contentStack.setCustomSpacing(16, after: buttonRow)

        NSLayoutConstraint.activate([
            scrollView.topAnchor.constraint(equalTo: view.safeAreaLayoutGuide.topAnchor),
            scrollView.leadingAnchor.constraint(equalTo: view.leadingAnchor),
            scrollView.trailingAnchor.constraint(equalTo: view.trailingAnchor),
            scrollView.bottomAnchor.constraint(equalTo: view.bottomAnchor),

            contentStack.topAnchor.constraint(equalTo: scrollView.topAnchor, constant: 16),
            contentStack.leadingAnchor.constraint(equalTo: scrollView.leadingAnchor, constant: 16),
            contentStack.trailingAnchor.constraint(equalTo: scrollView.trailingAnchor, constant: -16),
            contentStack.bottomAnchor.constraint(equalTo: scrollView.bottomAnchor, constant: -24),
            contentStack.widthAnchor.constraint(equalTo: scrollView.widthAnchor, constant: -32),
        ])
    }

    private func makeButtonRow() -> UIView {
        let row = UIStackView(arrangedSubviews: [pickImageButton, runBenchmarkButton])
        row.axis = .horizontal
        row.spacing = 12
        row.distribution = .fillEqually
        row.translatesAutoresizingMaskIntoConstraints = false
        NSLayoutConstraint.activate([
            pickImageButton.heightAnchor.constraint(equalToConstant: 48),
        ])
        return row
    }

    private func makeImageRow() -> UIView {
        let wrapper = UIView()
        wrapper.translatesAutoresizingMaskIntoConstraints = false

        [originalImageView].forEach { wrapper.addSubview($0) }
        NSLayoutConstraint.activate([
            originalImageView.topAnchor.constraint(equalTo: wrapper.topAnchor),
            originalImageView.bottomAnchor.constraint(equalTo: wrapper.bottomAnchor),
            originalImageView.leadingAnchor.constraint(equalTo: wrapper.leadingAnchor),
            originalImageView.trailingAnchor.constraint(equalTo: wrapper.trailingAnchor),
            originalImageView.heightAnchor.constraint(equalTo: originalImageView.widthAnchor, multiplier: 0.6),
        ])
        return wrapper
    }

    private func makeMaskRow() -> UIView {
        let row = UIStackView(arrangedSubviews: [ade20kMaskImageView, cityscapesMaskView])
        row.axis = .horizontal
        row.spacing = 12
        row.distribution = .fillEqually
        row.translatesAutoresizingMaskIntoConstraints = false

        // Height = half width (each panel is square-ish)
        NSLayoutConstraint.activate([
            ade20kMaskImageView.heightAnchor.constraint(equalTo: ade20kMaskImageView.widthAnchor, multiplier: 0.9),
        ])
        return row
    }

    // MARK: - Actions

    @objc private func pickImage() {
        var config = PHPickerConfiguration()
        config.selectionLimit = 1
        config.filter = .images
        let picker = PHPickerViewController(configuration: config)
        picker.delegate = self
        present(picker, animated: true)
    }

    @objc private func runBenchmark() {
        guard let image = selectedImage else { return }

        setBusy(true)
        statusLabel.text = "Loading both models & running \(3) timed inferences…"

        DispatchQueue.global(qos: .userInitiated).async { [weak self] in
            guard let self else { return }
            do {
                let result = try ModelBenchmarkRunner.run(image: image,
                                                          warmupRuns: 1,
                                                          measureRuns: 3)
                result.printReport()
                DispatchQueue.main.async { self.displayResult(result) }
            } catch {
                DispatchQueue.main.async {
                    self.setBusy(false)
                    self.statusLabel.text = "Error: \(error.localizedDescription)"
                }
            }
        }
    }

    // MARK: - Display

    private func displayResult(_ result: ModelComparisonResult) {
        comparisonResult = result

        // Images
        originalImageView.imageView.image  = result.ade20k.lastResult.originalImage
        ade20kMaskImageView.imageView.image = result.ade20k.lastResult.segmentationMask
        cityscapesMaskView.imageView.image  = result.cityscapes.lastResult.segmentationMask

        // Metrics table
        metricsTable.configure(with: result)

        // Class distribution
        topClassesTable.configure(ade20k: result.ade20k.lastResult.classDistribution,
                                   cityscapes: result.cityscapes.lastResult.classDistribution)

        statusLabel.text = String(
            format: "Test image: %d × %d px | Warmup: 1 run | Timed: 3 runs",
            Int(result.testImageSize.width),
            Int(result.testImageSize.height)
        )
        setBusy(false)
    }

    private func setBusy(_ busy: Bool) {
        runBenchmarkButton.isEnabled = !busy && selectedImage != nil
        pickImageButton.isEnabled    = !busy
        busy ? activityIndicator.startAnimating() : activityIndicator.stopAnimating()
    }

    // MARK: - Factory

    private static func makeImageView(label: String) -> LabeledImageView {
        let v = LabeledImageView(label: label)
        v.translatesAutoresizingMaskIntoConstraints = false
        return v
    }
}

// MARK: - PHPickerViewControllerDelegate
extension BenchmarkViewController: PHPickerViewControllerDelegate {
    func picker(_ picker: PHPickerViewController, didFinishPicking results: [PHPickerResult]) {
        picker.dismiss(animated: true)
        guard let provider = results.first?.itemProvider,
              provider.canLoadObject(ofClass: UIImage.self) else { return }
        provider.loadObject(ofClass: UIImage.self) { [weak self] object, _ in
            guard let image = object as? UIImage else { return }
            DispatchQueue.main.async {
                guard let self else { return }
                self.selectedImage = image
                self.originalImageView.imageView.image = image
                self.ade20kMaskImageView.imageView.image = nil
                self.cityscapesMaskView.imageView.image  = nil
                self.metricsTable.reset()
                self.topClassesTable.reset()
                self.runBenchmarkButton.isEnabled = true
                self.statusLabel.text = "Image selected. Tap \"Run Benchmark\" to begin."
            }
        }
    }
}

// MARK: - LabeledImageView (helper)

private final class LabeledImageView: UIView {
    let imageView: UIImageView
    private let titleLabel: UILabel

    init(label: String) {
        imageView = UIImageView()
        imageView.contentMode     = .scaleAspectFit
        imageView.backgroundColor = .systemGray6
        imageView.layer.cornerRadius = 10
        imageView.clipsToBounds = true
        imageView.translatesAutoresizingMaskIntoConstraints = false

        titleLabel = UILabel()
        titleLabel.text      = label
        titleLabel.font      = .systemFont(ofSize: 12, weight: .medium)
        titleLabel.textColor = .secondaryLabel
        titleLabel.textAlignment = .center
        titleLabel.translatesAutoresizingMaskIntoConstraints = false

        super.init(frame: .zero)
        addSubview(imageView)
        addSubview(titleLabel)
        NSLayoutConstraint.activate([
            titleLabel.topAnchor.constraint(equalTo: topAnchor),
            titleLabel.leadingAnchor.constraint(equalTo: leadingAnchor),
            titleLabel.trailingAnchor.constraint(equalTo: trailingAnchor),

            imageView.topAnchor.constraint(equalTo: titleLabel.bottomAnchor, constant: 4),
            imageView.leadingAnchor.constraint(equalTo: leadingAnchor),
            imageView.trailingAnchor.constraint(equalTo: trailingAnchor),
            imageView.bottomAnchor.constraint(equalTo: bottomAnchor),
        ])
    }
    required init?(coder: NSCoder) { fatalError() }
}

// MARK: - BenchmarkTableView

/// Renders a two-column metrics table (ADE20K | Cityscapes).
final class BenchmarkTableView: UIView {

    private let stack: UIStackView = {
        let s = UIStackView()
        s.axis = .vertical
        s.spacing = 0
        s.translatesAutoresizingMaskIntoConstraints = false
        return s
    }()

    override init(frame: CGRect) {
        super.init(frame: frame)
        addSubview(stack)
        layer.cornerRadius = 10
        layer.borderWidth  = 0.5
        layer.borderColor  = UIColor.separator.cgColor
        clipsToBounds = true
        NSLayoutConstraint.activate([
            stack.topAnchor.constraint(equalTo: topAnchor),
            stack.leadingAnchor.constraint(equalTo: leadingAnchor),
            stack.trailingAnchor.constraint(equalTo: trailingAnchor),
            stack.bottomAnchor.constraint(equalTo: bottomAnchor),
        ])
        renderPlaceholder()
    }
    required init?(coder: NSCoder) { fatalError() }

    func reset() {
        stack.arrangedSubviews.forEach { $0.removeFromSuperview() }
        renderPlaceholder()
    }

    func configure(with result: ModelComparisonResult) {
        stack.arrangedSubviews.forEach { $0.removeFromSuperview() }

        addHeaderRow(col1: "Metric", col2: "ADE20K", col3: "Cityscapes", isHeader: true)

        let a = result.ade20k
        let c = result.cityscapes

        let rows: [(String, String, String)] = [
            ("Input Resolution",
             a.profile.inputResolution,
             c.profile.inputResolution),
            ("Output Resolution",
             a.profile.outputResolution,
             c.profile.outputResolution),
            ("Output Classes",
             a.profile.outputClasses == 0 ? "argmax" : "\(a.profile.outputClasses)",
             c.profile.outputClasses == 0 ? "argmax" : "\(c.profile.outputClasses)"),
            ("Model File Size",
             a.profile.fileSizeMB,
             c.profile.fileSizeMB),
            ("Model Load Time",
             a.profile.loadTimeFormatted,
             c.profile.loadTimeFormatted),
            ("Avg Inference",
             String(format: "%.0f ms", a.averageInferenceMs),
             String(format: "%.0f ms", c.averageInferenceMs)),
            ("Min Inference",
             String(format: "%.0f ms", a.minInferenceMs),
             String(format: "%.0f ms", c.minInferenceMs)),
            ("Max Inference",
             String(format: "%.0f ms", a.maxInferenceMs),
             String(format: "%.0f ms", c.maxInferenceMs)),
            ("Memory Delta (load)",
             String(format: "%.1f MB", a.memoryDeltaMB),
             String(format: "%.1f MB", c.memoryDeltaMB)),
            ("Sky %",
             String(format: "%.1f%%", a.lastResult.skyVisibilityPercent),
             String(format: "%.1f%%", c.lastResult.skyVisibilityPercent)),
            ("Obstruction %",
             String(format: "%.1f%%", a.lastResult.obstructionPercent),
             String(format: "%.1f%%", c.lastResult.obstructionPercent)),
        ]

        for (idx, row) in rows.enumerated() {
            addHeaderRow(col1: row.0, col2: row.1, col3: row.2,
                         isHeader: false, alternate: idx % 2 == 1)
        }
    }

    // MARK: - Private

    private func renderPlaceholder() {
        addHeaderRow(col1: "Metric", col2: "ADE20K", col3: "Cityscapes", isHeader: true)
        let placeholders = ["Input Resolution","Output Classes","Model File Size",
                            "Model Load Time","Avg Inference","Memory Delta (load)",
                            "Sky %","Obstruction %"]
        for (i, p) in placeholders.enumerated() {
            addHeaderRow(col1: p, col2: "—", col3: "—", isHeader: false, alternate: i % 2 == 1)
        }
    }

    private func addHeaderRow(col1: String, col2: String, col3: String,
                               isHeader: Bool, alternate: Bool = false) {
        let row = UIStackView()
        row.axis = .horizontal
        row.distribution = .fill

        func cell(_ text: String, width: CGFloat? = nil) -> UILabel {
            let l = UILabel()
            l.text = text
            l.numberOfLines = 0
            l.font = isHeader
                ? .systemFont(ofSize: 12, weight: .semibold)
                : .systemFont(ofSize: 12)
            l.textAlignment = isHeader ? .center : .left
            l.backgroundColor = isHeader
                ? .systemGray5
                : (alternate ? UIColor.systemGray6.withAlphaComponent(0.5) : .systemBackground)
            l.layoutMargins = UIEdgeInsets(top: 6, left: 8, bottom: 6, right: 8)
            l.translatesAutoresizingMaskIntoConstraints = false
            return l
        }

        let c1 = cell(col1)
        let c2 = cell(col2)
        let c3 = cell(col3)

        [c1, c2, c3].forEach { row.addArrangedSubview($0) }

        // col1 gets ~45% width; col2 and col3 split the rest equally
        c2.setContentHuggingPriority(.defaultHigh, for: .horizontal)
        c3.setContentHuggingPriority(.defaultHigh, for: .horizontal)
        NSLayoutConstraint.activate([
            c2.widthAnchor.constraint(equalTo: c1.widthAnchor, multiplier: 0.65),
            c3.widthAnchor.constraint(equalTo: c2.widthAnchor),
        ])

        // Separator
        let sep = UIView()
        sep.backgroundColor = .separator
        sep.translatesAutoresizingMaskIntoConstraints = false
        sep.heightAnchor.constraint(equalToConstant: 0.5).isActive = true

        stack.addArrangedSubview(row)
        stack.addArrangedSubview(sep)
    }
}

// MARK: - ClassDistributionView

/// Shows the top segmentation classes from both models side-by-side.
final class ClassDistributionView: UIView {

    private let titleLabel: UILabel = {
        let l = UILabel()
        l.text = "Top Segmentation Classes"
        l.font = .systemFont(ofSize: 14, weight: .semibold)
        l.translatesAutoresizingMaskIntoConstraints = false
        return l
    }()

    private let ade20kStack    = ClassDistributionView.makeColumn(title: "ADE20K")
    private let cityscapesStack = ClassDistributionView.makeColumn(title: "Cityscapes")

    override init(frame: CGRect) {
        super.init(frame: frame)

        let columns = UIStackView(arrangedSubviews: [ade20kStack, cityscapesStack])
        columns.axis         = .horizontal
        columns.distribution = .fillEqually
        columns.spacing      = 12
        columns.translatesAutoresizingMaskIntoConstraints = false

        addSubview(titleLabel)
        addSubview(columns)

        NSLayoutConstraint.activate([
            titleLabel.topAnchor.constraint(equalTo: topAnchor),
            titleLabel.leadingAnchor.constraint(equalTo: leadingAnchor),

            columns.topAnchor.constraint(equalTo: titleLabel.bottomAnchor, constant: 8),
            columns.leadingAnchor.constraint(equalTo: leadingAnchor),
            columns.trailingAnchor.constraint(equalTo: trailingAnchor),
            columns.bottomAnchor.constraint(equalTo: bottomAnchor),
        ])
    }
    required init?(coder: NSCoder) { fatalError() }

    func reset() {
        clearColumn(ade20kStack)
        clearColumn(cityscapesStack)
    }

    func configure(ade20k: [(label: String, classIndex: Int32, percent: Float)],
                   cityscapes: [(label: String, classIndex: Int32, percent: Float)]) {
        clearColumn(ade20kStack)
        clearColumn(cityscapesStack)
        populate(ade20kStack,    items: ade20k)
        populate(cityscapesStack, items: cityscapes)
    }

    // MARK: - Private

    private static func makeColumn(title: String) -> UIStackView {
        let header = UILabel()
        header.text = title
        header.font = .systemFont(ofSize: 12, weight: .medium)
        header.textColor = .secondaryLabel
        header.backgroundColor = .systemGray5
        header.textAlignment = .center
        header.layoutMargins = UIEdgeInsets(top: 4, left: 6, bottom: 4, right: 6)

        let s = UIStackView(arrangedSubviews: [header])
        s.axis = .vertical
        s.spacing = 0
        s.layer.cornerRadius = 8
        s.layer.borderWidth  = 0.5
        s.layer.borderColor  = UIColor.separator.cgColor
        s.clipsToBounds = true
        return s
    }

    private func clearColumn(_ col: UIStackView) {
        // Remove all rows except the header (first item)
        while col.arrangedSubviews.count > 1 {
            col.arrangedSubviews.last?.removeFromSuperview()
        }
    }

    private func populate(_ col: UIStackView,
                           items: [(label: String, classIndex: Int32, percent: Float)]) {
        for (i, item) in items.enumerated() {
            let row = UIStackView()
            row.axis         = .horizontal
            row.distribution = .fill
            row.spacing      = 4

            let idx = UILabel()
            idx.text = "[\(item.classIndex)]"
            idx.font = .monospacedSystemFont(ofSize: 11, weight: .regular)
            idx.textColor = .secondaryLabel
            idx.setContentHuggingPriority(.defaultHigh, for: .horizontal)
            idx.translatesAutoresizingMaskIntoConstraints = false

            let name = UILabel()
            name.text = item.label
            name.font = .systemFont(ofSize: 11)
            name.numberOfLines = 1

            let pct = UILabel()
            pct.text = String(format: "%.1f%%", item.percent)
            pct.font = .monospacedSystemFont(ofSize: 11, weight: .medium)
            pct.textColor = .systemBlue
            pct.setContentHuggingPriority(.defaultHigh, for: .horizontal)

            row.addArrangedSubview(idx)
            row.addArrangedSubview(name)
            row.addArrangedSubview(pct)
            row.layoutMargins = UIEdgeInsets(top: 5, left: 8, bottom: 5, right: 8)
            row.isLayoutMarginsRelativeArrangement = true
            row.backgroundColor = i % 2 == 0
                ? .systemBackground
                : UIColor.systemGray6.withAlphaComponent(0.5)

            col.addArrangedSubview(row)

            let sep = UIView()
            sep.backgroundColor = .separator
            sep.translatesAutoresizingMaskIntoConstraints = false
            sep.heightAnchor.constraint(equalToConstant: 0.5).isActive = true
            col.addArrangedSubview(sep)
        }
    }
}
