//
//  ViewController.swift
//  ProjectLeoPoc001
//
//  Created by Prasad on 11/03/26.
//

import UIKit

class ViewController: UIViewController {

    // MARK: - UI Components
    private let scrollView = UIScrollView()
    private let contentView = UIView()

    private let originalImageView: UIImageView = {
        let iv = UIImageView()
        iv.contentMode = .scaleAspectFit
        iv.backgroundColor = UIColor.systemGray6
        iv.layer.cornerRadius = 12
        iv.clipsToBounds = true
        iv.translatesAutoresizingMaskIntoConstraints = false
        return iv
    }()

    private let maskedImageView: UIImageView = {
        let iv = UIImageView()
        iv.contentMode = .scaleAspectFit
        iv.backgroundColor = UIColor.systemGray6
        iv.layer.cornerRadius = 12
        iv.clipsToBounds = true
        iv.translatesAutoresizingMaskIntoConstraints = false
        return iv
    }()

    private let skyLabel: UILabel = {
        let l = UILabel()
        l.text = "🌤  Sky Visibility: —"
        l.font = .systemFont(ofSize: 18, weight: .semibold)
        l.textAlignment = .center
        l.translatesAutoresizingMaskIntoConstraints = false
        return l
    }()

    private let obstructionLabel: UILabel = {
        let l = UILabel()
        l.text = "🔴  Obstructions: —"
        l.font = .systemFont(ofSize: 18, weight: .semibold)
        l.textAlignment = .center
        l.translatesAutoresizingMaskIntoConstraints = false
        return l
    }()

    private let selectButton: UIButton = {
        var config = UIButton.Configuration.filled()
        config.title = "Select Photo"
        config.image = UIImage(systemName: "photo.on.rectangle")
        config.imagePadding = 8
        config.cornerStyle = .large
        let b = UIButton(configuration: config)
        b.translatesAutoresizingMaskIntoConstraints = false
        return b
    }()

    private let analyzeButton: UIButton = {
        var config = UIButton.Configuration.filled()
        config.title = "Analyze Sky"
        config.image = UIImage(systemName: "wand.and.stars")
        config.imagePadding = 8
        config.cornerStyle = .large
        config.baseBackgroundColor = .systemGreen
        let b = UIButton(configuration: config)
        b.translatesAutoresizingMaskIntoConstraints = false
        b.isEnabled = false
        return b
    }()

    private let activityIndicator: UIActivityIndicatorView = {
        let a = UIActivityIndicatorView(style: .large)
        a.hidesWhenStopped = true
        a.translatesAutoresizingMaskIntoConstraints = false
        return a
    }()

    private let originalLabel: UILabel = {
        let l = UILabel()
        l.text = "Original Image"
        l.font = .systemFont(ofSize: 13, weight: .medium)
        l.textColor = .secondaryLabel
        l.translatesAutoresizingMaskIntoConstraints = false
        return l
    }()

    private let maskedLabel: UILabel = {
        let l = UILabel()
        l.text = "Segmentation Overlay"
        l.font = .systemFont(ofSize: 13, weight: .medium)
        l.textColor = .secondaryLabel
        l.translatesAutoresizingMaskIntoConstraints = false
        return l
    }()

    // MARK: - Properties
    private var skyManager: SkySegmentationManager?
    private var selectedImage: UIImage?

    // MARK: - Lifecycle
    override func viewDidLoad() {
        super.viewDidLoad()
        title = "Sky Segmentation"
        view.backgroundColor = .systemBackground
        setupLayout()
        setupActions()
        setupManager()
    }

    // MARK: - Setup Manager
    private func setupManager() {
        do {
            skyManager = try SkySegmentationManager()
        } catch {
            showAlert("Model Error", message: error.localizedDescription)
        }
    }

    // MARK: - Layout
    private func setupLayout() {
        scrollView.translatesAutoresizingMaskIntoConstraints = false
        contentView.translatesAutoresizingMaskIntoConstraints = false

        view.addSubview(scrollView)
        scrollView.addSubview(contentView)

        [originalLabel, originalImageView,
         maskedLabel, maskedImageView,
         skyLabel, obstructionLabel,
         selectButton, analyzeButton,
         activityIndicator].forEach { contentView.addSubview($0) }

        NSLayoutConstraint.activate([
            // ScrollView
            scrollView.topAnchor.constraint(equalTo: view.safeAreaLayoutGuide.topAnchor),
            scrollView.leadingAnchor.constraint(equalTo: view.leadingAnchor),
            scrollView.trailingAnchor.constraint(equalTo: view.trailingAnchor),
            scrollView.bottomAnchor.constraint(equalTo: view.bottomAnchor),

            // ContentView
            contentView.topAnchor.constraint(equalTo: scrollView.topAnchor),
            contentView.leadingAnchor.constraint(equalTo: scrollView.leadingAnchor),
            contentView.trailingAnchor.constraint(equalTo: scrollView.trailingAnchor),
            contentView.bottomAnchor.constraint(equalTo: scrollView.bottomAnchor),
            contentView.widthAnchor.constraint(equalTo: scrollView.widthAnchor),

            // Original label
            originalLabel.topAnchor.constraint(equalTo: contentView.topAnchor, constant: 16),
            originalLabel.centerXAnchor.constraint(equalTo: contentView.centerXAnchor),

            // Original image
            originalImageView.topAnchor.constraint(equalTo: originalLabel.bottomAnchor, constant: 6),
            originalImageView.leadingAnchor.constraint(equalTo: contentView.leadingAnchor, constant: 16),
            originalImageView.trailingAnchor.constraint(equalTo: contentView.trailingAnchor, constant: -16),
            originalImageView.heightAnchor.constraint(equalTo: originalImageView.widthAnchor, multiplier: 0.65),

            // Masked label
            maskedLabel.topAnchor.constraint(equalTo: originalImageView.bottomAnchor, constant: 16),
            maskedLabel.centerXAnchor.constraint(equalTo: contentView.centerXAnchor),

            // Masked image
            maskedImageView.topAnchor.constraint(equalTo: maskedLabel.bottomAnchor, constant: 6),
            maskedImageView.leadingAnchor.constraint(equalTo: contentView.leadingAnchor, constant: 16),
            maskedImageView.trailingAnchor.constraint(equalTo: contentView.trailingAnchor, constant: -16),
            maskedImageView.heightAnchor.constraint(equalTo: maskedImageView.widthAnchor, multiplier: 0.65),

            // Sky label
            skyLabel.topAnchor.constraint(equalTo: maskedImageView.bottomAnchor, constant: 20),
            skyLabel.leadingAnchor.constraint(equalTo: contentView.leadingAnchor, constant: 16),
            skyLabel.trailingAnchor.constraint(equalTo: contentView.trailingAnchor, constant: -16),

            // Obstruction label
            obstructionLabel.topAnchor.constraint(equalTo: skyLabel.bottomAnchor, constant: 8),
            obstructionLabel.leadingAnchor.constraint(equalTo: contentView.leadingAnchor, constant: 16),
            obstructionLabel.trailingAnchor.constraint(equalTo: contentView.trailingAnchor, constant: -16),

            // Select button
            selectButton.topAnchor.constraint(equalTo: obstructionLabel.bottomAnchor, constant: 24),
            selectButton.leadingAnchor.constraint(equalTo: contentView.leadingAnchor, constant: 32),
            selectButton.trailingAnchor.constraint(equalTo: contentView.trailingAnchor, constant: -32),
            selectButton.heightAnchor.constraint(equalToConstant: 50),

            // Analyze button
            analyzeButton.topAnchor.constraint(equalTo: selectButton.bottomAnchor, constant: 12),
            analyzeButton.leadingAnchor.constraint(equalTo: contentView.leadingAnchor, constant: 32),
            analyzeButton.trailingAnchor.constraint(equalTo: contentView.trailingAnchor, constant: -32),
            analyzeButton.heightAnchor.constraint(equalToConstant: 50),
            analyzeButton.bottomAnchor.constraint(equalTo: contentView.bottomAnchor, constant: -32),

            // Activity indicator
            activityIndicator.centerXAnchor.constraint(equalTo: contentView.centerXAnchor),
            activityIndicator.topAnchor.constraint(equalTo: analyzeButton.bottomAnchor, constant: 16),
        ])
    }

    // MARK: - Actions
    private func setupActions() {
        selectButton.addTarget(self, action: #selector(selectImageTapped), for: .touchUpInside)
        analyzeButton.addTarget(self, action: #selector(analyzeTapped), for: .touchUpInside)
    }

    @objc private func selectImageTapped() {
        let picker = UIImagePickerController()
        picker.delegate = self
        picker.sourceType = .photoLibrary
        present(picker, animated: true)
    }

    @objc private func analyzeTapped() {
        guard let image = selectedImage, let manager = skyManager else {
            showAlert("Error", message: "Please select an image first.")
            return
        }
        setAnalyzing(true)

        DispatchQueue.global(qos: .userInitiated).async { [weak self] in
            do {
                let result = try manager.analyze(image: image)
                DispatchQueue.main.async { self?.displayResult(result) }
            } catch {
                DispatchQueue.main.async {
                    self?.setAnalyzing(false)
                    self?.showAlert("Analysis Failed", message: error.localizedDescription)
                }
            }
        }
    }

    // MARK: - Display Result
    private func displayResult(_ result: SkySegmentationResult) {
        maskedImageView.image = result.maskedImage

        let skyPct  = result.skyVisibilityPercent
        let obstPct = result.obstructionPercent

        skyLabel.text         = String(format: "🌤  Sky Visibility: %.1f%%", skyPct)
        obstructionLabel.text = String(format: "🔴  Obstructions:   %.1f%%", obstPct)

        // Colour-code sky label: green ≥50%, orange 25–50%, red <25%
        switch skyPct {
        case 50...:  skyLabel.textColor = .systemGreen
        case 25..<50: skyLabel.textColor = .systemOrange
        default:      skyLabel.textColor = .systemRed
        }

        setAnalyzing(false)
    }

    // MARK: - Helpers
    private func setAnalyzing(_ analyzing: Bool) {
        analyzeButton.isEnabled = !analyzing
        analyzing ? activityIndicator.startAnimating() : activityIndicator.stopAnimating()

        var config = analyzeButton.configuration
        config?.title = analyzing ? "Analyzing…" : "Analyze Sky"
        analyzeButton.configuration = config
    }

    private func showAlert(_ title: String, message: String) {
        let alert = UIAlertController(title: title, message: message, preferredStyle: .alert)
        alert.addAction(UIAlertAction(title: "OK", style: .default))
        present(alert, animated: true)
    }
}

// MARK: - UIImagePickerControllerDelegate
extension ViewController: UIImagePickerControllerDelegate, UINavigationControllerDelegate {
    func imagePickerController(_ picker: UIImagePickerController,
                               didFinishPickingMediaWithInfo info: [UIImagePickerController.InfoKey: Any]) {
        picker.dismiss(animated: true)
        guard let image = info[.originalImage] as? UIImage else { return }
        selectedImage             = image
        originalImageView.image   = image
        maskedImageView.image     = nil
        skyLabel.text             = "🌤  Sky Visibility: —"
        skyLabel.textColor        = .label
        obstructionLabel.text     = "🔴  Obstructions:   —"
        analyzeButton.isEnabled   = true
    }
}
