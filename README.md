# Quantum-Classical Convolutional Network (QCNN)

Abstract

This repository implements a hybrid quantum-classical convolutional pipeline (QCNN) for image classification. The implementation separates dataset handling, quantum feature extraction, model definitions, training, and evaluation into a modular Python package. The README documents methods, dataset conventions, experiments, and exact steps for reproducing results.

1. Introduction

Hybrid quantum-classical models combine parameterized quantum circuits with classical neural networks to exploit potential representational advantages of quantum computing for machine learning tasks. This project explores a QCNN-style pipeline where small quantum circuits act as local feature extractors (quantum convolutions) whose outputs feed a classical neural network classifier.

2. Code Organization

- `qcnn/` — package containing modular code:
	- `data.py` — image loading, normalization, and CSV helpers.
	- `quantum.py` — PennyLane QNode factory and quantum preprocessing (`quanv`) utilities.
	- `preprocess.py` — CLI to produce quantum feature maps (`.npy`) and CSV label files.
	# Quantum-Classical Convolutional Network (QCNN)

	Abstract

	This repository implements a hybrid quantum-classical convolutional pipeline (QCNN) designed for deepfake detection experiments. The project provides tools for preprocessing, quantum feature extraction (quanv), model training, and evaluation with an emphasis on reproducibility.

	Table of Contents

	1. Introduction
	2. Related Work (brief)
	3. Dataset and Preprocessing
	4. Methods
	  4.1 Quanvolution (quantum preprocessing)
	  4.2 PQC internals
	5. Model Architecture
	  5.1 Classical Backbone
	6. Experiments and Evaluation
	7. Reproducibility
	8. Limitations
	9. Appendix: Diagrams and Sources

	1. Introduction

	Hybrid quantum-classical models combine parameterized quantum circuits with classical neural networks to explore representational advantages of quantum computing. This project implements a QCNN-style pipeline where small quantum circuits act as local feature extractors whose outputs feed a classical neural network classifier.

	2. Related Work (brief)

	Prior work on quantum-assisted machine learning includes quanvolutional networks and hybrid architectures combining Pennylane circuits with TensorFlow/PyTorch classifiers. This repository follows those patterns and provides a reproducible experimental harness.

	3. Dataset and Preprocessing

	Expected layout

	```
	dataset/
	  Train/
	    original/
	    fake/
	  Val/   (optional)
	  Test/
	    original/
	    fake/
	```

	Preprocessing steps

	- Resize to 28×28 grayscale and normalize to [0,1].
	- If `Val/` is missing, a stratified 80/20 train/val split is created.
	- Precompute quanv feature maps with `preprocess` to avoid repeated circuit simulation during training.

	4. Methods

	4.1 Quanvolution (quantum preprocessing)

	The quanv stage scans images with non-overlapping 2×2 patches. Each patch is encoded into a small parameterized quantum circuit using angle encoding; the circuit is measured to produce expectation values per qubit. Aggregating patch outputs yields a quantum feature map of shape (H/2, W/2, n_qubits).

	![Pipeline Diagram](docs/images/pipeline.svg)

	4.2 PQC internals

	Each 2×2 patch (4 pixels) is mapped to rotation angles (scaled by π) and fed into a PQC. Two PQC modes are supported:

	- `trainable`: StronglyEntanglingLayers(weights) where `weights` are learned during preprocessing or training.
	- `random`: RandomLayers with fixed random parameters used as a randomized feature extractor.

	![PQC Diagram](docs/images/pqc.svg)

	5. Model Architecture

	5.1 Classical Backbone (primary)

	The default classifier operates on the quanv feature map and follows this structure:

	![Backbone Diagram](docs/images/backbone.svg)

	- Convolutional stack: `Conv2D(32,3)` → `BatchNormalization` → `Conv2D(64,3)` → `BatchNormalization`.
	- Spatial pooling: `MaxPooling2D(2,2)` then `Dropout(0.3)`.
	- Classifier head: `Flatten()` → `Dense(128, relu)` → `Dropout(0.5)` → `Dense(num_classes, softmax)`.

	Alternate simple baseline: flatten input → two dense layers (128,64) with dropout → softmax.

	6. Experiments and Evaluation

	- Training uses Adam optimizer and `sparse_categorical_crossentropy` (or `binary_crossentropy` for single-output sigmoid). EarlyStopping monitors `val_loss` with `patience=5`.
	- Evaluation: `evaluate` CLI computes confusion matrices and saves per-frame predictions.

	7. Reproducibility

	- Save random seeds and `pqc_init_weights.npy` (produced by `preprocess`) to reproduce quanv outputs.
	- Use pinned `requirements.txt` to recreate the environment.

	8. Limitations

	- PennyLane CPU simulators are slow; use `pennylane-lightning` where available.
	- Quanv is computationally expensive; precompute features if possible.

	9. Appendix: Diagrams and Sources

	- Diagram sources: `docs/diagrams/*.mmd`
	- Diagram images: `docs/images/*.svg`

	Usage (quick commands)

	```bash
	python -m preprocess --raw-dir /path/to/dataset --out-dir ./data/quanv --n-qubits 4 --n-layers 3
	python -m train --data-dir ./data/quanv --model-out ./models/qcnn.keras --epochs 30 --batch-size 32
	python -m evaluate --data-dir ./data/quanv --model ./models/qcnn.keras --out-csv ./results/preds.csv
	```


10. Architecture Diagrams and Detailed Component Descriptions

10.1 High-level Pipeline

![Pipeline Diagram](docs/images/pipeline.svg)

Mermaid source is available in `docs/diagrams/pipeline.mmd`.

10.2 PQC (per-patch) internals

![PQC Diagram](docs/images/pqc.svg)

Mermaid source is available in `docs/diagrams/pqc.mmd`.

10.3 Classical Backbone Layer Diagram

![Backbone Diagram](docs/images/backbone.svg)

Mermaid source is available in `docs/diagrams/backbone.mmd`.

10.4 Component Details

- Input: images are resized to 28×28 and converted to single-channel floats in [0,1]. This keeps the quanv receptive field consistent with the original notebook.
- Quanv settings:
	- Patch size: 2×2 (non-overlapping).
	- Encoding: angle encoding using RY gates on each qubit with pixel value scaled by π.
	- PQC modes: `trainable` (StronglyEntanglingLayers) or `random` (RandomLayers).
	- Output: per-patch expectation values of Pauli-Z on each wire, assembled into a spatial feature map (H/2 × W/2 × n_qubits).
- Classical backbone:
	- Convolutions with batch normalization stabilize training and improve generalization on small datasets.
	- Dropout is applied before dense layers to reduce overfitting.
	- Final activation: `softmax` for multi-class or optionally a single `sigmoid` for binary experiments.

10.5 Hyperparameters and Recommendations

- Typical experimental choices used in development:
	- `n_qubits`: 4 (per 2×2 patch)
	- `n_layers` (PQC): 2–4
	- Batch size: 16–64 depending on memory
	- Optimizer: Adam, learning rate 1e-3
	- EarlyStopping: monitor `val_loss`, patience 5
- For CPU-only PennyLane runs, use `--random-circuit` to avoid optimizing PQC weights during preprocessing, and prefer precomputing `.npy` feature maps instead of on-the-fly `tf.data` quanv.

10.6 How to render diagrams locally

- Mermaid blocks are included above; to render them as images for reports, either:
	- Use the Mermaid Live Editor: https://mermaid.live and paste the diagram source.
	- Use `mmdc` (Mermaid CLI) to convert `.mmd` files to PNG/SVG.
	- Use VS Code extension "Markdown Preview Enhanced" or other Mermaid-enabled renderers.

10.7 Example experiment recipe (reproducible)

1. Create a virtualenv and install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

2. Precompute features (trainable PQC):

```bash
python -m preprocess --raw-dir /path/to/dataset --out-dir ./data/quanv --n-qubits 4 --n-layers 3
```

3. Train model on precomputed features:

```bash
python -m train --data-dir ./data/quanv --model-out ./models/qcnn.keras --epochs 30 --batch-size 32
```

4. Evaluate:

```bash
python -m evaluate --data-dir ./data/quanv --model ./models/qcnn.keras --out-csv ./results/preds.csv
```

10.8 Notes on producing publication-quality figures

- Export Mermaid diagrams as SVG and include them in LaTeX or Markdown reports for crisp vector graphics.
- For model architecture figures, consider exporting layer-wise shapes and parameter counts from Keras with `model.summary()` and using plotting utilities (e.g., `plot_model`) for diagrams.


