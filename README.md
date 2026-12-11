# CEMCLRN-Final-Machine-Project-Group-8
# Automated Sorting Scanner

**CEMCLRN Machine Project, Group 8** · De La Salle University – Manila · Term 1, A.Y. 2025-2026

A two-tier active-learning image classification system for automated sorting and object recognition. A lightweight model runs locally on a webcam client (Tier 1), and a FastAPI server (Tier 2) collects uncertain images, retrains the model, and publishes versioned checkpoints that the client can pull at runtime.

## Why this project

Sorting scanners (smart recycling bins, desktop inventory scanners) struggle with unfamiliar, occluded, or poorly lit items. Streaming every frame to a server wastes bandwidth and adds latency, while a frozen edge model can never learn new items. This project:

- runs inference **locally** on the edge (no video streaming),
- sends **only low-confidence or human-labeled frames** to the server,
- **retrains** on the growing dataset and serves **versioned ONNX models** back to the client, with no restart needed.

## Architecture

```mermaid
flowchart LR
  subgraph T1["Tier 1: edge client (scanner.py)"]
    A[Camera capture + center ROI] --> B[Preprocess 224x224]
    B --> C[ONNX inference]
    C --> D{Confidence below 0.70?}
  end
  subgraph T2["Tier 2: FastAPI server"]
    E[POST /ingest] --> F[POST /train]
    F --> G[ONNX export + registry.json]
    G --> H[GET /model/latest, /model/download/N]
  end
  D -- "flagged JPEG + confidence" --> E
  H -- "model_vN.onnx" --> C
```

| Tier | Files | Responsibilities |
|------|-------|------------------|
| Tier 1: Edge / mobile client | `tier1_edge/scanner.py` | Captures webcam frames, crops a center ROI, runs local ONNX inference, flags uncertain frames, pulls updated models |
| Tier 2: Cloud / edge server | `tier2_server/main.py`, `tier2_server/trainer.py` | Ingests images into the dataset, fine-tunes MobileNetV2, tracks metrics, serves versioned models |

## Project structure

```
automated-sorting-scanner/
├── capture_data.py            # Webcam tool to collect the initial dataset
├── tier1_edge/
│   ├── scanner.py             # Real-time inference client
│   └── models/                # Locally cached .onnx models
└── tier2_server/
    ├── main.py                # FastAPI app (ingest, train, registry endpoints)
    ├── trainer.py             # Transfer learning + ONNX export
    ├── dataset/
    │   ├── train/<class>/     # Training images (ImageFolder layout)
    │   └── val/<class>/       # Validation images
    ├── flagged/               # Unlabeled low-confidence captures
    └── registry/              # model_vN.onnx files + registry.json
```

## Requirements

- Python 3.11 or 3.12
- A webcam
- (Optional) An NVIDIA GPU for faster training on Tier 2. The edge client runs on CPU only.

Install the dependencies:

```bash
python -m venv venv
# Windows:   venv\Scripts\activate
# macOS/Linux: source venv/bin/activate

pip install opencv-python numpy requests onnxruntime \
            fastapi uvicorn python-multipart \
            torch torchvision onnx
```

> Run every command below **from the repository root**, since all paths are relative to it.

## Quick start

### 1. Collect the initial dataset

```bash
python capture_data.py
```

Enter a class name (e.g. `bottle`), then press **SPACE** to capture. The first 20 images go to `dataset/train/<class>/` and the next 5 to `dataset/val/<class>/`. Press **q** to quit. Repeat for each class (the paper uses `bottle`, `calculator`, and `watch`).

### 2. Train the baseline model (v1)

```bash
python -m tier2_server.trainer
```

This fine-tunes MobileNetV2, exports `registry/model_v1.onnx`, and writes the first entry to `registry/registry.json`.

### 3. Start the Tier 2 server

```bash
uvicorn tier2_server.main:app --host 0.0.0.0 --port 8000
```

Interactive API docs are available at `http://127.0.0.1:8000/docs`.

### 4. Run the Tier 1 scanner

```bash
python tier1_edge/scanner.py
```

On startup the client contacts the server, downloads the newest model, and opens the live camera view. If the client runs on a different machine, set `SERVER_URL` at the top of `scanner.py` to the server's IP address.

**Controls**

| Key | Action |
|-----|--------|
| `s` | Send the current frame to Tier 2 with a ground-truth label (typed in the terminal) |
| `u` | Pull the latest model from Tier 2 and hot-reload it |
| `q` | Quit |

The overlay shows `v<version> | <label>: <confidence>% | <latency>ms`. The ROI box is green when confidence is at or above 70% and red when below. Low-confidence frames are auto-uploaded (unlabeled) at most once every 5 seconds.

### 5. Close the active-learning loop

1. Flag hard frames with `s` (labeled) or let the scanner auto-flag them.
2. Retrain the model:
   ```bash
   curl -X POST "http://127.0.0.1:8000/train?epochs=5"
   ```
3. Press `u` in the scanner to load the new version with no downtime.

Labeled uploads go straight into `dataset/train/<label>/`. Unlabeled ones are saved in `flagged/` and must be reviewed and moved into the right class folder by hand before they are used for training.

## API reference (Tier 2)

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/ingest` | Multipart upload: `file` (JPEG), `confidence` (float), optional `label`. Labeled images go to `dataset/train/<label>/`, unlabeled ones to `flagged/`. Filenames are prefixed with a millisecond timestamp. |
| `POST` | `/train?epochs=5` | Runs transfer learning on the current dataset, exports ONNX, and appends a registry entry. |
| `GET` | `/model/latest` | Returns the newest `registry.json` entry (version, filename, classes, validation accuracy, sample count, training time). |
| `GET` | `/model/download/{version}` | Streams `model_v{version}.onnx` to the client. |

Example registry entry:

```json
{
  "version": 1,
  "filename": "model_v1.onnx",
  "classes": ["bottle", "calculator", "watch"],
  "val_accuracy": 1.0,
  "train_samples": 60,
  "train_time_sec": 9.0,
  "timestamp": "2026-11-29 18:10:22"
}
```

## Methodology

**Edge preprocessing.** The client crops a centered square ROI (half the smaller frame dimension), resizes it to 224 × 224, converts BGR to RGB, and normalizes with ImageNet statistics (μ = [0.485, 0.456, 0.406], σ = [0.229, 0.224, 0.225]). Latency is timed with `time.perf_counter()`.

**Training.** Tier 2 uses transfer learning on a pre-trained **MobileNetV2**:

- Feature layers (`model.features`) are frozen, and only the final linear layer (`classifier[1]`) is replaced and trained.
- Optimizer: Adam (lr = 0.003), loss: cross-entropy, batch size 16, default 5 epochs.
- Training augmentation: random resized crop (scale 0.75–1.0), horizontal flip, rotation (±15°), and color jitter (brightness ±0.3, contrast ±0.3, saturation ±0.2).
- Validation images are only resized and normalized.
- The trained model is exported with `torch.onnx.export` and registered with an incremented version number.

## Results summary

Measured on a Ryzen 7 / 32 GB RAM / RTX 3060 Windows workstation (Python 3.12). See the project paper for the full evaluation.

| Metric | Result |
|--------|--------|
| Baseline dataset | 3 classes, 60 train / 15 val images |
| v1 training + export time | 9.0 s |
| v1 validation accuracy | 100% (small, controlled validation set) |
| Edge inference latency (ONNX Runtime, CPU) | Avg 5.84 ms · Min 2.70 ms · Max 34.45 ms |
| Model hot-reload time | about 0.11 s, no application downtime |
| Network usage during normal scanning | Near zero (only flagged JPEGs and model downloads) |

## Adding a new class

1. Run `python capture_data.py` and enter the new class name. This creates **both** `train/<class>` and `val/<class>` folders.
2. Retrain with `POST /train`, then press `u` on the scanner.

If you add a class only through `/ingest` labels, it will exist in `train/` but not in `val/`. The validation set will then have fewer classes than the training set, and the reported `val_accuracy` becomes meaningless. Add at least a few images under `dataset/val/<class>/` first.

## Known limitations

- The validation set is small and captured under consistent indoor lighting, so a 100% score does not guarantee generalization.
- Unlabeled flagged images need manual review before they can be used for training.
- Training runs synchronously inside the `/train` request, so the request blocks until it finishes.
- Model files, datasets, and flagged images are excluded from Git via `.gitignore`. Re-create them with the Quick start steps.

## Group Members

| Name | Section |
|------|---------|
| Bueno, Jonathan R. | S03 |
| Dela Cruz, Louiz Alfredo DV. | S03 |
| Garzon, Harrison Martin | S03 |
| Solomon, Adonis Mikel B. | S03 |

Submitted to **Dr. Ann Franchesca Laguna**
