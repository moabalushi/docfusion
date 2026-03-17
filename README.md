# DocFusion (CodeStacker 2026) - OCR + Receipt Field Extraction

> **Important:** This repo does **not** include large model weights.  
> Before running training, prediction, or the Streamlit UI, **download and extract the models**
> as described in `models/README.md` so that you have:
> - `models/hf_cache/`
> - `models/layoutlmv3-base/`

This repo implements a “document understanding” pipeline for receipts:

1. Run OCR to turn a receipt image into `words` + `bboxes` (token-level geometry).
2. Train (or load) a LayoutLMv3-based extraction model.
3. Predict structured fields: `vendor`, `date`, `total`.

You can run the pipeline either via a CLI (`python run.py ...`) or via a Streamlit UI (`streamlit run dashboard.py`). There is also a Dockerfile.GPU container workflow.

## Tech stack (what we use)

- **PyTorch** (`torch`, `torchvision`): backbone for the LayoutLMv3 token-classification model and training loop.
- **Transformers** (`transformers`, `accelerate`): Hugging Face LayoutLMv3 model and tokenizer, GPU-friendly inference.
- **DocTR** (`python-doctr[viz]`): deep-learning OCR engine to turn receipt images into words + bounding boxes.
- **Pillow** (`Pillow`): image I/O and drawing colored boxes for visualization.
- **scikit-learn**: evaluation metrics (e.g., precision/recall/F1) during model training.
- **pandas**: tabular debug views in the Streamlit dashboard (line-level votes, total candidates).
- **Streamlit**: lightweight web UI for uploading receipts and visualizing extracted fields.
- **Utility libs**: `numpy`, `tqdm`, `python-dateutil`, `dateparser` for numeric processing, progress bars, and robust date parsing.

## Requirements (Python / GPU / Docker)

- **Python**: **Python 3.13+** (see `pyproject.toml`).
- **NVIDIA GPU (local Python)**:
  - Install an **NVIDIA driver** (if you don't already have one) compatible with your GPU.
  - Install **CUDA-enabled PyTorch wheels** (PyPI often installs CPU-only PyTorch by default).
  - Use the PyTorch selector at `https://pytorch.org/get-started/locally/` and install `torch`/`torchvision` from the correct CUDA index URL for your CUDA version.
- **NVIDIA GPU (Docker)**:
  - Host needs an NVIDIA driver.
  - Docker must support GPU passthrough (e.g. Docker Desktop with GPU support / NVIDIA Container Toolkit).
  - Run containers with `--gpus all`.

## What’s in the codebase

- Pipeline entrypoint (CLI): `run.py`
- CLI commands: `src/docfusion/cli.py` (subcommands `train` and `predict`)
- Core pipeline: `src/docfusion/pipeline/runner.py`
  - `DocumentPipeline.train(...)`: runs OCR on training docs, builds a training dataset, trains the extraction model, and writes outputs to `work_dir`.
  - `DocumentPipeline.predict(...)`: runs OCR on test docs, runs extraction per document, and writes predictions as JSONL.
- Streamlit UI: `dashboard.py`
  - Upload a receipt image, run OCR + extraction, and visualize predicted boxes on the image.

## Architecture (end-to-end flow)

### Training (`docfusion train`)

1. Load training records from `train_dir/train.jsonl`.
2. OCR step:
   - `run_ocr_on_records(...)` generates `_ocr_words` and `_ocr_bboxes` for each record.
   - Results are cached under `OCR_CACHE_ROOT / "train"`.
3. Build cleaned training records:
   - `build_cleaned_records(records)` normalizes fields and formats the dataset for the model.
4. Compute EDA-style training stats and write `pipeline_stats.json` to `work_dir`.
5. Train extraction model:
   - Load LayoutLMv3 tokenizer from a local base path (`get_layoutlmv3_base_path()`).
   - Build an extraction dataset from OCR outputs (`build_extraction_dataset(...)`).
   - Train with `train_extraction_model(...)` and write artifacts into `work_dir/extraction_model`.

### Prediction (`docfusion predict`)

1. Load test records from `data_dir/test.jsonl`.
2. OCR step:
   - `run_ocr_on_records(...)` writes `_ocr_words` and `_ocr_bboxes` for each test record (cached under `OCR_CACHE_ROOT / "test"`).
3. For each record:
   - Load the receipt image (if available) to get image dimensions.
   - Call `predict_single_document(...)`:
     - Trim bboxes to match the number of words.
     - Group words into line-level structures.
     - Run the extraction model (`model.extract(...)`).
4. Write predictions JSONL to `out_path`:
   - Each record includes `id`, `vendor`, `date`, `total`, and `is_forged` (set to `0` by the pipeline).

## Local Setup

From the `ML` folder:

```bash
pip install -U pip
pip install -e .
```

Optional: install dashboard dependencies:

```bash
pip install -e ".[dashboard]"
```

Note: the project requires a relatively modern Python (`>=3.13`) and PyTorch. If you need GPU acceleration locally, make sure you install the CUDA-enabled PyTorch wheels.

## Running Locally (CLI)

### Train

```bash
python run.py train --train-dir dummy_data/train --work-dir work/pipeline
```

### Predict

```bash
python run.py predict \
  --model-dir work/pipeline/extraction_model \
  --data-dir dummy_data/test \
  --output work/predictions.jsonl
```

## Running the UI (Streamlit)

The UI lives in `dashboard.py` and is started with Streamlit.

```bash
streamlit run dashboard.py
```

An example hosted demo of the Streamlit dashboard may be available at:

- [`https://rihal-codestacker.s3.us-east-1.amazonaws.com/Rihal.html`](https://rihal-codestacker.s3.us-east-1.amazonaws.com/Rihal.html)

In the UI:

- Upload an image (`.jpg/.jpeg/.png`).
- The app runs OCR, then extraction, then renders:
  - highlighted fields (blue vendor, green date, amber total)
  - extracted field text
  - optional debug tables (line-level results and candidate totals)

## Docker


### GPU Docker image (`Dockerfile.gpu`)

`Dockerfile.gpu` builds a CUDA-enabled PyTorch environment (via the PyTorch CUDA wheel index) and expects you to run the container with GPU access.

1. Build:

```bash
docker build -f Dockerfile.gpu -t docfusion:gpu .
```

2. Run with NVIDIA GPUs:

```bash
docker run --rm --gpus all docfusion:gpu
```

3. Example: train with GPU (outputs mounted to host):

```bash
docker run --rm --gpus all -v "%cd%\\work_docker:/app/work" docfusion:gpu \
  python run.py train --train-dir dummy_data/train --work-dir work/pipeline
```

4. Example: predict with GPU:

```bash
docker run --rm --gpus all -v "%cd%\\work_docker:/app/work" docfusion:gpu \
  python run.py predict \
    --model-dir work/pipeline/extraction_model \
    --data-dir dummy_data/test \
    --output work/predictions.jsonl
```

## Data formats (expected inputs)

The pipeline expects JSONL files with record objects like:

- Training: `train_dir/train.jsonl`
- Prediction: `data_dir/test.jsonl`

During OCR, the pipeline augments records with:

- `_ocr_words`
- `_ocr_bboxes`

For prediction, records should reference an image path (the pipeline uses `rec.get("image_path")`).

## Troubleshooting

- Missing LayoutLMv3 base files: the pipeline checks `layoutlmv3_base_available()` and raises if the base isn’t present. Ensure required model assets exist under the configured local base path.
- OCR producing no text: `train` and `predict` will fail if OCR results are empty/missing for records.
- Streamlit model path: by default the UI loads `work/pipeline/extraction_model`. To override in production, set `DOCFUSION_MODEL_DIR` to your model directory.

