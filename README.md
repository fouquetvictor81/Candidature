# Table Detector – Document Table Detection with DETR

A Python library that detects tables in invoice and bank statement images using the
pre-trained transformer model
[TahaDouaji/detr-doc-table-detection](https://huggingface.co/TahaDouaji/detr-doc-table-detection).

---

## Table of Contents

- [Overview](#overview)
- [Project Structure](#project-structure)
- [Requirements](#requirements)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [API Reference](#api-reference)
- [Running the Tests](#running-the-tests)
- [Test Scenarios](#test-scenarios)
- [Contributing](#contributing)

---

## Overview

`TableDetector` wraps the DETR (DEtection TRansformer) model fine-tuned on document
images. It can:

- Detect **standard tables** and **rotated tables** in any document image.
- Accept input as a **file path** (`str` or `pathlib.Path`) or a **PIL `Image`** object.
- Return structured `DetectionResult` objects containing bounding boxes, labels, and
  confidence scores for every detected table.
- Process images **individually** or in **batches**.

---

## Project Structure

```
table_detector/
├── src/
│   ├── __init__.py
│   └── table_detector.py      # Core TableDetector class
├── tests/
│   ├── conftest.py            # Shared fixtures & image builders
│   └── test_table_detector.py # Full pytest test suite (20 scenarios)
├── requirements.txt
├── pytest.ini
└── README.md
```

---

## Requirements

| Dependency     | Minimum version |
|----------------|-----------------|
| Python         | 3.9+            |
| PyTorch        | 2.0.0           |
| Transformers   | 4.35.0          |
| Pillow         | 10.0.0          |
| pytest         | 7.4.0           |
| pytest-cov     | 4.1.0           |

> **Note:** The first call to `TableDetector.predict()` will automatically download the
> model weights from HuggingFace (~500 MB). Subsequent calls use the local cache.

---

## Installation

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/table-detector.git
cd table-detector

# 2. Create and activate a virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate       # Linux / macOS
.venv\Scripts\activate          # Windows

# 3. Install dependencies
pip install -r requirements.txt
```

---

## Quick Start

### Predict from a file path

```python
from src.table_detector import TableDetector

detector = TableDetector(confidence_threshold=0.7)

result = detector.predict("invoice.png")

if result.has_tables:
    print(f"Found {result.table_count} table(s):")
    for table in result.tables:
        print(f"  {table.label}  confidence={table.confidence:.2%}  box={table.box}")
else:
    print("No tables found.")
```

### Predict from a PIL Image

```python
from PIL import Image
from src.table_detector import TableDetector

image = Image.open("bank_statement.jpg")
detector = TableDetector()
result = detector.predict(image)
print(result)
```

### Batch prediction

```python
from pathlib import Path
from src.table_detector import TableDetector

detector = TableDetector()
paths = list(Path("documents/").glob("*.png"))
results = detector.predict_batch(paths)

for r in results:
    print(r.image_path, "→", r.table_count, "table(s)")
```

### Sample output

```
DetectionResult(image='invoice.png', tables=1, has_tables=True)
  DetectedTable(label='table', confidence=92.34%, box={'xmin': 60.0, 'ymin': 200.0, 'xmax': 750.0, 'ymax': 400.0})
```

---

## API Reference

### `TableDetector`

```python
TableDetector(
    model_name: str = "TahaDouaji/detr-doc-table-detection",
    confidence_threshold: float = 0.7,
    device: Optional[str] = None,   # "cpu" | "cuda" | None (auto-detect)
)
```

| Method | Description |
|--------|-------------|
| `predict(image_source)` | Detect tables in a single image. Returns `DetectionResult`. |
| `predict_batch(image_sources)` | Detect tables in a list of images. Returns `List[DetectionResult]`. |
| `is_loaded` | `True` if the model has been loaded into memory. |

### `DetectionResult`

| Attribute | Type | Description |
|-----------|------|-------------|
| `image_path` | `Optional[str]` | Path to the source image (None for PIL input). |
| `tables` | `List[DetectedTable]` | All detected tables above the confidence threshold. |
| `has_tables` | `bool` | Convenience flag: `True` when `table_count > 0`. |
| `table_count` | `int` | Number of detected tables. |
| `error` | `Optional[str]` | Set if an inference error occurred. |

### `DetectedTable`

| Attribute | Type | Description |
|-----------|------|-------------|
| `label` | `str` | `"table"` or `"table rotated"` |
| `confidence` | `float` | Detection confidence score (0–1). |
| `box` | `dict` | Bounding box: `{"xmin", "ymin", "xmax", "ymax"}` in pixels. |
| `area` | `float` | Computed bounding box area in pixels². |

### Exceptions raised by `predict()`

| Exception | When |
|-----------|------|
| `FileNotFoundError` | The given file path does not exist. |
| `ValueError` | The file exists but cannot be opened as an image. |
| `TypeError` | The argument is not a path or PIL Image. |

---

## Running the Tests

### Fast unit tests (mocked model – no internet required)

```bash
pytest
```

### With coverage report

```bash
pytest --cov=src --cov-report=term-missing
```

### Integration tests (real model download, ~500 MB)

```bash
pytest --run-integration -m slow -v
```

### Run only a specific test class

```bash
pytest tests/test_table_detector.py::TestInvoiceTableDetection -v
pytest tests/test_table_detector.py::TestBankStatementTableDetection -v
pytest tests/test_table_detector.py::TestErrorHandling -v
```

---

## Test Scenarios

The test suite covers **20 scenarios** across 9 categories:

| # | Category | Scenario |
|---|----------|----------|
| 1–8 | Invoice detection | Single table, confidence, bbox keys, path stored, no error |
| 9–11 | Bank statement detection | Single table, multiple tables, rotated table |
| 12–15 | No tables | Blank image, threshold too high |
| 16–19 | Confidence threshold | High/low score, boundary, defaults |
| 20–22 | PIL Image input | Accepts PIL, path=None, RGBA→RGB conversion |
| 23–26 | Batch prediction | List returned, all tables, resilience, empty batch |
| 27–29 | Model loading | Not loaded on init, loaded after predict, loaded once |
| 30–32 | Error handling | File not found, corrupt image, wrong type |
| 33–38 | Data classes | has_tables, table_count, area, repr, LABEL_MAP |
| 39 | Integration smoke | Real model loads and predicts (skipped by default) |

---

## Contributing

1. Fork the repository and create a feature branch.
2. Add tests for any new functionality.
3. Run `pytest` to ensure all tests pass.
4. Open a pull request with a clear description of the change.

---

*Documentation language: English (as per Dataleon convention).*
