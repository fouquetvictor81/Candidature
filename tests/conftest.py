"""
Pytest configuration and shared fixtures for table detector tests.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Generator
from unittest.mock import MagicMock, patch

import pytest
import torch
from PIL import Image, ImageDraw


def _blank_image(width: int = 800, height: int = 1000, color: str = "white") -> Image.Image:
    """Return a plain PIL image (no table)."""
    return Image.new("RGB", (width, height), color=color)


def _invoice_image_with_table() -> Image.Image:
    """
    Synthetic invoice image that contains a visible table-like structure.
    The DETR model uses visual features, so this creates a realistic mock.
    """
    img = Image.new("RGB", (800, 1100), "white")
    draw = ImageDraw.Draw(img)

    draw.rectangle([50, 30, 750, 100], outline="black", width=2)  # header border
    draw.text((60, 50), "INVOICE #2024-001", fill="black")

    col_x = [60, 260, 460, 610, 750]  # column boundaries
    row_y = [200, 240, 280, 320, 360, 400]  # row boundaries
    for y in row_y:
        draw.line([(col_x[0], y), (col_x[-1], y)], fill="black", width=1)  # horizontal grid lines
    for x in col_x:
        draw.line([(x, row_y[0]), (x, row_y[-1])], fill="black", width=1)  # vertical grid lines

    draw.rectangle([60, 200, 750, 240], fill="#CCCCCC", outline="black")  # header row background
    for i, header in enumerate(["Description", "Qty", "Unit Price", "Total"]):
        draw.text((col_x[i] + 5, 215), header, fill="black")

    items = [
        ("Consulting services", "2", "500.00", "1000.00"),
        ("Software license", "1", "299.00", "299.00"),
        ("Support package", "12", "50.00", "600.00"),
        ("Training session", "3", "200.00", "600.00"),
    ]
    for row_idx, item in enumerate(items):
        y_start = row_y[row_idx + 1]
        for col_idx, text in enumerate(item):
            draw.text((col_x[col_idx] + 5, y_start + 5), text, fill="black")

    return img


def _bank_statement_with_table() -> Image.Image:
    """
    Synthetic bank statement image with a transaction table.
    """
    img = Image.new("RGB", (850, 1200), "white")
    draw = ImageDraw.Draw(img)

    draw.rectangle([0, 0, 850, 80], fill="#003366")  # bank header background
    draw.text((20, 25), "BANK STATEMENT - Account ending 4321", fill="white")

    col_x = [40, 160, 320, 510, 700, 840]  # column boundaries
    row_y = [160, 200, 240, 280, 320, 360, 400, 440]  # row boundaries

    for y in row_y:
        draw.line([(col_x[0], y), (col_x[-1], y)], fill="#666666", width=1)  # horizontal grid lines
    for x in col_x:
        draw.line([(x, row_y[0]), (x, row_y[-1])], fill="#666666", width=1)  # vertical grid lines

    draw.rectangle([40, 160, 840, 200], fill="#E0E8F0", outline="#999999")  # header row background
    for i, h in enumerate(["Date", "Description", "Ref", "Debit", "Credit", "Balance"]):
        draw.text((col_x[i] + 4, 174), h, fill="#003366")

    transactions = [
        ("01/12", "Direct Debit - Rent", "DD001", "1200.00", "", "3500.00"),
        ("03/12", "Salary", "CR001", "", "5000.00", "8500.00"),
        ("05/12", "Online Purchase", "POS22", "89.99", "", "8410.01"),
        ("07/12", "ATM Withdrawal", "ATM01", "200.00", "", "8210.01"),
        ("10/12", "Transfer In", "TR005", "", "750.00", "8960.01"),
        ("15/12", "Utility Bill", "DD002", "145.50", "", "8814.51"),
    ]
    for r_idx, tx in enumerate(transactions):
        y_start = row_y[r_idx + 1]
        for c_idx, text in enumerate(tx):
            draw.text((col_x[c_idx] + 4, y_start + 5), text, fill="black")

    return img


def _corrupt_image_bytes() -> bytes:
    """Return bytes that are not a valid image."""
    return b"THIS IS NOT AN IMAGE FILE - CORRUPT DATA %$#@!"


def _build_mock_outputs(
    num_detections: int = 1,
    score: float = 0.92,
    label_id: int = 0,
) -> MagicMock:
    """Build a minimal mock of DETR model outputs."""
    outputs = MagicMock()
    outputs.logits = torch.zeros((1, 100, 3))  # raw class logits (unused, post-process is mocked)
    outputs.pred_boxes = torch.zeros((1, 100, 4))  # raw box predictions (unused, post-process is mocked)
    return outputs


def _build_post_process_result(
    num_detections: int = 1,
    score: float = 0.92,
    label_id: int = 0,
    box: list = None,
):
    """Return the structure expected from post_process_object_detection."""
    if box is None:
        box = [100.0, 150.0, 700.0, 450.0]  # default box covering most of the image

    scores = torch.tensor([score] * num_detections)
    labels = torch.tensor([label_id] * num_detections)
    boxes = torch.tensor([box] * num_detections, dtype=torch.float32)

    return [{"scores": scores, "labels": labels, "boxes": boxes}]


@pytest.fixture(scope="session")
def invoice_image() -> Image.Image:
    """A synthetic invoice image with a table."""
    return _invoice_image_with_table()


@pytest.fixture(scope="session")
def bank_statement_image() -> Image.Image:
    """A synthetic bank statement image with a transaction table."""
    return _bank_statement_with_table()


@pytest.fixture(scope="session")
def blank_image() -> Image.Image:
    """A plain white image with no tables."""
    return _blank_image()


@pytest.fixture
def invoice_image_path(tmp_path: Path, invoice_image: Image.Image) -> Path:
    """Save the synthetic invoice to a temp file and return the path."""
    p = tmp_path / "invoice.png"
    invoice_image.save(p)
    return p


@pytest.fixture
def bank_statement_path(tmp_path: Path, bank_statement_image: Image.Image) -> Path:
    """Save the synthetic bank statement to a temp file and return the path."""
    p = tmp_path / "bank_statement.png"
    bank_statement_image.save(p)
    return p


@pytest.fixture
def blank_image_path(tmp_path: Path, blank_image: Image.Image) -> Path:
    """Save the blank image to a temp file and return the path."""
    p = tmp_path / "blank.png"
    blank_image.save(p)
    return p


@pytest.fixture
def corrupt_image_path(tmp_path: Path) -> Path:
    """Write corrupt bytes to a .png file and return its path."""
    p = tmp_path / "corrupt.png"
    p.write_bytes(_corrupt_image_bytes())
    return p


@pytest.fixture
def mock_detector_with_tables(monkeypatch):
    """
    Returns a TableDetector whose model is mocked to detect ONE table.
    No network call is made.
    """
    from src.table_detector import TableDetector

    detector = TableDetector(confidence_threshold=0.5)

    mock_extractor = MagicMock()
    mock_model = MagicMock()

    mock_extractor.return_value = {"pixel_values": torch.zeros(1, 3, 800, 800)}
    mock_extractor.post_process_object_detection.return_value = (
        _build_post_process_result(num_detections=1, score=0.92)
    )

    mock_model.return_value = _build_mock_outputs()  # model forward pass output

    detector._extractor = mock_extractor
    detector._model = mock_model

    return detector


@pytest.fixture
def mock_detector_no_tables(monkeypatch):
    """
    Returns a TableDetector whose model is mocked to return ZERO detections.
    """
    from src.table_detector import TableDetector

    detector = TableDetector(confidence_threshold=0.5)

    mock_extractor = MagicMock()
    mock_model = MagicMock()

    mock_extractor.return_value = {"pixel_values": torch.zeros(1, 3, 800, 800)}
    mock_extractor.post_process_object_detection.return_value = [
        {
            "scores": torch.tensor([]),  # empty – nothing passed the threshold
            "labels": torch.tensor([]),
            "boxes": torch.zeros((0, 4)),
        }
    ]
    mock_model.return_value = _build_mock_outputs(num_detections=0)

    detector._extractor = mock_extractor
    detector._model = mock_model

    return detector


@pytest.fixture
def mock_detector_multiple_tables():
    """
    Returns a TableDetector whose model detects TWO tables (e.g. a rotated one).
    """
    from src.table_detector import TableDetector

    detector = TableDetector(confidence_threshold=0.5)

    mock_extractor = MagicMock()
    mock_model = MagicMock()

    mock_extractor.return_value = {"pixel_values": torch.zeros(1, 3, 800, 800)}
    mock_extractor.post_process_object_detection.return_value = [
        {
            "scores": torch.tensor([0.95, 0.88]),
            "labels": torch.tensor([0, 1]),  # table + table rotated
            "boxes": torch.tensor(
                [[50.0, 100.0, 600.0, 400.0], [50.0, 450.0, 600.0, 700.0]]
            ),
        }
    ]
    mock_model.return_value = _build_mock_outputs(num_detections=2)

    detector._extractor = mock_extractor
    detector._model = mock_model

    return detector
