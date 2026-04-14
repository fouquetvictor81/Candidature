"""
Test suite for TableDetector.

Scenarios covered
-----------------
Unit tests (mocked model – fast, no network):
  1.  Invoice with one table detected
  2.  Bank statement with one table detected
  3.  Bank statement with multiple tables (table + rotated table)
  4.  Document with no tables detected
  5.  Confidence threshold filtering
  6.  Prediction from PIL Image directly (no file path)
  7.  Batch prediction on mixed inputs
  8.  Lazy model loading (model loaded on first call)

Error-handling tests:
  9.  File not found
  10. Corrupt / unreadable image file
  11. Wrong type passed as image_source
  12. Batch prediction resilience (one bad image in batch)

DetectionResult / DetectedTable unit tests:
  13. has_tables flag reflects table list
  14. table_count property
  15. DetectedTable.area calculation
  16. DetectedTable label name mapping (rotated table)

Confidence-threshold tests:
  17. Threshold=0 keeps all detections
  18. Threshold=1 keeps no detections
  19. Boundary detection at exact threshold

Integration smoke test (skipped when HF unavailable):
  20. Real model loads and predicts without crashing (marked slow)
"""

from __future__ import annotations

import io
import sys
from pathlib import Path
from typing import List
from unittest.mock import MagicMock, patch

import pytest
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # make src importable

from src.table_detector import (
    LABEL_MAP,
    DetectedTable,
    DetectionResult,
    TableDetector,
)


class TestInvoiceTableDetection:
    def test_invoice_has_table(self, mock_detector_with_tables, invoice_image):
        result = mock_detector_with_tables.predict(invoice_image)
        assert result.has_tables is True

    def test_invoice_table_count(self, mock_detector_with_tables, invoice_image):
        result = mock_detector_with_tables.predict(invoice_image)
        assert result.table_count == 1

    def test_invoice_table_label(self, mock_detector_with_tables, invoice_image):
        result = mock_detector_with_tables.predict(invoice_image)
        assert result.tables[0].label == "table"

    def test_invoice_table_confidence_above_threshold(
        self, mock_detector_with_tables, invoice_image
    ):
        result = mock_detector_with_tables.predict(invoice_image)
        assert result.tables[0].confidence >= mock_detector_with_tables.confidence_threshold

    def test_invoice_table_bounding_box_keys(
        self, mock_detector_with_tables, invoice_image
    ):
        result = mock_detector_with_tables.predict(invoice_image)
        box = result.tables[0].box
        assert set(box.keys()) == {"xmin", "ymin", "xmax", "ymax"}

    def test_invoice_table_bounding_box_valid_coords(
        self, mock_detector_with_tables, invoice_image
    ):
        result = mock_detector_with_tables.predict(invoice_image)
        box = result.tables[0].box
        assert box["xmin"] < box["xmax"]  # left < right
        assert box["ymin"] < box["ymax"]  # top < bottom

    def test_invoice_path_stored_in_result(
        self, mock_detector_with_tables, invoice_image_path
    ):
        result = mock_detector_with_tables.predict(invoice_image_path)
        assert result.image_path == str(invoice_image_path)

    def test_invoice_no_error(self, mock_detector_with_tables, invoice_image):
        result = mock_detector_with_tables.predict(invoice_image)
        assert result.error is None


class TestBankStatementTableDetection:
    def test_bank_statement_has_table(
        self, mock_detector_with_tables, bank_statement_image
    ):
        result = mock_detector_with_tables.predict(bank_statement_image)
        assert result.has_tables is True

    def test_bank_statement_table_count(
        self, mock_detector_with_tables, bank_statement_image
    ):
        result = mock_detector_with_tables.predict(bank_statement_image)
        assert result.table_count == 1

    def test_bank_statement_via_path(
        self, mock_detector_with_tables, bank_statement_path
    ):
        result = mock_detector_with_tables.predict(bank_statement_path)
        assert result.has_tables is True
        assert result.image_path == str(bank_statement_path)


class TestMultipleTableDetection:
    def test_two_tables_detected(
        self, mock_detector_multiple_tables, bank_statement_image
    ):
        result = mock_detector_multiple_tables.predict(bank_statement_image)
        assert result.table_count == 2

    def test_rotated_table_label(
        self, mock_detector_multiple_tables, bank_statement_image
    ):
        result = mock_detector_multiple_tables.predict(bank_statement_image)
        labels = {t.label for t in result.tables}
        assert "table rotated" in labels

    def test_all_tables_above_threshold(
        self, mock_detector_multiple_tables, bank_statement_image
    ):
        result = mock_detector_multiple_tables.predict(bank_statement_image)
        threshold = mock_detector_multiple_tables.confidence_threshold
        assert all(t.confidence >= threshold for t in result.tables)


class TestNoTableDetection:
    def test_blank_image_no_table(self, mock_detector_no_tables, blank_image):
        result = mock_detector_no_tables.predict(blank_image)
        assert result.has_tables is False

    def test_blank_image_table_count_zero(self, mock_detector_no_tables, blank_image):
        result = mock_detector_no_tables.predict(blank_image)
        assert result.table_count == 0

    def test_blank_image_tables_list_empty(self, mock_detector_no_tables, blank_image):
        result = mock_detector_no_tables.predict(blank_image)
        assert result.tables == []

    def test_invoice_no_table_when_threshold_too_high(self, invoice_image):
        """With threshold=1.0 nothing should pass."""
        detector = TableDetector(confidence_threshold=1.0)
        mock_extractor = MagicMock()
        mock_extractor.return_value = {"pixel_values": torch.zeros(1, 3, 800, 800)}
        mock_extractor.post_process_object_detection.return_value = [
            {
                "scores": torch.tensor([]),  # threshold=1.0 filters everything
                "labels": torch.tensor([]),
                "boxes": torch.zeros((0, 4)),
            }
        ]
        detector._extractor = mock_extractor
        detector._model = MagicMock(return_value=MagicMock())
        result = detector.predict(invoice_image)
        assert result.has_tables is False


class TestConfidenceThreshold:
    def _detector_with_score(self, score: float, threshold: float) -> TableDetector:
        detector = TableDetector(confidence_threshold=threshold)
        mock_extractor = MagicMock()
        mock_extractor.return_value = {"pixel_values": torch.zeros(1, 3, 224, 224)}

        if score >= threshold:  # simulate DETR's internal threshold filtering
            mock_extractor.post_process_object_detection.return_value = [
                {
                    "scores": torch.tensor([score]),
                    "labels": torch.tensor([0]),
                    "boxes": torch.tensor([[10.0, 10.0, 200.0, 150.0]]),
                }
            ]
        else:
            mock_extractor.post_process_object_detection.return_value = [
                {
                    "scores": torch.tensor([]),  # below threshold – empty result
                    "labels": torch.tensor([]),
                    "boxes": torch.zeros((0, 4)),
                }
            ]

        detector._extractor = mock_extractor
        detector._model = MagicMock(return_value=MagicMock())
        return detector

    def test_high_confidence_detection_passes(self, blank_image):
        detector = self._detector_with_score(score=0.95, threshold=0.5)
        result = detector.predict(blank_image)
        assert result.has_tables is True

    def test_low_confidence_detection_filtered(self, blank_image):
        detector = self._detector_with_score(score=0.3, threshold=0.7)
        result = detector.predict(blank_image)
        assert result.has_tables is False

    def test_exact_threshold_kept(self, blank_image):
        """A score exactly equal to threshold should be kept by DETR post-process."""
        detector = self._detector_with_score(score=0.7, threshold=0.7)
        result = detector.predict(blank_image)
        assert result.has_tables is True


class TestPredictFromPILImage:
    def test_accepts_pil_image(self, mock_detector_with_tables, invoice_image):
        assert isinstance(invoice_image, Image.Image)
        result = mock_detector_with_tables.predict(invoice_image)
        assert result.has_tables is True

    def test_image_path_is_none_for_pil_input(
        self, mock_detector_with_tables, invoice_image
    ):
        result = mock_detector_with_tables.predict(invoice_image)
        assert result.image_path is None  # no file path when passing PIL directly

    def test_rgba_image_converted_to_rgb(self, mock_detector_with_tables):
        rgba_image = Image.new("RGBA", (200, 200), (255, 0, 0, 128))
        result = mock_detector_with_tables.predict(rgba_image)
        assert result.error is None  # RGB conversion should be transparent


class TestBatchPrediction:
    def test_batch_returns_list(
        self, mock_detector_with_tables, invoice_image, bank_statement_image
    ):
        results = mock_detector_with_tables.predict_batch(
            [invoice_image, bank_statement_image]
        )
        assert isinstance(results, list)
        assert len(results) == 2

    def test_batch_all_have_tables(
        self, mock_detector_with_tables, invoice_image, bank_statement_image
    ):
        results = mock_detector_with_tables.predict_batch(
            [invoice_image, bank_statement_image]
        )
        assert all(r.has_tables for r in results)

    def test_batch_resilient_to_one_bad_path(
        self, mock_detector_with_tables, invoice_image
    ):
        results = mock_detector_with_tables.predict_batch(
            [invoice_image, Path("/non/existent/file.png")]
        )
        assert len(results) == 2
        assert results[0].has_tables is True
        assert results[1].error is not None  # bad path recorded as error, not raised

    def test_empty_batch_returns_empty_list(self, mock_detector_with_tables):
        results = mock_detector_with_tables.predict_batch([])
        assert results == []


class TestLazyModelLoading:
    def test_model_not_loaded_on_init(self):
        detector = TableDetector()
        assert not detector.is_loaded  # model should not be fetched at construction

    def test_model_loaded_after_predict(self, mock_detector_with_tables, invoice_image):
        assert mock_detector_with_tables.is_loaded  # fixture pre-sets the model

    def test_model_loaded_only_once(self, mock_detector_with_tables, invoice_image):
        """Multiple predictions should not reload the model."""
        initial_model = mock_detector_with_tables._model
        mock_detector_with_tables.predict(invoice_image)
        mock_detector_with_tables.predict(invoice_image)
        assert mock_detector_with_tables._model is initial_model  # same object reference


class TestFileNotFoundError:
    def test_missing_file_raises(self):
        detector = TableDetector()
        with pytest.raises(FileNotFoundError, match="Image not found"):
            detector.predict("/tmp/does_not_exist_xyz.png")

    def test_missing_file_path_object_raises(self):
        detector = TableDetector()
        with pytest.raises(FileNotFoundError):
            detector.predict(Path("/tmp/does_not_exist_xyz.png"))


class TestCorruptImageError:
    def test_corrupt_image_raises_value_error(self, corrupt_image_path):
        detector = TableDetector()
        with pytest.raises(ValueError, match="Cannot open image"):
            detector.predict(corrupt_image_path)  # error before inference


class TestWrongInputType:
    def test_integer_raises_type_error(self):
        detector = TableDetector()
        with pytest.raises(TypeError):
            detector.predict(42)  # type: ignore

    def test_none_raises_type_error(self):
        detector = TableDetector()
        with pytest.raises(TypeError):
            detector.predict(None)  # type: ignore

    def test_dict_raises_type_error(self):
        detector = TableDetector()
        with pytest.raises(TypeError):
            detector.predict({"image": "data"})  # type: ignore


class TestBatchResilience:
    def test_all_invalid_batch(self):
        detector = TableDetector()
        results = detector.predict_batch(
            [
                Path("/non/existent/a.png"),
                Path("/non/existent/b.png"),
            ]
        )
        assert len(results) == 2
        assert all(r.error is not None for r in results)  # every item has an error

    def test_mixed_valid_invalid_batch(
        self, mock_detector_with_tables, invoice_image
    ):
        results = mock_detector_with_tables.predict_batch(
            [invoice_image, Path("/missing/file.png")]
        )
        assert results[0].error is None  # valid image – no error
        assert results[1].error is not None  # missing file – error captured


class TestDetectionResultProperties:
    def test_has_tables_true_when_tables_present(self):
        table = DetectedTable(
            label="table",
            confidence=0.9,
            box={"xmin": 10, "ymin": 10, "xmax": 200, "ymax": 150},
        )
        result = DetectionResult(image_path="test.png", tables=[table])
        assert result.has_tables is True

    def test_has_tables_false_when_empty(self):
        result = DetectionResult(image_path="test.png", tables=[])
        assert result.has_tables is False

    def test_table_count_matches_list_length(self):
        tables = [
            DetectedTable("table", 0.9, {"xmin": 0, "ymin": 0, "xmax": 100, "ymax": 50}),
            DetectedTable("table rotated", 0.85, {"xmin": 0, "ymin": 60, "xmax": 100, "ymax": 120}),
        ]
        result = DetectionResult(image_path=None, tables=tables)
        assert result.table_count == 2

    def test_detected_table_area(self):
        table = DetectedTable(
            label="table",
            confidence=0.9,
            box={"xmin": 0.0, "ymin": 0.0, "xmax": 100.0, "ymax": 50.0},
        )
        assert table.area == pytest.approx(5000.0)  # 100 * 50

    def test_detected_table_repr(self):
        table = DetectedTable(
            label="table",
            confidence=0.9,
            box={"xmin": 0, "ymin": 0, "xmax": 100, "ymax": 50},
        )
        assert "table" in repr(table)
        assert "90.00%" in repr(table)

    def test_label_map_contains_both_labels(self):
        assert 0 in LABEL_MAP
        assert 1 in LABEL_MAP
        assert LABEL_MAP[0] == "table"
        assert LABEL_MAP[1] == "table rotated"


class TestThresholdEdgeCases:
    def test_threshold_zero_keeps_all(self, invoice_image):
        """threshold=0 should keep all scores >= 0."""
        detector = TableDetector(confidence_threshold=0.0)
        mock_extractor = MagicMock()
        mock_extractor.return_value = {"pixel_values": torch.zeros(1, 3, 224, 224)}
        mock_extractor.post_process_object_detection.return_value = [
            {
                "scores": torch.tensor([0.1, 0.5, 0.9]),
                "labels": torch.tensor([0, 0, 1]),
                "boxes": torch.tensor(
                    [
                        [0.0, 0.0, 50.0, 50.0],
                        [0.0, 60.0, 50.0, 110.0],
                        [0.0, 120.0, 50.0, 170.0],
                    ]
                ),
            }
        ]
        detector._extractor = mock_extractor
        detector._model = MagicMock(return_value=MagicMock())
        result = detector.predict(invoice_image)
        assert result.table_count == 3  # all three should be kept

    def test_default_confidence_threshold(self):
        detector = TableDetector()
        assert detector.confidence_threshold == 0.7

    def test_custom_confidence_threshold_stored(self):
        detector = TableDetector(confidence_threshold=0.85)
        assert detector.confidence_threshold == 0.85


def pytest_addoption(parser):
    """Add --run-integration CLI flag."""
    try:
        parser.addoption(
            "--run-integration",
            action="store_true",
            default=False,
            help="Run integration tests that download the real HF model.",
        )
    except ValueError:
        pass  # option already registered by another plugin


@pytest.fixture
def run_integration(request):
    return request.config.getoption("--run-integration", default=False)


@pytest.mark.slow
class TestRealModelIntegration:
    """
    Downloads the real HuggingFace model.
    Run with: pytest --run-integration -m slow
    Requires internet access and ~500 MB disk space.
    """

    def test_real_model_loads(self, run_integration):
        if not run_integration:
            pytest.skip("Pass --run-integration to run this test.")
        detector = TableDetector()
        assert not detector.is_loaded
        detector._load_model()
        assert detector.is_loaded

    def test_real_model_predicts_invoice(self, run_integration, invoice_image):
        if not run_integration:
            pytest.skip("Pass --run-integration to run this test.")
        detector = TableDetector(confidence_threshold=0.5)
        result = detector.predict(invoice_image)
        assert isinstance(result, DetectionResult)
        assert result.error is None

    def test_real_model_predicts_bank_statement(
        self, run_integration, bank_statement_image
    ):
        if not run_integration:
            pytest.skip("Pass --run-integration to run this test.")
        detector = TableDetector(confidence_threshold=0.5)
        result = detector.predict(bank_statement_image)
        assert isinstance(result, DetectionResult)
        assert result.error is None
