"""
Table Detection Module using DETR (Detection Transformer).

Uses the pre-trained model: TahaDouaji/detr-doc-table-detection
to detect tables in invoice and bank document images.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Union

import torch
from PIL import Image
from transformers import AutoFeatureExtractor, AutoModelForObjectDetection

logger = logging.getLogger(__name__)

MODEL_NAME = "TahaDouaji/detr-doc-table-detection"

LABEL_MAP = {  # DETR label IDs for this model
    0: "table",
    1: "table rotated",
}


@dataclass
class DetectedTable:
    """Represents a detected table within a document image."""

    label: str
    confidence: float
    box: dict  # {"xmin": float, "ymin": float, "xmax": float, "ymax": float}

    @property
    def area(self) -> float:
        """Return the bounding box area in pixels²."""
        return (self.box["xmax"] - self.box["xmin"]) * (
            self.box["ymax"] - self.box["ymin"]
        )

    def __repr__(self) -> str:
        return (
            f"DetectedTable(label={self.label!r}, "
            f"confidence={self.confidence:.2%}, "
            f"box={self.box})"
        )


@dataclass
class DetectionResult:
    """Aggregated result for a single image prediction."""

    image_path: Optional[str]
    tables: List[DetectedTable] = field(default_factory=list)
    has_tables: bool = False
    error: Optional[str] = None

    def __post_init__(self) -> None:
        self.has_tables = len(self.tables) > 0  # derived from table list

    @property
    def table_count(self) -> int:
        return len(self.tables)

    def __repr__(self) -> str:
        return (
            f"DetectionResult(image={self.image_path!r}, "
            f"tables={self.table_count}, "
            f"has_tables={self.has_tables})"
        )


class TableDetector:
    """
    Detects tables in document images (invoices, bank statements, etc.)
    using the DETR transformer model fine-tuned for document table detection.

    Model: https://huggingface.co/TahaDouaji/detr-doc-table-detection

    Example
    -------
    >>> detector = TableDetector()
    >>> result = detector.predict("invoice.png")
    >>> print(result.has_tables, result.table_count)
    """

    def __init__(
        self,
        model_name: str = MODEL_NAME,
        confidence_threshold: float = 0.7,
        device: Optional[str] = None,
    ) -> None:
        """
        Parameters
        ----------
        model_name:
            HuggingFace model identifier (default: TahaDouaji/detr-doc-table-detection).
        confidence_threshold:
            Minimum score to keep a detection (0–1). Default is 0.7.
        device:
            "cpu", "cuda", or None (auto-detect).
        """
        self.model_name = model_name
        self.confidence_threshold = confidence_threshold
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")  # auto-select GPU if available

        self._extractor: Optional[AutoFeatureExtractor] = None
        self._model: Optional[AutoModelForObjectDetection] = None

    def _load_model(self) -> None:
        """Load the feature extractor and model (lazy, called on first use)."""
        if self._model is None:  # skip if already loaded
            logger.info("Loading model %s on %s …", self.model_name, self.device)
            self._extractor = AutoFeatureExtractor.from_pretrained(self.model_name)
            self._model = AutoModelForObjectDetection.from_pretrained(self.model_name)
            self._model.to(self.device)
            self._model.eval()  # disable dropout/batchnorm training behaviour
            logger.info("Model loaded successfully.")

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def predict(
        self,
        image_source: Union[str, Path, Image.Image],
    ) -> DetectionResult:
        """
        Run table detection on a single image.

        Parameters
        ----------
        image_source:
            File path (str or Path) or a PIL Image object.

        Returns
        -------
        DetectionResult
            Contains the list of detected tables and metadata.

        Raises
        ------
        FileNotFoundError
            If a path is given but the file does not exist.
        ValueError
            If the image cannot be opened or has an unsupported format.
        """
        image_path: Optional[str] = None

        if isinstance(image_source, (str, Path)):
            path = Path(image_source)
            if not path.exists():
                raise FileNotFoundError(f"Image not found: {path}")
            image_path = str(path)
            try:
                image = Image.open(path).convert("RGB")
            except Exception as exc:
                raise ValueError(f"Cannot open image '{path}': {exc}") from exc
        elif isinstance(image_source, Image.Image):
            image = image_source.convert("RGB")  # normalise to RGB regardless of mode
        else:
            raise TypeError(
                f"image_source must be a path or PIL Image, got {type(image_source)}"
            )

        self._load_model()

        try:
            tables = self._run_inference(image)
        except Exception as exc:  # pragma: no cover – runtime errors
            logger.error("Inference error: %s", exc)
            return DetectionResult(image_path=image_path, error=str(exc))

        return DetectionResult(image_path=image_path, tables=tables)

    def predict_batch(
        self,
        image_sources: List[Union[str, Path, Image.Image]],
    ) -> List[DetectionResult]:
        """
        Convenience method to predict on multiple images.

        Parameters
        ----------
        image_sources:
            List of file paths or PIL Images.

        Returns
        -------
        List[DetectionResult]
        """
        results = []
        for src in image_sources:
            try:
                results.append(self.predict(src))
            except (FileNotFoundError, ValueError, TypeError) as exc:
                logger.warning("Skipping image due to error: %s", exc)
                path = str(src) if not isinstance(src, Image.Image) else None  # keep path when available
                results.append(DetectionResult(image_path=path, error=str(exc)))
        return results

    def _run_inference(self, image: Image.Image) -> List[DetectedTable]:
        """Run the DETR model on a pre-loaded PIL image and return detections."""
        inputs = self._extractor(images=image, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}  # move tensors to target device

        with torch.no_grad():  # no gradients needed at inference
            outputs = self._model(**inputs)

        target_sizes = torch.tensor([image.size[::-1]])  # (height, width) as expected by post-process
        results = self._extractor.post_process_object_detection(
            outputs,
            threshold=self.confidence_threshold,
            target_sizes=target_sizes,
        )[0]

        tables: List[DetectedTable] = []
        for score, label_id, box in zip(
            results["scores"], results["labels"], results["boxes"]
        ):
            label_name = LABEL_MAP.get(label_id.item(), f"unknown({label_id.item()})")
            box_dict = {
                "xmin": round(box[0].item(), 2),
                "ymin": round(box[1].item(), 2),
                "xmax": round(box[2].item(), 2),
                "ymax": round(box[3].item(), 2),
            }
            tables.append(
                DetectedTable(
                    label=label_name,
                    confidence=round(score.item(), 4),
                    box=box_dict,
                )
            )

        return tables
