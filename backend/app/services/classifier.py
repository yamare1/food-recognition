"""Image classifiers. Each one takes a PIL image and returns the top-k Food-101 labels.

The heavy ML imports (torch, transformers) happen inside the classes, so the API
and its tests can run without them when CLASSIFIER=stub.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Protocol

from PIL import Image

from ..seed import load_rows

# Food-101 class names in alphabetical order. This is the index order used by
# torchvision.datasets.Food101 and by ml/train_classifier.py.
FOOD101_CLASSES: list[str] = sorted(r["name"] for r in load_rows())


@dataclass
class Prediction:
    label: str
    probability: float


class Classifier(Protocol):
    name: str

    def predict(self, image: Image.Image, k: int = 5) -> list[Prediction]: ...


class EfficientNetClassifier:
    """EfficientNet-B0 with a 101-way head, fine-tuned on Food-101 (see ml/train_classifier.py)."""

    name = "efficientnet_b0"

    def __init__(self, weights_path: str):
        import torch
        from torchvision import models, transforms

        checkpoint = torch.load(weights_path, map_location="cpu", weights_only=False)
        # Accept either a bare state_dict or {"state_dict": ..., "classes": [...]}.
        state_dict = checkpoint.get("state_dict", checkpoint)
        self.classes = checkpoint.get("classes", FOOD101_CLASSES)

        model = models.efficientnet_b0(weights=None)
        model.classifier[1] = torch.nn.Linear(model.classifier[1].in_features, len(self.classes))
        model.load_state_dict(state_dict)
        model.eval()

        self._torch = torch
        self.model = model
        self.transform = transforms.Compose(
            [
                transforms.Resize(256),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ]
        )

    def predict(self, image: Image.Image, k: int = 5) -> list[Prediction]:
        torch = self._torch
        x = self.transform(image.convert("RGB")).unsqueeze(0)
        with torch.inference_mode():
            probs = torch.softmax(self.model(x), dim=1)[0]
        top = torch.topk(probs, k)
        return [Prediction(self.classes[i], float(p)) for p, i in zip(top.values, top.indices.tolist(), strict=True)]


class HuggingFaceClassifier:
    """Any Hugging Face image-classification checkpoint whose labels are Food-101 names."""

    def __init__(self, model_id: str):
        from transformers import pipeline

        self.name = model_id
        self.pipe = pipeline("image-classification", model=model_id)

    def predict(self, image: Image.Image, k: int = 5) -> list[Prediction]:
        results = self.pipe(image.convert("RGB"), top_k=k)
        return [Prediction(r["label"], float(r["score"])) for r in results]


class StubClassifier:
    """Deterministic fake classifier: the same image always gets the same answer.

    Only for tests and for working on the UI without model weights.
    """

    name = "stub"

    def predict(self, image: Image.Image, k: int = 5) -> list[Prediction]:
        digest = hashlib.sha256(image.convert("RGB").resize((16, 16)).tobytes()).digest()
        start = digest[0] % len(FOOD101_CLASSES)
        labels = [FOOD101_CLASSES[(start + i * 7) % len(FOOD101_CLASSES)] for i in range(k)]
        weights = [2.0**-i for i in range(k)]
        total = sum(weights)
        return [Prediction(label, w / total) for label, w in zip(labels, weights, strict=True)]


def build_classifier(kind: str, model_path: str, hf_model_id: str) -> Classifier:
    if kind == "efficientnet":
        return EfficientNetClassifier(model_path)
    if kind == "hf":
        return HuggingFaceClassifier(hf_model_id)
    if kind == "stub":
        return StubClassifier()
    raise ValueError(f"Unknown CLASSIFIER {kind!r}; use efficientnet, hf or stub")
