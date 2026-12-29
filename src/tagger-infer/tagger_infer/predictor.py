"""Lớp SDK suy luận chính ChunkTagger phục vụ cả CLI, FastAPI và nhúng trực tiếp."""

import time
from collections.abc import Sequence
from pathlib import Path

import torch

from tagger_infer.artifact import LoadedArtifact, load_artifact
from tagger_infer.schemas import ArtifactMetadata, ChunkInput, TagPrediction, TagScore, Taxonomy
from tagger_infer.text import format_chunk_input


class ChunkTagger:
    """Bộ gán nhãn đa nhãn đọc từ artifact đã huấn luyện và chạy suy luận theo lô."""

    def __init__(self, bundle: LoadedArtifact) -> None:
        self._bundle = bundle

    @classmethod
    def from_artifact(
        cls,
        artifact_dir: Path | str,
        device: str = "auto",
        *,
        backend: str = "auto",
        num_threads: int | None = None,
    ) -> "ChunkTagger":
        return cls(
            load_artifact(
                Path(artifact_dir),
                device=device,
                backend=backend,
                num_threads=num_threads,
            )
        )

    @property
    def taxonomy(self) -> Taxonomy:
        return self._bundle.taxonomy

    @property
    def metadata(self) -> ArtifactMetadata:
        return self._bundle.metadata

    @property
    def device(self) -> str:
        return str(self._bundle.device)

    @property
    def backend(self) -> str:
        return self._bundle.backend

    @property
    def temperature(self) -> float:
        return self._bundle.temperature

    @property
    def thresholds(self) -> dict[str, float]:
        return dict(zip(self._bundle.taxonomy.label_ids, self._bundle.thresholds, strict=True))

    def predict_one(
        self,
        text: str,
        *,
        title: str = "",
        section_path: str = "",
        chunk_id: str = "",
        top_k: int | None = None,
    ) -> TagPrediction:
        item = ChunkInput(text=text, title=title, section_path=section_path, chunk_id=chunk_id)
        return self.predict_batch([item], batch_size=1, top_k=top_k)[0]

    def predict_batch(
        self,
        items: Sequence[ChunkInput],
        *,
        batch_size: int = 64,
        top_k: int | None = None,
    ) -> list[TagPrediction]:
        if not items:
            return []
        if batch_size < 1:
            raise ValueError("batch_size phải >= 1.")

        predictions: list[TagPrediction] = []
        for start in range(0, len(items), batch_size):
            batch_items = items[start : start + batch_size]
            predictions.extend(self._infer_sub_batch(batch_items, top_k=top_k))
        return predictions

    def _infer_sub_batch(
        self,
        batch_items: Sequence[ChunkInput],
        *,
        top_k: int | None,
    ) -> list[TagPrediction]:
        t0 = time.perf_counter()
        formatted = [
            format_chunk_input(item.text, title=item.title, section_path=item.section_path)
            for item in batch_items
        ]
        padded_ids, _ = self._bundle.vocab.encode_batch_padded(formatted)
        temp = self._bundle.temperature
        if self._bundle.onnx_runner is not None:
            probs_matrix = self._bundle.onnx_runner.predict_probs(padded_ids, temperature=temp)
        else:
            if self._bundle.model is None:
                raise RuntimeError("Không có model PyTorch hoặc ONNX runner được nạp.")
            input_tensor = torch.tensor(padded_ids, dtype=torch.long, device=self._bundle.device)
            with torch.inference_mode():
                logits = self._bundle.model(input_tensor)
                if temp != 1.0 and temp > 0.0:
                    logits = logits / temp
                probs_matrix = torch.sigmoid(logits).cpu().tolist()

        elapsed_per_item = ((time.perf_counter() - t0) * 1000.0) / max(1, len(batch_items))
        labels = self._bundle.taxonomy.labels
        thresholds = self._bundle.thresholds
        version = self._bundle.metadata.model_version

        results: list[TagPrediction] = []
        for item, probs in zip(batch_items, probs_matrix, strict=True):
            tag_scores: list[TagScore] = []
            for spec, prob, thresh in zip(labels, probs, thresholds, strict=True):
                prob_f = float(prob)
                tag_scores.append(
                    TagScore(
                        label_id=spec.id,
                        group=spec.group,
                        name_vi=spec.name_vi,
                        probability=round(prob_f, 4),
                        threshold=thresh,
                        active=prob_f >= thresh,
                    )
                )
            tag_scores.sort(key=lambda s: s.probability, reverse=True)
            active_tags = [s.label_id for s in tag_scores if s.active]
            if top_k is not None and top_k > 0:
                active_tags = active_tags[:top_k]
                kept_scores = tuple(tag_scores[:top_k])
            else:
                kept_scores = tuple(tag_scores)

            results.append(
                TagPrediction(
                    chunk_id=item.chunk_id,
                    tags=tuple(active_tags),
                    scores=kept_scores,
                    model_version=version,
                    latency_ms=round(elapsed_per_item, 3),
                )
            )
        return results
