"""Runner suy luận nhẹ bằng ONNX Runtime CPU cho production (không nạp PyTorch)."""

from pathlib import Path
from typing import Any


def is_onnxruntime_available() -> bool:
    """Kiểm tra xem onnxruntime và numpy đã được cài đặt trong môi trường hay chưa."""
    try:
        import numpy  # noqa: F401
        import onnxruntime  # noqa: F401
    except ImportError:
        return False
    return True


class OnnxModelRunner:
    """Thực thi đồ thị ONNX trên CPUExecutionProvider với sigmoid ổn định số học bằng NumPy."""

    def __init__(self, model_path: Path, *, num_threads: int | None = None) -> None:
        if not model_path.is_file():
            raise FileNotFoundError(f"Không tìm thấy file model ONNX: {model_path}")
        try:
            import numpy as np
            import onnxruntime as ort
        except ImportError as exc:
            raise RuntimeError(
                "Chưa cài onnxruntime/numpy để chạy backend ONNX. "
                "Cài đặt bằng: pip install 'tagger-infer[onnx]' hoặc uv sync --extra onnx"
            ) from exc

        self._np: Any = np
        self.model_path = model_path

        session_opts = ort.SessionOptions()
        session_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if num_threads is not None and num_threads > 0:
            session_opts.intra_op_num_threads = num_threads
            session_opts.inter_op_num_threads = 1

        self._session: Any = ort.InferenceSession(
            str(model_path),
            sess_options=session_opts,
            providers=["CPUExecutionProvider"],
        )
        self._input_name: str = self._session.get_inputs()[0].name
        self._output_name: str = self._session.get_outputs()[0].name

    def predict_logits(self, padded_ids: list[list[int]]) -> list[list[float]]:
        """Chạy suy luận theo lô và trả về raw logits dạng list[list[float]]."""
        arr = self._np.asarray(padded_ids, dtype=self._np.int64)
        outputs = self._session.run([self._output_name], {self._input_name: arr})
        logits = outputs[0]
        return logits.tolist()

    def predict_probs(
        self,
        padded_ids: list[list[int]],
        *,
        temperature: float = 1.0,
    ) -> list[list[float]]:
        """Chạy suy luận theo lô và áp dụng sigmoid(logits / T) ổn định số học bằng NumPy."""
        np = self._np
        arr = np.asarray(padded_ids, dtype=np.int64)
        outputs = self._session.run([self._output_name], {self._input_name: arr})
        logits = outputs[0].astype(np.float32, copy=False)
        if temperature != 1.0 and temperature > 0.0:
            logits = logits / float(temperature)
        clipped = np.clip(logits, -50.0, 50.0)
        probs = 1.0 / (1.0 + np.exp(-clipped))
        return probs.tolist()
