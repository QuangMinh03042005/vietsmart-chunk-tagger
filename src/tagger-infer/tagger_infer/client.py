"""Client HTTP thuần thư viện chuẩn Python để hệ thống ngoài gọi tagger-api."""

import json
import time
import urllib.error
import urllib.request
from collections.abc import Sequence
from typing import Any


class TaggerHttpClient:
    """HTTP Client gọn nhẹ (0 dependency ngoài) có retry/backoff gọi VietSmart Chunk Tagger API."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8002",
        *,
        timeout: float = 10.0,
        max_retries: int = 2,
        backoff_s: float = 0.25,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.max_retries = max(0, max_retries)
        self.backoff_s = max(0.0, backoff_s)

    def _request(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload else None
        headers = {"Accept": "application/json"}
        if data is not None:
            headers["Content-Type"] = "application/json; charset=utf-8"

        last_err: Exception | None = None
        for attempt in range(self.max_retries + 1):
            req = urllib.request.Request(url, data=data, headers=headers, method=method)
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    raw = resp.read().decode("utf-8")
                    parsed: Any = json.loads(raw)
                    if not isinstance(parsed, dict):
                        raise ValueError(f"Phản hồi JSON không phải object từ {url}")
                    return parsed
            except urllib.error.HTTPError as exc:
                # Không retry lỗi 4xx từ phía client
                if 400 <= exc.code < 500:
                    detail = exc.read().decode("utf-8", errors="replace")
                    raise RuntimeError(f"Lỗi HTTP {exc.code} khi gọi {url}: {detail}") from exc
                last_err = exc
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                last_err = exc

            if attempt < self.max_retries and self.backoff_s > 0.0:
                time.sleep(self.backoff_s * (2**attempt))

        raise RuntimeError(
            f"Không thể kết nối tới {url} sau {self.max_retries + 1} lần thử: {last_err}"
        ) from last_err

    def health(self) -> dict[str, Any]:
        """Kiểm tra trạng thái microservice và backend đang chạy."""
        return self._request("GET", "/health")

    def taxonomy(self) -> dict[str, Any]:
        """Lấy toàn bộ danh mục nhãn (domain/function) của model đang phục vụ."""
        return self._request("GET", "/v1/taxonomy")

    def model_info(self) -> dict[str, Any]:
        """Lấy metadata, kiến trúc, ngưỡng từng nhãn và metrics của model."""
        return self._request("GET", "/v1/model-info")

    def tag_one(
        self,
        text: str,
        *,
        title: str = "",
        section_path: str = "",
        chunk_id: str = "",
        top_k: int | None = None,
    ) -> dict[str, Any]:
        """Gán nhãn đa nhãn cho 1 chunk văn bản tiếng Việt."""
        body: dict[str, Any] = {
            "text": text,
            "title": title,
            "section_path": section_path,
            "chunk_id": chunk_id,
        }
        if top_k is not None:
            body["top_k"] = top_k
        return self._request("POST", "/v1/tag", body)

    def tag_batch(
        self,
        chunks: Sequence[dict[str, Any]],
        *,
        batch_size: int = 64,
        top_k: int | None = None,
    ) -> dict[str, Any]:
        """Gán nhãn đa nhãn theo lô cho danh sách dict {text, title, section_path, chunk_id}."""
        body: dict[str, Any] = {
            "chunks": list(chunks),
            "batch_size": batch_size,
        }
        if top_k is not None:
            body["top_k"] = top_k
        return self._request("POST", "/v1/tag/batch", body)
