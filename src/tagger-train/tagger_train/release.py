"""Đóng gói Model Release Bundle (.tar.gz + SHA256SUMS.txt) sẵn sàng phát hành GitHub Releases."""

import hashlib
import tarfile
import tempfile
from pathlib import Path
from typing import Any

from tagger_infer.artifact import (
    CALIBRATION_FILE,
    ONNX_FILE,
    ONNX_INT8_FILE,
    REQUIRED_CONFIG_FILES,
    WEIGHTS_FILE,
)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def package_release_bundle(
    artifact_dir: Path,
    output_archive: Path,
    *,
    include_pt: bool = True,
    include_onnx: bool = True,
) -> dict[str, Any]:
    """Nén riêng các file inference thiết yếu kèm SHA256SUMS.txt (loại bỏ cache training nặng)."""
    if not artifact_dir.is_dir():
        raise FileNotFoundError(f"Không tìm thấy thư mục artifact: {artifact_dir}")

    missing = [name for name in REQUIRED_CONFIG_FILES if not (artifact_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Artifact tại {artifact_dir} thiếu file cấu hình: {missing}")

    selected_names: list[str] = list(REQUIRED_CONFIG_FILES)
    if (artifact_dir / CALIBRATION_FILE).is_file():
        selected_names.append(CALIBRATION_FILE)
    weight_files: list[str] = []

    if include_pt and (artifact_dir / WEIGHTS_FILE).is_file():
        weight_files.append(WEIGHTS_FILE)
    if include_onnx:
        for onnx_name in (ONNX_FILE, ONNX_INT8_FILE):
            if (artifact_dir / onnx_name).is_file():
                weight_files.append(onnx_name)

    if not weight_files:
        raise FileNotFoundError(
            f"Artifact tại {artifact_dir} không có file trọng số nào ({WEIGHTS_FILE}/{ONNX_FILE})."
        )
    selected_names.extend(weight_files)

    checksum_lines: list[str] = []
    file_sizes_mb: dict[str, float] = {}
    for name in selected_names:
        fpath = artifact_dir / name
        digest = _sha256_file(fpath)
        checksum_lines.append(f"{digest}  {name}")
        file_sizes_mb[name] = round(fpath.stat().st_size / (1024.0 * 1024.0), 3)

    output_archive.parent.mkdir(parents=True, exist_ok=True)
    bundle_root = artifact_dir.name

    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        suffix=".txt",
        delete=False,
    ) as tmp_sums:
        sums_path = Path(tmp_sums.name)
        tmp_sums.write("\n".join(checksum_lines) + "\n")

    try:
        with tarfile.open(output_archive, mode="w:gz") as tar:
            for name in selected_names:
                tar.add(artifact_dir / name, arcname=f"{bundle_root}/{name}")
            tar.add(sums_path, arcname=f"{bundle_root}/SHA256SUMS.txt")
    finally:
        sums_path.unlink(missing_ok=True)

    archive_size_mb = round(output_archive.stat().st_size / (1024.0 * 1024.0), 3)
    archive_sha256 = _sha256_file(output_archive)
    return {
        "artifact_dir": str(artifact_dir),
        "output_archive": str(output_archive),
        "archive_size_mb": archive_size_mb,
        "archive_sha256": archive_sha256,
        "bundle_root": bundle_root,
        "included_files": [*selected_names, "SHA256SUMS.txt"],
        "file_sizes_mb": file_sizes_mb,
    }
