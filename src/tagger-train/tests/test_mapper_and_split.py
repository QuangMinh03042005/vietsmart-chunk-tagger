"""Kiểm thử ánh xạ nhãn LabelMapper, cắt chunk văn bản pháp quy và group split không rò rỉ."""

from pathlib import Path

from tagger_infer.schemas import Taxonomy
from tagger_train.data.mapper import LabelMapper
from tagger_train.data.records import LabeledChunk
from tagger_train.data.sources import split_document_to_chunks
from tagger_train.data.split import deduplicate_chunks, group_split_by_document


def _load_real_taxonomy() -> Taxonomy:
    root = Path(__file__).resolve().parents[3]
    return Taxonomy.from_yaml(root / "configs" / "taxonomy.yaml")


def test_label_mapper_detects_domain_and_function_labels() -> None:
    taxonomy = _load_real_taxonomy()
    mapper = LabelMapper(taxonomy)

    labels = mapper.map_chunk(
        title="Luật An ninh mạng số 24/2018/QH14",
        section_path="Điều 2",
        text="Giải thích từ ngữ trong luật này về hệ thống thông tin và dữ liệu cá nhân.",
    )
    assert "cong_nghe_an_ninh_mang" in labels
    assert "dinh_nghia_giai_thich" in labels

    table_labels = mapper.map_chunk(
        title="Thông tư tài chính ngân hàng",
        text="| Khoản mục | Định mức |\n|---|---|\n| Tín dụng | 10% |",
    )
    assert "tai_chinh_ngan_hang" in table_labels
    assert "bang_bieu_so_lieu" in table_labels


def test_split_document_to_chunks_preserves_article_headings() -> None:
    legal_doc = (
        "Điều 1. Phạm vi điều chỉnh\n"
        "Luật này quy định chi tiết về quyền và nghĩa vụ của các tổ chức tín dụng ngân hàng.\n"
        "Điều 2. Giải thích từ ngữ\n"
        "Trong luật này các thuật ngữ dưới đây về lãi suất và tiền tệ được hiểu như sau."
    )
    chunks = split_document_to_chunks(legal_doc, max_chars=120, min_chars=30)
    assert len(chunks) >= 2
    assert chunks[0][0].startswith("Điều 1")


def test_group_split_has_zero_document_leakage() -> None:
    records = [
        LabeledChunk(
            chunk_id=f"d{doc_i}_c{c_i}",
            document_id=f"doc_{doc_i}",
            title=f"Tài liệu {doc_i}",
            section_path="Điều 1",
            text=f"Nội dung văn bản khác nhau của tài liệu số {doc_i} đoạn thứ {c_i}.",
            labels=("phap_luat_hanh_chinh",),
        )
        for doc_i in range(10)
        for c_i in range(2)
    ]
    deduped = deduplicate_chunks([*records, records[0]])
    assert len(deduped) == 20

    splits = group_split_by_document(deduped, train_ratio=0.7, val_ratio=0.15, seed=42)
    train_docs = {r.document_id for r in splits.train}
    val_docs = {r.document_id for r in splits.val}
    test_docs = {r.document_id for r in splits.test}

    assert train_docs.isdisjoint(val_docs)
    assert train_docs.isdisjoint(test_docs)
    assert val_docs.isdisjoint(test_docs)
    assert len(splits.train) + len(splits.val) + len(splits.test) == 20
