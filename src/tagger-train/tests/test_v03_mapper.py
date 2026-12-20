"""Kiểm thử các bản vá LabelMapper ở v0.3.0: always_domains, MULTILINE def, lọc phủ định."""

from pathlib import Path

from tagger_infer.schemas import Taxonomy
from tagger_train.data.mapper import LabelMapper


def test_v03_mapper_always_domains_multiline_def_and_negated_sanction() -> None:
    repo_root = Path(__file__).resolve().parents[3]
    taxonomy = Taxonomy.from_yaml(repo_root / "configs" / "taxonomy.yaml")
    mapper = LabelMapper(taxonomy)

    # 1. always_domains đảm bảo luật chuyên ngành vẫn mang nhãn phap_luat_hanh_chinh
    law_labels = mapper.map_chunk(
        title="Luật Giá số 16/2023/QH15",
        section_path="Điều 4. Giải thích từ ngữ",
        text="Bình ổn giá là việc cơ quan nhà nước ổn định mặt bằng giá thị trường.",
        always_domains=("phap_luat_hanh_chinh",),
    )
    assert "phap_luat_hanh_chinh" in law_labels
    assert "kinh_te_doanh_nghiep" in law_labels
    assert "dinh_nghia_giai_thich" in law_labels

    # 2. Định nghĩa Wikipedia nằm ngay dưới bảng infobox phải vẫn bắt được dinh_nghia_giai_thich
    wiki_text = (
        "| Vắc-xin |\n|---|\n| MeSH | D014612 |\n"
        "Vắc-xin là một chế phẩm sinh học cung cấp khả năng miễn dịch chủ động."
    )
    wiki_labels = mapper.map_chunk(
        title="Vắc-xin",
        text=wiki_text,
        is_lead_encyclopedic=True,
    )
    assert "y_te_suc_khoe" in wiki_labels
    assert "bang_bieu_so_lieu" in wiki_labels
    assert "dinh_nghia_giai_thich" in wiki_labels

    # 3. Điều khoản tiêu chuẩn có mệnh đề phủ định không bị gán nhầm che_tai_xu_phat
    std_labels = mapper.map_chunk(
        title="Luật Hòa giải ở cơ sở",
        section_path="Điều 8. Tiêu chuẩn của hòa giải viên",
        text="Không trong thời hạn xử lý kỷ luật; không bị truy cứu trách nhiệm hình sự.",
        always_domains=("phap_luat_hanh_chinh",),
    )
    assert "phap_luat_hanh_chinh" in std_labels
    assert "che_tai_xu_phat" not in std_labels
