"""Ánh xạ chuyên mục nguồn và đặc trưng cấu trúc tiếng Việt sang bộ nhãn đa nhãn."""

import re
import unicodedata

from tagger_infer.schemas import Taxonomy

# Bảng ánh xạ chuyên mục phổ biến của các bộ dataset tin tức/pháp luật tiếng Việt
_CATEGORY_ALIASES: dict[str, str] = {
    "pháp luật": "phap_luat_hanh_chinh",
    "thời sự": "phap_luat_hanh_chinh",
    "chính trị": "phap_luat_hanh_chinh",
    "hành chính": "phap_luat_hanh_chinh",
    "tài chính": "tai_chinh_ngan_hang",
    "ngân hàng": "tai_chinh_ngan_hang",
    "chứng khoán": "tai_chinh_ngan_hang",
    "bất động sản": "dat_dai_xay_dung",
    "nhà đất": "dat_dai_xay_dung",
    "đô thị": "dat_dai_xay_dung",
    "sức khỏe": "y_te_suc_khoe",
    "y tế": "y_te_suc_khoe",
    "giáo dục": "giao_duc_dao_tao",
    "tuyển sinh": "giao_duc_dao_tao",
    "công nghệ": "cong_nghe_an_ninh_mang",
    "số hóa": "cong_nghe_an_ninh_mang",
    "khoa học công nghệ": "cong_nghe_an_ninh_mang",
    "kinh doanh": "kinh_te_doanh_nghiep",
    "kinh tế": "kinh_te_doanh_nghiep",
    "doanh nghiệp": "kinh_te_doanh_nghiep",
    "thị trường": "kinh_te_doanh_nghiep",
    "văn hóa": "xa_hoi_tong_hop",
    "đời sống": "xa_hoi_tong_hop",
    "du lịch": "xa_hoi_tong_hop",
    "thể thao": "xa_hoi_tong_hop",
    "giải trí": "xa_hoi_tong_hop",
    "xã hội": "xa_hoi_tong_hop",
}

_MARKDOWN_TABLE_RE = re.compile(r"\|.*\|.*\n\s*\|?\s*[-:]{2,}")
_NUMERIC_DENSE_RE = re.compile(r"(?:\d+[.,]?\d*\s*(?:%|đồng|vnđ|triệu|tỷ|m2|ngày)){3,}")


def _clean_lower(value: str) -> str:
    return unicodedata.normalize("NFC", value).lower().strip()


class LabelMapper:
    """Gán nhãn đa nhãn nhất quán dựa trên metadata nguồn + từ khóa cấu trúc taxonomy."""

    def __init__(self, taxonomy: Taxonomy) -> None:
        self._taxonomy = taxonomy
        self._valid_ids = set(taxonomy.label_ids)
        self._order = {lid: idx for idx, lid in enumerate(taxonomy.label_ids)}

    def map_chunk(
        self,
        *,
        text: str,
        title: str = "",
        section_path: str = "",
        raw_category: str = "",
        default_domain: str | None = None,
    ) -> tuple[str, ...]:
        matched: set[str] = set()
        cat_norm = _clean_lower(raw_category)
        for alias, label_id in _CATEGORY_ALIASES.items():
            if alias and alias in cat_norm and label_id in self._valid_ids:
                matched.add(label_id)

        full_text = _clean_lower(f"{title} | {section_path}\n{text}")
        title_lower = _clean_lower(title)

        for spec in self._taxonomy.labels:
            hits = sum(1 for kw in spec.keywords if _clean_lower(kw) in full_text)
            title_hit = any(_clean_lower(kw) in title_lower for kw in spec.keywords)
            if spec.group == "domain":
                if title_hit or hits >= 2:
                    matched.add(spec.id)
            elif hits >= 1:
                matched.add(spec.id)

        if "bang_bieu_so_lieu" in self._valid_ids and (
            _MARKDOWN_TABLE_RE.search(text) or _NUMERIC_DENSE_RE.search(full_text)
        ):
            matched.add("bang_bieu_so_lieu")

        has_domain = any(
            spec.id in matched for spec in self._taxonomy.labels if spec.group == "domain"
        )
        if not has_domain and default_domain and default_domain in self._valid_ids:
            matched.add(default_domain)

        ordered = sorted(matched, key=lambda lid: self._order[lid])
        return tuple(ordered)
