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
    "thế giới": "xa_hoi_tong_hop",
    "du lịch": "xa_hoi_tong_hop",
    "thể thao": "xa_hoi_tong_hop",
    "giải trí": "xa_hoi_tong_hop",
    "xã hội": "xa_hoi_tong_hop",
}

_MARKDOWN_TABLE_RE = re.compile(r"\|(?:\s*:?-{2,}:?\s*\|)+")
_NUMERIC_DENSE_RE = re.compile(r"(?:\d+[.,]?\d*\s*(?:%|đồng|vnđ|triệu|tỷ|m2|km2|usd)){3,}")
_ENCYCLOPEDIC_DEF_RE = re.compile(
    r"^[^\n|]{2,140}\s+là\s+(?:một\s+)?(?:lĩnh vực|hệ thống|phương pháp|chế phẩm|ngôn ngữ|tổ chức|"
    r"khái niệm|thuật ngữ|quá trình|hình thức|nhóm|bệnh|công nghệ|cơ chế|mô hình|phần mềm|"
    r"thiết bị)",
    flags=re.IGNORECASE | re.MULTILINE,
)
_SANCTION_EXCLUSION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"không\s+(?:đang\s+|chưa\s+từng\s+)?(?:trong\s+thời\s+hạn|bị)\s+(?:xử\s+lý\s+kỷ\s+luật|"
        r"truy\s+cứu\s+trách\s+nhiệm\s+hình\s+sự|xử\s+phạt|thu\s+hồi\s+giấy\s+phép)",
        flags=re.IGNORECASE,
    ),
    re.compile(
        r"trừ\s+(?:các\s+)?trường\s+hợp[^.;\n]{0,120}(?:vi\s+phạm\s+pháp\s+luật|"
        r"xử\s+lý\s+kỷ\s+luật|truy\s+cứu\s+trách\s+nhiệm\s+hình\s+sự|bị\s+xử\s+phạt)",
        flags=re.IGNORECASE,
    ),
    re.compile(
        r"chưa\s+(?:từng\s+)?bị\s+(?:xử\s+lý\s+kỷ\s+luật|xử\s+phạt|"
        r"truy\s+cứu\s+trách\s+nhiệm\s+hình\s+sự)",
        flags=re.IGNORECASE,
    ),
)


def _strip_sanction_exclusions(text: str) -> str:
    cleaned = text
    for pattern in _SANCTION_EXCLUSION_PATTERNS:
        cleaned = pattern.sub(" ", cleaned)
    return cleaned


def _clean_lower(value: str) -> str:
    return unicodedata.normalize("NFC", value).lower().strip()


class LabelMapper:
    """Gán nhãn đa nhãn nhất quán dựa trên metadata nguồn + từ khóa cấu trúc taxonomy."""

    def __init__(self, taxonomy: Taxonomy) -> None:
        self._taxonomy = taxonomy
        self._valid_ids = set(taxonomy.label_ids)
        self._order = {lid: idx for idx, lid in enumerate(taxonomy.label_ids)}
        self._tech_keywords: tuple[str, ...] = tuple(
            _clean_lower(kw)
            for spec in taxonomy.labels
            if spec.id == "cong_nghe_an_ninh_mang"
            for kw in spec.keywords
        )

    def map_chunk(
        self,
        *,
        text: str,
        title: str = "",
        section_path: str = "",
        raw_category: str = "",
        default_domain: str | None = None,
        always_domains: tuple[str, ...] = (),
        is_lead_encyclopedic: bool = False,
    ) -> tuple[str, ...]:
        matched: set[str] = {dom for dom in always_domains if dom in self._valid_ids}
        cat_norm = _clean_lower(raw_category)
        full_text = _clean_lower(f"{title} | {section_path}\n{text}")
        sanction_text = _strip_sanction_exclusions(full_text)
        title_lower = _clean_lower(title)

        for alias, label_id in _CATEGORY_ALIASES.items():
            if alias and alias in cat_norm and label_id in self._valid_ids:
                matched.add(label_id)

        # Chuyên mục "Khoa học" trên báo chí: phân nhánh Công nghệ/AI vs Khoa học tự nhiên xã hội
        if cat_norm == "khoa học":
            if any(kw in full_text for kw in self._tech_keywords):
                matched.add("cong_nghe_an_ninh_mang")
            elif "xa_hoi_tong_hop" in self._valid_ids:
                matched.add("xa_hoi_tong_hop")

        for spec in self._taxonomy.labels:
            haystack = sanction_text if spec.id == "che_tai_xu_phat" else full_text
            hits = sum(1 for kw in spec.keywords if _clean_lower(kw) in haystack)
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

        if (
            is_lead_encyclopedic
            and "dinh_nghia_giai_thich" in self._valid_ids
            and _ENCYCLOPEDIC_DEF_RE.search(text.strip())
        ):
            matched.add("dinh_nghia_giai_thich")

        has_domain = any(
            spec.id in matched for spec in self._taxonomy.labels if spec.group == "domain"
        )
        if not has_domain and default_domain and default_domain in self._valid_ids:
            matched.add(default_domain)

        ordered = sorted(matched, key=lambda lid: self._order[lid])
        return tuple(ordered)
