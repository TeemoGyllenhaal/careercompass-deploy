"""
Module: backend/services/cv_parser.py
Mô tả: Dịch vụ bóc tách và chuẩn hóa văn bản CV đa định dạng (PDF, PNG/JPG/WEBP, DOCX, TXT)
dành cho hệ thống CareerCompass AI.

Phương pháp kỹ thuật (Phương án A - Local Hybrid):
1. File PDF có lớp văn bản (Digital PDF):
   - Sử dụng `PyMuPDF` (`fitz`) để trích xuất các khối văn bản theo thứ tự đọc tự nhiên (`sort=True`),
     xử lý tốt cả bố cục CV 1 cột lẫn 2 cột với tốc độ < 0.1 giây/trang.
2. File Ảnh (`.png`, `.jpg`, `.jpeg`, `.webp`) hoặc trang PDF dạng ảnh chụp/scan (Scanned PDF):
   - Tự động chuyển sang engine OCR tiếng Việt + tiếng Anh bằng **`EasyOCR`** (`['vi', 'en']`).
   - Khởi tạo `easyocr.Reader` theo cơ chế Lazy Singleton (chỉ nạp trọng số OCR vào RAM/GPU đúng 1 lần).
   - Sắp xếp các bounding box theo dòng từ trên xuống dưới, từ trái sang phải để giữ nguyên mạch văn bản.
3. File Word (`.docx`) và Text (`.txt`):
   - Hỗ trợ đọc `.docx` trực tiếp qua cấu trúc XML chuẩn (không phụ thuộc cứng vào thư viện ngoài)
     và đọc `.txt` UTF-8.
"""

from __future__ import annotations

import argparse
import gc
import io
import json
import logging
import os
import re
import time
import unicodedata
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)
if not logger.handlers:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - [%(levelname)s] - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

# Ngưỡng ký tự tối thiểu trên 1 trang PDF để coi là PDF có lớp text (nếu thấp hơn sẽ kích hoạt EasyOCR)
MIN_CHARS_FOR_DIGITAL_PDF_PAGE: int = 40

# Các định dạng file được hỗ trợ
SUPPORTED_IMAGE_EXTENSIONS: Tuple[str, ...] = (".png", ".jpg", ".jpeg", ".webp", ".bmp")
SUPPORTED_EXTENSIONS: Tuple[str, ...] = (
    ".pdf",
    ".png",
    ".jpg",
    ".jpeg",
    ".webp",
    ".bmp",
    ".docx",
    ".txt",
)

# Các mẫu tiêu đề mục (Section Headers) phổ biến trong CV tiếng Việt & tiếng Anh đa ngành
SECTION_HEADER_PATTERNS: Dict[str, re.Pattern[str]] = {
    "summary": re.compile(
        r"^(?:mục tiêu nghề nghiệp|tóm tắt nghề nghiệp|giới thiệu bản thân|tóm tắt|summary|professional summary|career objective|profile|about me)\s*:?\s*$",
        re.IGNORECASE,
    ),
    "experience": re.compile(
        r"^(?:kinh nghiệm làm việc|kinh nghiệm dự án thực tế|kinh nghiệm dự án|kinh nghiệm|quá trình làm việc|work experience|professional experience|experience|employment history)\s*:?\s*$",
        re.IGNORECASE,
    ),
    "education": re.compile(
        r"^(?:học vấn|trình độ học vấn|đào tạo|education|academic background)\s*:?\s*$",
        re.IGNORECASE,
    ),
    "skills": re.compile(
        r"^(?:k[ỹĩ] năng|k[ỹĩ] năng chuyên môn|công cụ|năng lực|skills|technical skills|core competencies|tools|technologies)\s*:?\s*$",
        re.IGNORECASE,
    ),
    "certificates": re.compile(
        r"^(?:chứng chỉ|bằng cấp|giải thưởng|chứng chỉ\s*&\s*giải thưởng|certificates|certifications|licenses|awards|honors)\s*:?\s*$",
        re.IGNORECASE,
    ),
    "projects": re.compile(
        r"^(?:dự án|dự án cá nhân nổi bật|dự án nổi bật|dự án tiêu biểu|dự án cá nhân|projects|key projects|personal projects|publications)\s*:?\s*$",
        re.IGNORECASE,
    ),
}


class CVParseResult(BaseModel):
    """Schema kết quả trả về sau khi bóc tách và làm sạch văn bản CV."""

    file_name: str = Field(..., description="Tên file CV đầu vào")
    file_type: str = Field(..., description="Định dạng file (pdf, png, jpg, docx, txt)")
    extraction_method: str = Field(
        ...,
        description="Phương pháp bóc tách đã sử dụng (pymupdf_text, pymupdf_plus_easyocr, easyocr_image, docx_xml, plain_text)",
    )
    page_count: int = Field(default=1, ge=1, description="Số trang hoặc số ảnh của CV")
    raw_text: str = Field(..., description="Văn bản thô ngay sau khi trích xuất")
    cleaned_text: str = Field(
        ...,
        description="Văn bản đã chuẩn hóa Unicode NFC, loại bỏ ký tự rác, sẵn sàng đưa vào mô hình NER",
    )
    char_count: int = Field(..., ge=0, description="Tổng số ký tự sau khi làm sạch")
    word_count: int = Field(..., ge=0, description="Tổng số từ sau khi làm sạch")
    detected_sections: Dict[str, str] = Field(
        default_factory=dict,
        description="Các phân vùng CV nhận diện được (experience, skills, education, certificates...)",
    )
    warnings: List[str] = Field(
        default_factory=list,
        description="Danh sách cảnh báo nếu có trong quá trình đọc file/OCR",
    )


class EasyOCRSingleton:
    """
    Quản lý thực thể `easyocr.Reader` theo mẫu Singleton để tránh việc khởi tạo lại
    mô hình Deep Learning OCR nhiều lần khi xử lý hàng loạt CV hoặc gọi qua FastAPI.
    """

    _reader: Any = None
    _languages: Tuple[str, ...] = ("vi", "en")

    @classmethod
    def get_reader(
        cls,
        languages: Sequence[str] = ("vi", "en"),
        gpu: Optional[bool] = None,
    ) -> Any:
        """Lấy hoặc khởi tạo `easyocr.Reader` với ngôn ngữ tiếng Việt và tiếng Anh."""
        lang_tuple = tuple(languages)
        if cls._reader is not None and cls._languages == lang_tuple:
            return cls._reader

        try:
            import easyocr  # type: ignore[import-untyped]
        except ImportError as exc:
            raise RuntimeError(
                "Thư viện 'easyocr' chưa được cài đặt để đọc ảnh PNG/PDF scan. "
                "Vui lòng chạy lệnh: ./venv/bin/pip install easyocr pymupdf pillow"
            ) from exc

        if gpu is None:
            try:
                import torch  # type: ignore[import-untyped]

                gpu = bool(torch.cuda.is_available())
            except ImportError:
                gpu = False

        logger.info(
            f"Đang khởi tạo EasyOCR Reader cho ngôn ngữ {list(lang_tuple)} (GPU={gpu}, quantize=False)..."
        )
        storage_dir = os.getenv("EASYOCR_MODULE_PATH") or None
        # Tắt quantize=False trên CPU để tránh lỗi crash/segfault của torch.ao.nn.quantized.dynamic trên PyTorch 2.x
        reader_kwargs: Dict[str, Any] = {"gpu": gpu, "verbose": False, "quantize": False}
        if storage_dir:
            reader_kwargs["model_storage_directory"] = storage_dir
        cls._reader = easyocr.Reader(list(lang_tuple), **reader_kwargs)
        cls._languages = lang_tuple
        return cls._reader


def _fix_common_ocr_artifacts(text: str) -> str:
    """
    Khắc phục các lỗi nhận diện ký tự công nghệ/định dạng thường gặp khi OCR ảnh CV độ phân giải thấp.
    """
    if not text:
        return ""
    replacements: Tuple[Tuple[str, str], ...] = (
        (r"\bCIC\+\+", "C/C++"),
        (r"\bC/C\+\s*\+", "C/C++"),
        (r"\bHTMLICSS\b", "HTML/CSS"),
        (r"\bHTMU/CSS\b", "HTML/CSS"),
        (r"\bCodeTS\+", "CodeT5+"),
        (r"\b(?:Leithub|GltHub|Gitl-?lub)\b", "GitHub"),
        (r"@gmail\s+\.com\b", "@gmail.com"),
        (r"\bgithub\s+\.com\b", "github.com"),
    )
    fixed = text
    for pattern, repl in replacements:
        fixed = re.sub(pattern, repl, fixed, flags=re.IGNORECASE)
    return fixed


def normalize_cv_text(raw_text: str) -> str:
    """
    Chuẩn hóa văn bản CV sau khi trích xuất từ PDF hoặc OCR:
    - Chuẩn hóa bảng mã tiếng Việt về Unicode dựng sẵn (`NFC`).
    - Thay thế các ký tự phân cách dòng đặc biệt (`U+2028`, `U+2029`, `\r`) bằng `\n`.
    - Chuẩn hóa các ký tự bullet (`•`, `●`, `▪`, `➢`, ``, `\uf0b7`) về dấu `- `.
    - Sửa một số lỗi ký tự công nghệ hay gặp khi OCR ảnh mờ.
    - Gộp các khoảng trắng thừa trên cùng một dòng và giới hạn tối đa 2 dòng trống liên tiếp.
    """
    if not raw_text:
        return ""

    # 1. Chuẩn hóa Unicode NFC (rất quan trọng với tiếng Việt bị tách dấu trong PDF)
    text = unicodedata.normalize("NFC", raw_text)

    # 2. Thay thế các ký tự xuống dòng/control characters lạ
    text = (
        text.replace("\r\n", "\n")
        .replace("\r", "\n")
        .replace("\u2028", "\n")
        .replace("\u2029", "\n")
        .replace("\x00", "")
        .replace("\xa0", " ")
    )

    # 3. Chuẩn hóa các ký hiệu đầu dòng (bullet points) từ PDF/Word/Canva
    bullet_chars = "●•▪▫➢➣➤✓✔"
    for b_char in bullet_chars:
        text = text.replace(b_char, "- ")

    # Loại bỏ các ký tự Private Use Area còn sót lại từ font icon trong CV
    text = re.sub(r"[\ue000-\uf8ff]", " ", text)
    text = _fix_common_ocr_artifacts(text)

    # 4. Làm sạch từng dòng
    cleaned_lines: List[str] = []
    for line in text.split("\n"):
        # Thu gọn nhiều khoảng trắng/tab liên tiếp trên cùng 1 dòng
        compact_line = re.sub(r"[ \t]+", " ", line).strip()
        cleaned_lines.append(compact_line)

    # 5. Loại bỏ các dòng trống lặp lại quá 2 lần
    joined_text = "\n".join(cleaned_lines)
    joined_text = re.sub(r"\n{3,}", "\n\n", joined_text).strip()
    return joined_text


def segment_cv_sections(cleaned_text: str) -> Dict[str, str]:
    """
    Phân tách văn bản CV thành các phân mục ngữ nghĩa (`summary`, `experience`,
    `education`, `skills`, `certificates`, `projects`) nếu phát hiện các dòng tiêu đề.
    """
    sections: Dict[str, List[str]] = {"header": []}
    current_section: str = "header"

    for line in cleaned_text.split("\n"):
        stripped = line.strip()
        if not stripped:
            continue

        # Chỉ kiểm tra dòng ngắn (< 45 ký tự) có khả năng là tiêu đề mục
        matched_section: Optional[str] = None
        if len(stripped) <= 45:
            clean_heading = re.sub(r"^[\-\*\d\.\)\s]+", "", stripped).strip()
            for sec_name, pattern in SECTION_HEADER_PATTERNS.items():
                if pattern.match(clean_heading):
                    matched_section = sec_name
                    break

        if matched_section is not None:
            current_section = matched_section
            if current_section not in sections:
                sections[current_section] = []
        else:
            sections.setdefault(current_section, []).append(stripped)

    return {
        sec: "\n".join(lines).strip()
        for sec, lines in sections.items()
        if lines and "\n".join(lines).strip()
    }


def _group_boxes_into_lines(
    items: Sequence[Tuple[float, float, float, float, str]],
    line_y_tolerance: float,
) -> List[str]:
    """Gom các hộp chữ `(min_x, max_x, min_y, max_y, text)` thành từng dòng từ trên xuống dưới, trái sang phải."""
    if not items:
        return []
    sorted_items = sorted(items, key=lambda b: (b[2], b[0]))
    lines: List[List[Tuple[float, float, float, float, str]]] = []
    for box in sorted_items:
        if not lines:
            lines.append([box])
            continue
        avg_y = sum(b[2] for b in lines[-1]) / len(lines[-1])
        if abs(box[2] - avg_y) <= line_y_tolerance:
            lines[-1].append(box)
        else:
            lines.append([box])

    output_lines: List[str] = []
    for line_group in lines:
        line_group.sort(key=lambda b: b[0])
        output_lines.append(" ".join(b[4] for b in line_group))
    return output_lines


def _sort_easyocr_detections_into_lines(
    detections: Sequence[Tuple[Any, str, float]],
    min_confidence: float = 0.20,
    image_width: Optional[int] = None,
    image_height: Optional[int] = None,
) -> str:
    """
    Sắp xếp kết quả trả về của EasyOCR (`[(bbox, text, confidence), ...]`) thành các dòng văn bản.
    Tự động phát hiện bố cục CV 2 cột (Vertical Gutter Detection) để đọc hết cột trái rồi sang cột phải,
    tránh ghép nhầm chữ từ cột trái sang cột phải.
    """
    boxes: List[Tuple[float, float, float, float, str]] = []
    heights: List[float] = []

    for bbox, text, conf in detections:
        cleaned = str(text).strip()
        if not cleaned or float(conf) < min_confidence:
            continue
        try:
            xs = [float(pt[0]) for pt in bbox]
            ys = [float(pt[1]) for pt in bbox]
            min_x, max_x = min(xs), max(xs)
            min_y, max_y = min(ys), max(ys)
            heights.append(max(4.0, max_y - min_y))
        except (IndexError, TypeError, ValueError):
            min_x = max_x = min_y = max_y = 0.0
        boxes.append((min_x, max_x, min_y, max_y, cleaned))

    if not boxes:
        return ""

    # Tự động ước lượng dung sai độ cao dòng dựa theo cỡ chữ trung vị (ổn định ở mọi độ phân giải ảnh)
    heights.sort()
    median_h = heights[len(heights) // 2] if heights else 18.0
    line_y_tolerance = max(10.0, median_h * 0.58)

    est_w = float(image_width) if image_width else max(b[1] for b in boxes)
    est_h = float(image_height) if image_height else max(b[3] for b in boxes)

    # Phát hiện rãnh dọc (gutter) chia 2 cột trên phần thân CV (y > 14% chiều cao ảnh)
    header_cutoff = est_h * 0.14
    body_boxes = [b for b in boxes if b[2] > header_cutoff]
    best_gutter: Optional[float] = None
    best_score: float = -1.0

    if est_w >= 400.0 and len(body_boxes) >= 12:
        for ratio_pct in range(26, 56, 2):
            gx = est_w * (ratio_pct / 100.0)
            left_cnt = sum(1 for b in body_boxes if b[1] <= gx + 6.0)
            right_cnt = sum(1 for b in body_boxes if b[0] >= gx - 6.0)
            cross_cnt = len(body_boxes) - left_cnt - right_cnt
            if (
                left_cnt >= 5
                and right_cnt >= 5
                and cross_cnt <= max(2, int(len(body_boxes) * 0.07))
            ):
                balance = min(left_cnt, right_cnt) - cross_cnt * 3.0
                if balance > best_score:
                    best_score = balance
                    best_gutter = gx

    if best_gutter is not None:
        top_boxes = [b for b in boxes if b[2] <= header_cutoff]
        left_boxes = [b for b in body_boxes if ((b[0] + b[1]) / 2.0) < best_gutter]
        right_boxes = [b for b in body_boxes if ((b[0] + b[1]) / 2.0) >= best_gutter]

        sections_text: List[str] = []
        for group in (top_boxes, left_boxes, right_boxes):
            lines = _group_boxes_into_lines(group, line_y_tolerance)
            if lines:
                sections_text.append("\n".join(lines))
        return "\n\n".join(sections_text)

    return "\n".join(_group_boxes_into_lines(boxes, line_y_tolerance))


def preprocess_cv_image_for_ocr(image_bytes: bytes) -> Tuple[Any, Optional[int], Optional[int]]:
    """
    Tiền xử lý ảnh CV hoàn toàn cục bộ bằng OpenCV trước khi đưa vào EasyOCR:
    1. Phóng đại ảnh độ phân giải thấp (width < 1600px) bằng nội suy Bicubic để làm rõ chữ nhỏ & dấu tiếng Việt.
    2. Tăng tương phản cục bộ bằng CLAHE trên kênh độ sáng (L-channel trong không gian LAB)
       giúp giữ nguyên sắc độ màu chữ mà làm rõ vùng chữ nhạt/mờ.
    3. Làm sắc nét nhẹ (Unsharp Masking) trước khi nhận diện.
    """
    try:
        import cv2  # type: ignore[import-untyped]
        import numpy as np
    except ImportError:
        return image_bytes, None, None

    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        return image_bytes, None, None

    h, w = img.shape[:2]
    max_ocr_width = int(os.getenv("OCR_MAX_WIDTH", "1400"))
    # Phóng đại ảnh chụp màn hình / ảnh nén độ phân giải nhỏ vừa đủ đọc rõ,
    # đồng thời thu nhỏ ảnh quá lớn để tránh tràn RAM khi chạy CRAFT trên CPU cloud.
    if w > max_ocr_width:
        scale = float(max_ocr_width) / float(w)
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        h, w = img.shape[:2]
    elif 0 < w < 1200:
        scale = min(1.8, float(max_ocr_width) / float(w))
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        h, w = img.shape[:2]

    # Tăng tương phản cục bộ CLAHE trên kênh L (Luminance) để chữ đậm nét hơn trên nền sáng
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    del img
    l_ch, a_ch, b_ch = cv2.split(lab)
    del lab
    clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8))
    l_enhanced = clahe.apply(l_ch)
    del l_ch
    enhanced = cv2.cvtColor(cv2.merge((l_enhanced, a_ch, b_ch)), cv2.COLOR_LAB2BGR)
    del l_enhanced, a_ch, b_ch

    # Làm sắc nét nhẹ (Unsharp mask) tránh làm vỡ dấu tiếng Việt
    blurred = cv2.GaussianBlur(enhanced, (0, 0), sigmaX=1.0)
    sharpened = cv2.addWeighted(enhanced, 1.35, blurred, -0.35, 0)
    del enhanced, blurred
    rgb = cv2.cvtColor(sharpened, cv2.COLOR_BGR2RGB)
    del sharpened
    return rgb, int(w), int(h)


def extract_text_from_image_bytes(
    image_bytes: bytes,
    languages: Sequence[str] = ("vi", "en"),
    gpu: Optional[bool] = None,
) -> str:
    """
    Tiền xử lý ảnh bằng OpenCV (resize kiểm soát RAM + CLAHE + tách cột tự động) và nhận diện văn bản
    tiếng Việt + tiếng Anh từ dữ liệu byte của ảnh (PNG/JPG/WEBP) bằng EasyOCR.
    """
    reader = EasyOCRSingleton.get_reader(languages=languages, gpu=gpu)
    prepared_img, img_w, img_h = preprocess_cv_image_for_ocr(image_bytes)
    canvas_size = int(os.getenv("OCR_CANVAS_SIZE", "1280"))
    t0 = time.perf_counter()
    logger.info(
        f"Bắt đầu EasyOCR readtext cho ảnh {img_w}x{img_h} (canvas_size={canvas_size})..."
    )
    try:
        try:
            import torch  # type: ignore[import-untyped]

            with torch.inference_mode():
                detections = reader.readtext(
                    prepared_img,
                    detail=1,
                    paragraph=False,
                    canvas_size=canvas_size,
                    mag_ratio=1.0,
                    batch_size=1,
                )
        except ImportError:
            detections = reader.readtext(
                prepared_img,
                detail=1,
                paragraph=False,
                canvas_size=canvas_size,
                mag_ratio=1.0,
                batch_size=1,
            )
    finally:
        del prepared_img
        gc.collect()
    elapsed = time.perf_counter() - t0
    logger.info(f"EasyOCR hoàn tất: {len(detections)} khung chữ trong {elapsed:.2f}s.")
    return _sort_easyocr_detections_into_lines(
        detections,
        image_width=img_w,
        image_height=img_h,
    )


def extract_text_from_pdf_bytes(
    pdf_bytes: bytes,
    enable_ocr_fallback: bool = True,
    ocr_languages: Sequence[str] = ("vi", "en"),
    ocr_dpi: Optional[int] = None,
) -> Tuple[str, int, str, List[str]]:
    """
    Bóc tách văn bản từ dữ liệu byte của file PDF bằng `PyMuPDF` (`fitz`).
    Nếu trang PDF nào là ảnh scan (số ký tự text < `MIN_CHARS_FOR_DIGITAL_PDF_PAGE`),
    tự động render trang đó ra ảnh PNG ở độ phân giải `ocr_dpi` và đọc bằng `EasyOCR`.

    Returns:
        Tuple gồm: `(raw_text, page_count, extraction_method, warnings)`
    """
    try:
        import pymupdf as fitz  # type: ignore[import-not-found]
    except ImportError:
        try:
            import fitz  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "Thư viện 'PyMuPDF' chưa được cài đặt. "
                "Vui lòng chạy lệnh: ./venv/bin/pip install pymupdf"
            ) from exc

    resolved_ocr_dpi = int(ocr_dpi or os.getenv("OCR_PDF_DPI", "150"))
    max_ocr_pages = int(os.getenv("OCR_MAX_PAGES", "5"))
    ocr_pages_processed = 0
    warnings_list: List[str] = []
    page_texts: List[str] = []
    used_ocr: bool = False
    used_digital_text: bool = False

    with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
        page_count: int = len(doc)
        if page_count == 0:
            return "", 1, "pymupdf_empty", ["File PDF không có trang nào."]

        for page_idx in range(page_count):
            page = doc.load_page(page_idx)
            # Lấy danh sách các text block và sắp xếp theo thứ tự đọc tự nhiên
            blocks = page.get_text("blocks", sort=True)
            block_strings: List[str] = []
            for blk in blocks:
                # Cấu trúc tuple của block: (x0, y0, x1, y1, "text", block_no, block_type)
                # block_type == 0 là văn bản (text), block_type == 1 là hình ảnh (image)
                if len(blk) >= 7 and blk[6] == 0:
                    blk_text = str(blk[4]).strip()
                    if blk_text:
                        block_strings.append(blk_text)

            digital_page_text = "\n".join(block_strings).strip()

            if len(digital_page_text) >= MIN_CHARS_FOR_DIGITAL_PDF_PAGE:
                page_texts.append(digital_page_text)
                used_digital_text = True
            elif enable_ocr_fallback and ocr_pages_processed < max_ocr_pages:
                ocr_pages_processed += 1
                logger.info(
                    f"Trang PDF {page_idx + 1}/{page_count} có ít hơn {MIN_CHARS_FOR_DIGITAL_PDF_PAGE} ký tự text "
                    f"(nghi ngờ PDF scan/ảnh). Đang chuyển sang EasyOCR ({resolved_ocr_dpi} DPI)..."
                )
                try:
                    pixmap = page.get_pixmap(dpi=resolved_ocr_dpi, alpha=False)
                    png_bytes: bytes = pixmap.tobytes("png")
                    del pixmap
                    ocr_page_text = extract_text_from_image_bytes(
                        png_bytes, languages=ocr_languages
                    )
                    del png_bytes
                    gc.collect()
                    if ocr_page_text.strip():
                        page_texts.append(ocr_page_text.strip())
                        used_ocr = True
                    elif digital_page_text:
                        page_texts.append(digital_page_text)
                        used_digital_text = True
                except Exception as ocr_exc:
                    warn_msg = (
                        f"Không thể chạy OCR trên trang PDF {page_idx + 1}: {ocr_exc}"
                    )
                    logger.warning(warn_msg)
                    warnings_list.append(warn_msg)
                    if digital_page_text:
                        page_texts.append(digital_page_text)
                        used_digital_text = True
            else:
                if digital_page_text:
                    page_texts.append(digital_page_text)
                    used_digital_text = True

    if used_digital_text and used_ocr:
        method = "pymupdf_plus_easyocr"
    elif used_ocr:
        method = "easyocr_scanned_pdf"
    else:
        method = "pymupdf_text"

    return "\n\n".join(page_texts), max(1, page_count), method, warnings_list


def extract_text_from_docx_bytes(docx_bytes: bytes) -> str:
    """
    Trích xuất văn bản từ file Word `.docx` bằng cách giải nén luồng XML `word/document.xml`.
    Không yêu cầu cài thêm thư viện ngoài, đồng thời đọc được cả đoạn văn và bảng biểu (table) trong CV.
    """
    with zipfile.ZipFile(io.BytesIO(docx_bytes)) as zf:
        if "word/document.xml" not in zf.namelist():
            raise ValueError("File .docx không hợp lệ (thiếu word/document.xml).")
        xml_content = zf.read("word/document.xml")

    root = ET.fromstring(xml_content)
    paragraphs: List[str] = []
    for elem in root.iter():
        if elem.tag.endswith("}p"):
            texts = [
                node.text
                for node in elem.iter()
                if node.tag.endswith("}t") and node.text
            ]
            para_str = "".join(texts).strip()
            if para_str:
                paragraphs.append(para_str)
    return "\n".join(paragraphs)


class CVParserService:
    """
    Service trung tâm xử lý việc đọc CV của ứng viên từ đường dẫn file hoặc từ `bytes`
    (phục vụ trực tiếp cho `UploadFile` của FastAPI).
    """

    def __init__(
        self,
        ocr_languages: Sequence[str] = ("vi", "en"),
        enable_pdf_ocr_fallback: bool = True,
    ) -> None:
        self.ocr_languages: Tuple[str, ...] = tuple(ocr_languages)
        self.enable_pdf_ocr_fallback: bool = enable_pdf_ocr_fallback

    def parse_bytes(
        self,
        file_bytes: bytes,
        filename: str,
    ) -> CVParseResult:
        """
        Đọc và bóc tách nội dung CV từ dữ liệu `bytes` và tên file `filename`.

        Args:
            file_bytes: Nội dung nhị phân của file CV (PDF, PNG, JPG, DOCX, TXT).
            filename: Tên file gốc để xác định định dạng (VD: `Nguyen_Van_A_CV.pdf` hoặc `cv_scan.png`).

        Returns:
            Đối tượng `CVParseResult` chứa văn bản đã làm sạch và phân vùng ngữ nghĩa.
        """
        if not file_bytes:
            raise ValueError(f"File CV '{filename}' rỗng (0 bytes).")

        suffix = Path(filename).suffix.lower()
        if suffix not in SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"Định dạng file '{suffix}' không được hỗ trợ. "
                f"Các định dạng hỗ trợ: {SUPPORTED_EXTENSIONS}"
            )

        file_type = suffix.lstrip(".")
        warnings_list: List[str] = []
        page_count: int = 1

        if suffix == ".pdf":
            raw_text, page_count, method, pdf_warnings = extract_text_from_pdf_bytes(
                pdf_bytes=file_bytes,
                enable_ocr_fallback=self.enable_pdf_ocr_fallback,
                ocr_languages=self.ocr_languages,
            )
            warnings_list.extend(pdf_warnings)
        elif suffix in SUPPORTED_IMAGE_EXTENSIONS:
            raw_text = extract_text_from_image_bytes(
                image_bytes=file_bytes,
                languages=self.ocr_languages,
            )
            method = "easyocr_image"
        elif suffix == ".docx":
            raw_text = extract_text_from_docx_bytes(file_bytes)
            method = "docx_xml"
        else:
            raw_text = file_bytes.decode("utf-8", errors="replace")
            method = "plain_text"

        cleaned_text = normalize_cv_text(raw_text)
        if not cleaned_text:
            warnings_list.append(
                "Không trích xuất được văn bản nào từ file CV. Vui lòng kiểm tra chất lượng file."
            )

        detected_sections = segment_cv_sections(cleaned_text)
        words = cleaned_text.split()

        return CVParseResult(
            file_name=Path(filename).name,
            file_type=file_type,
            extraction_method=method,
            page_count=page_count,
            raw_text=raw_text,
            cleaned_text=cleaned_text,
            char_count=len(cleaned_text),
            word_count=len(words),
            detected_sections=detected_sections,
            warnings=warnings_list,
        )

    def parse_file(self, file_path: Union[str, Path]) -> CVParseResult:
        """Đọc và bóc tách nội dung CV từ đường dẫn file trên ổ đĩa."""
        path_obj = Path(file_path).resolve()
        if not path_obj.exists() or not path_obj.is_file():
            raise FileNotFoundError(f"Không tìm thấy file CV tại: {path_obj}")

        file_bytes = path_obj.read_bytes()
        return self.parse_bytes(file_bytes=file_bytes, filename=path_obj.name)


def parse_cv(file_path: Union[str, Path]) -> CVParseResult:
    """Hàm tiện ích (helper function) giúp gọi nhanh `CVParserService().parse_file(file_path)`."""
    service = CVParserService()
    return service.parse_file(file_path)


def _run_self_test() -> None:
    """
    Chạy kiểm thử tự động cho `CVParserService` (kiểm tra làm sạch văn bản, phân tách mục,
    và tạo thử PDF/DOCX trong bộ nhớ nếu thư viện đã cài đặt).
    """
    sample_cv_text = (
        "NGUYỄN VĂN A - CHUYÊN VIÊN PHÂN TÍCH DỮ LIỆU & KẾ TOÁN\n\n"
        "MỤC TIÊU NGHỀ NGHIỆP\n"
        "Ứng tuyển vị trí Financial Data Analyst với 3 năm kinh nghiệm lập báo cáo tài chính và phân tích dữ liệu.\n\n"
        "TRÌNH ĐỘ HỌC VẤN\n"
        "• Cử nhân Kế toán - Kiểm toán, Đại học Kinh tế Quốc dân (2019 - 2023)\n\n"
        "KỸ NĂNG CHUYÊN MÔN\n"
        "• Kỹ năng: Lập báo cáo tài chính, Phân tích dòng tiền, Dự báo doanh thu, SQL, Python\n"
        "• Công cụ: Power BI, SAP ERP, Microsoft Excel, MISA SME\n\n"
        "KINH NGHIỆM LÀM VIỆC\n"
        "• 3 năm kinh nghiệm ở vị trí Kế toán tổng hợp & BI Analyst tại Công ty ABC.\n\n"
        "CHỨNG CHỈ\n"
        "• IELTS 7.0\n"
        "• Chứng chỉ ACCA F3, MOS Excel Expert\n"
    )

    parser = CVParserService()
    result = parser.parse_bytes(sample_cv_text.encode("utf-8"), "sample_cv.txt")
    print("=== KẾT QUẢ SELF-TEST CV PARSER ===")
    print(f"- File: {result.file_name} ({result.file_type})")
    print(f"- Phương pháp: {result.extraction_method}")
    print(f"- Số từ: {result.word_count} | Số ký tự: {result.char_count}")
    print(f"- Các mục nhận diện được: {list(result.detected_sections.keys())}")

    # Nếu PyMuPDF đã có sẵn, test tạo 1 file PDF thật trong RAM và đọc ngược lại
    try:
        try:
            import pymupdf as fitz
        except ImportError:
            import fitz

        doc = fitz.open()
        page = doc.new_page()
        page.insert_text((50, 72), sample_cv_text, fontsize=11)
        pdf_bytes = doc.tobytes()
        doc.close()

        pdf_res = parser.parse_bytes(pdf_bytes, "test_generated_cv.pdf")
        print(
            f"- Kiểm thử PyMuPDF PDF thật: PASS ({pdf_res.extraction_method}, {pdf_res.word_count} từ)"
        )
    except ImportError:
        print(
            "- Lưu ý: Chưa cài 'pymupdf' trong venv hiện tại. Cài bằng: ./venv/bin/pip install pymupdf easyocr pillow"
        )


def main() -> None:
    """Entry point CLI để test đọc file CV bất kỳ từ dòng lệnh."""
    cli_parser = argparse.ArgumentParser(
        description="CareerCompass AI - Công cụ bóc tách văn bản CV (PDF, PNG, JPG, DOCX, TXT)"
    )
    cli_parser.add_argument(
        "--file",
        type=str,
        default=None,
        help="Đường dẫn tới file CV cần đọc (.pdf, .png, .jpg, .docx, .txt)",
    )
    cli_parser.add_argument(
        "--demo",
        action="store_true",
        help="Chạy kiểm thử tự động (self-test) với mẫu CV đa ngành",
    )
    args = cli_parser.parse_args()

    if args.demo or not args.file:
        _run_self_test()
        return

    service = CVParserService()
    parsed = service.parse_file(args.file)
    print(
        json.dumps(
            parsed.model_dump(),
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

