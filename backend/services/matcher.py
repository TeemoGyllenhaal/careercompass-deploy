"""
Module: backend/services/matcher.py
Mô tả: Bộ máy Phân tích Lỗ hổng Kỹ năng (Skill Gap Engine - Bài toán 1-vs-1) cho CareerCompass AI.
Cải tiến kiến trúc tách biệt luồng CV vs JD & Đối sánh 3 tầng công bằng:
1. Tách riêng `extract_cv_entities()` (Section-aware + Lọc PII + Bóc danh sách `Tools: A, B` +
   Tính tổng thâm niên từ mốc thời gian + NER) và `extract_jd_entities()` (NER + Entity Sanitizer).
2. Bộ lọc mảnh vỡ NER (`sanitize_and_repair_entity`) loại bỏ các cụm bị cắt gãy vô nghĩa.
3. Đối sánh 3 tầng:
   - Tầng 1: Khớp chính xác + Từ điển đồng nghĩa & Ánh xạ chuyên ngành bằng cấp song ngữ Anh-Việt.
   - Tầng 2: Gom nhóm công nghệ thay thế (`ALTERNATIVE_TECH_GROUPS` / OR-clusters) chống phình mẫu số.
   - Tầng 3: Cross-lingual Semantic Entity Matching bằng `paraphrase-multilingual-MiniLM-L12-v2` sẵn có.
4. Công thức Hybrid Score kết hợp Entity Coverage + Global Semantic Similarity và trích xuất
   `extra_strengths` (Năng lực nổi bật bổ sung của ứng viên ngoài JD).
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import unicodedata
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from backend.services.cv_parser import segment_cv_sections

logger = logging.getLogger(__name__)
if not logger.handlers:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - [%(levelname)s] - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

BASE_DIR: Path = Path(__file__).resolve().parent.parent.parent
DEFAULT_NER_MODEL_DIR: Path = BASE_DIR / "model_training" / "best_ner_model"
LOCAL_EMBEDDING_MODEL_DIR: Path = BASE_DIR / "model_training" / "embedding_model"
DEFAULT_EMBEDDING_MODEL: str = "paraphrase-multilingual-MiniLM-L12-v2"

ENTITY_CATEGORIES: Tuple[str, ...] = (
    "SKILL",
    "TOOL",
    "DEGREE",
    "EXPERIENCE",
    "CERTIFICATE",
)

# Trọng số mặc định cho 5 nhóm thực thể (Tổng = 1.00)
DEFAULT_CATEGORY_WEIGHTS: Dict[str, float] = {
    "SKILL": 0.35,
    "TOOL": 0.25,
    "EXPERIENCE": 0.20,
    "DEGREE": 0.10,
    "CERTIFICATE": 0.10,
}

# Ngưỡng tin cậy tối ưu cho từng nhãn NER trên mô hình XLM-RoBERTa đã lọc sạch Silver Labels
DEFAULT_LABEL_CONFIDENCE_THRESHOLDS: Dict[str, float] = {
    "SKILL": 0.45,
    "TOOL": 0.40,
    "DEGREE": 0.45,
    "EXPERIENCE": 0.45,
    "CERTIFICATE": 0.40,
}

# Từ điển chuẩn hóa từ đồng nghĩa đa ngành & song ngữ Anh-Việt
SYNONYM_MAP: Dict[str, str] = {
    # --- Ngành IT & Data / AI ---
    "reactjs": "react",
    "react.js": "react",
    "react js": "react",
    "nodejs": "node.js",
    "node js": "node.js",
    "node": "node.js",
    "vuejs": "vue.js",
    "vue js": "vue.js",
    "vue": "vue.js",
    "nextjs": "next.js",
    "next js": "next.js",
    "nestjs": "nest.js",
    "nest js": "nest.js",
    "angularjs": "angular",
    "js": "javascript",
    "ecmascript": "javascript",
    "ts": "typescript",
    "py": "python",
    "python3": "python",
    "golang": "go",
    "c sharp": "c#",
    "dotnet": ".net",
    ".net core": ".net",
    "asp.net": ".net",
    "postgres": "postgresql",
    "ms sql": "sql server",
    "microsoft sql server": "sql server",
    "mssql": "sql server",
    "mongo": "mongodb",
    "k8s": "kubernetes",
    "amazon web services": "aws",
    "google cloud platform": "gcp",
    "google cloud": "gcp",
    "microsoft azure": "azure",
    "ci cd": "ci/cd",
    "ci-cd": "ci/cd",
    "ci": "ci/cd",
    "oop": "lập trình hướng đối tượng",
    "object oriented programming": "lập trình hướng đối tượng",
    "restful api": "rest api",
    "restful apis": "rest api",
    "rest apis": "rest api",
    "ai": "trí tuệ nhân tạo",
    "artificial intelligence": "trí tuệ nhân tạo",
    "ml": "machine learning",
    "học máy": "machine learning",
    "dl": "deep learning",
    "học sâu": "deep learning",
    "nlp": "natural language processing",
    "xử lý ngôn ngữ tự nhiên": "natural language processing",
    "cv": "computer vision",
    "thị giác máy tính": "computer vision",
    "nhận diện hình ảnh": "computer vision",
    "huggingface": "hugging face transformers",
    "huggingface transformers": "hugging face transformers",
    "transformers": "hugging face transformers",
    "retrieval-augmented generation": "rag",
    "retrieval augmented generation": "rag",
    "sklearn": "scikit-learn",
    "powerbi": "power bi",
    "ms power bi": "power bi",
    "linux server": "linux",
    "xai": "explainable ai",
    "llm": "llms",
    "code llms": "llms",
    "large language models": "llms",
    "instruction-tuning": "fine-tuning",
    "instruction tuning": "fine-tuning",
    # --- Ngành Kế toán - Tài chính ---
    "bctc": "lập báo cáo tài chính",
    "báo cáo tài chính": "lập báo cáo tài chính",
    "lập bctc": "lập báo cáo tài chính",
    "financial reporting": "lập báo cáo tài chính",
    "financial statements": "lập báo cáo tài chính",
    "misa": "misa sme",
    "phần mềm misa": "misa sme",
    "misa sme.net": "misa sme",
    "fast": "fast accounting",
    "phần mềm fast": "fast accounting",
    "sap": "sap erp",
    "phần mềm sap": "sap erp",
    "ifrs": "chuẩn mực báo cáo tài chính quốc tế ifrs",
    "vas": "chuẩn mực kế toán việt nam vas",
    "kê khai thuế": "quyết toán thuế",
    "báo cáo thuế": "quyết toán thuế",
    # --- Tin học văn phòng (Đa ngành) ---
    "excel": "microsoft excel",
    "ms excel": "microsoft excel",
    "word": "microsoft word",
    "ms word": "microsoft word",
    "powerpoint": "microsoft powerpoint",
    "ms powerpoint": "microsoft powerpoint",
    "ppt": "microsoft powerpoint",
    "tin học văn phòng": "microsoft office",
    "ms office": "microsoft office",
    "office": "microsoft office",
    # --- Ngành Marketing & Sales ---
    "search engine optimization": "seo",
    "tối ưu hóa công cụ tìm kiếm": "seo",
    "google adwords": "google ads",
    "gg ads": "google ads",
    "fb ads": "facebook ads",
    "quảng cáo facebook": "facebook ads",
    "tiktok shop": "tiktok ads",
    "ga4": "google analytics",
    "google analytics 4": "google analytics",
    "b2b": "b2b sales",
    "kinh doanh b2b": "b2b sales",
    "bán hàng b2b": "b2b sales",
    "b2c": "b2c sales",
    "kinh doanh b2c": "b2c sales",
    "bán hàng b2c": "b2c sales",
    "chăm sóc khách hàng": "cskh",
    "customer service": "cskh",
    "tư vấn bán hàng": "bán hàng",
    "kỹ năng bán hàng": "bán hàng",
    "kỹ năng đàm phán": "đàm phán",
    "kỹ năng thương lượng": "đàm phán",
    "negotiation": "đàm phán",
    "kỹ năng giao tiếp": "giao tiếp",
    "communication": "giao tiếp",
    "communication skills": "giao tiếp",
    "làm việc nhóm": "teamwork",
    "kỹ năng làm việc nhóm": "teamwork",
    # --- Ngành Thiết kế (Design) & Cơ khí (Mechanical) ---
    "ps": "adobe photoshop",
    "photoshop": "adobe photoshop",
    "illustrator": "adobe illustrator",
    "adobe ai": "adobe illustrator",
    "premiere": "adobe premiere",
    "premiere pro": "adobe premiere",
    "after effects": "adobe after effects",
    "ae": "adobe after effects",
    "indesign": "adobe indesign",
    "ui/ux": "ui/ux design",
    "ux/ui": "ui/ux design",
    "ui ux": "ui/ux design",
    "thiết kế ui/ux": "ui/ux design",
    "auto cad": "autocad",
    "cad": "autocad",
    "autocad 2d": "autocad",
    "autocad 3d": "autocad",
    "solid works": "solidworks",
    # --- Ngành Nhân sự (HR) ---
    "comp & ben": "c&b",
    "compensation and benefits": "c&b",
    "compensation & benefits": "c&b",
    "tiền lương và phúc lợi": "c&b",
    "talent acquisition": "tuyển dụng",
    "recruitment": "tuyển dụng",
    # --- Bằng cấp & Chuyên ngành song ngữ ---
    "tốt nghiệp đại học": "đại học",
    "bằng đại học": "đại học",
    "trình độ đại học": "đại học",
    "cử nhân": "đại học",
    "bachelor": "đại học",
    "bachelor's": "đại học",
    "bachelor's degree": "đại học",
    "bachelor degree": "đại học",
    "kỹ sư": "đại học",
    "bằng kỹ sư": "đại học",
    "tốt nghiệp cao đẳng": "cao đẳng",
    "bằng cao đẳng": "cao đẳng",
    "trình độ cao đẳng": "cao đẳng",
    "college": "cao đẳng",
    "tốt nghiệp trung cấp": "trung cấp",
    "thạc sĩ": "thạc sĩ",
    "master": "thạc sĩ",
    "master's": "thạc sĩ",
    "tiến sĩ": "tiến sĩ",
    "phd": "tiến sĩ",
    "ph.d": "tiến sĩ",
}

# Bậc trình độ học vấn (bậc cao hơn đáp ứng bậc thấp hơn)
DEGREE_HIERARCHY: Dict[str, int] = {
    "trung cấp": 1,
    "cao đẳng": 2,
    "đại học": 3,
    "bachelor": 3,
    "cử nhân": 3,
    "kỹ sư": 3,
    "thạc sĩ": 4,
    "master": 4,
    "tiến sĩ": 5,
    "phd": 5,
}

# Nhóm chuyên ngành đào tạo song ngữ Anh-Việt (giải quyết lỗi "Bachelor's in IT" vs "Khoa học máy tính")
DEGREE_MAJOR_GROUPS: Dict[str, Set[str]] = {
    "it_cs": {
        "công nghệ thông tin",
        "cntt",
        "khoa học máy tính",
        "kỹ thuật phần mềm",
        "công nghệ phần mềm",
        "khoa học dữ liệu",
        "toán tin",
        "toán - tin",
        "hệ thống thông tin",
        "trí tuệ nhân tạo",
        "mạng máy tính",
        "an toàn thông tin",
        "information technology",
        "computer science",
        "software engineering",
        "data science",
        "information systems",
        "computer engineering",
        "artificial intelligence",
    },
    "accounting_finance": {
        "kế toán",
        "kiểm toán",
        "tài chính",
        "ngân hàng",
        "kinh tế",
        "accounting",
        "auditing",
        "finance",
        "banking",
        "economics",
    },
    "marketing_comm": {
        "marketing",
        "truyền thông",
        "quảng cáo",
        "báo chí",
        "quan hệ công chúng",
        "digital marketing",
        "communications",
        "public relations",
    },
    "business_sales": {
        "quản trị kinh doanh",
        "thương mại",
        "kinh doanh quốc tế",
        "ngoại thương",
        "business administration",
        "commerce",
        "international business",
    },
    "hr_admin": {
        "quản trị nhân lực",
        "nhân sự",
        "luật",
        "hành chính",
        "human resources",
        "human resource management",
        "law",
    },
    "design_arch": {
        "thiết kế đồ họa",
        "thiết kế",
        "mỹ thuật",
        "kiến trúc",
        "nội thất",
        "graphic design",
        "industrial design",
        "architecture",
        "product design",
    },
    "mechanical_eng": {
        "cơ khí",
        "cơ điện tử",
        "tự động hóa",
        "điện",
        "điện tử",
        "kỹ thuật ô tô",
        "chế tạo máy",
        "mechanical engineering",
        "mechatronics",
        "automation",
        "electrical engineering",
    },
}

# Các nhóm công cụ/kỹ năng tương đương hoặc lựa chọn (OR-Clusters) chống phình mẫu số
# Ví dụ: JD liệt kê "PyTorch, TensorFlow" hoặc "AWS, GCP, Azure" -> biết 1 cái trong nhóm là tính đạt nhóm đó!
ALTERNATIVE_TECH_GROUPS: Dict[str, Set[str]] = {
    "dl_frameworks": {"pytorch", "tensorflow", "keras", "jax", "torchvision"},
    "cv_toolkits": {"opencv", "detectron2", "yolo", "mmdetection"},
    "ml_tabular": {"scikit-learn", "lightgbm", "xgboost", "catboost"},
    "llm_models": {
        "gpt", "gpt-4", "openai", "gemini", "claude", "anthropic",
        "llama", "llama 3", "llama 3.1", "llama 3.1 8b",
        "qwen", "qwen2.5", "qwen2.5-coder", "qwen2.5-coder 7b",
        "deepseek", "deepseek-coder", "codet5+", "code llms", "llms", "llm",
    },
    "agent_frameworks": {"langchain", "langgraph", "llamaindex", "adk", "autogen", "crewai"},
    "llm_stack": {"hugging face transformers", "transformers", "peft", "qlora", "lora", "vllm"},
    "vector_databases": {"faiss", "milvus", "qdrant", "pinecone", "chromadb", "chroma", "weaviate", "pgvector"},
    "nosql_databases": {"mongodb", "firebase", "firestore", "dynamodb", "cassandra", "redis", "nosql"},
    "cloud_platforms": {"aws", "gcp", "azure"},
    "mlops_platforms": {"mlflow", "wandb", "kubeflow", "dvc", "airflow"},
    "ci_cd_tools": {"ci/cd", "github actions", "gitlab ci", "jenkins", "circleci"},
    "container_orch": {"docker", "kubernetes", "kubernete", "podman"},
    "python_web": {"fastapi", "django", "flask"},
    "js_frontend": {"react", "vue.js", "angular", "next.js"},
    "relational_db": {"postgresql", "mysql", "sql server", "oracle", "sqlite", "sql"},
    "accounting_erp": {"misa sme", "sap erp", "fast accounting", "bravo"},
    "bi_visualization": {"power bi", "tableau", "looker", "metabase"},
    "ui_design": {"figma", "sketch", "adobe xd"},
    "cad_3d": {"autocad", "solidworks", "catia", "revit"},
    "digital_ads": {"google ads", "facebook ads", "tiktok ads"},
}

# Danh sách ngôn ngữ lập trình (khi JD liệt kê nhiều ngôn ngữ kiểu Python/Go/C/C++ và CV đã đạt >= 1 ngôn ngữ,
# ngôn ngữ còn lại được hiển thị là kỹ năng thêm và không trừ điểm nặng)
PROGRAMMING_LANGUAGES_SET: Set[str] = {
    "python", "go", "golang", "c", "c++", "c/c++", "java", "c#", "rust",
    "typescript", "javascript", "php", "ruby", "kotlin", "swift", "dart", "scala",
}

ENTITY_TO_CLUSTER: Dict[str, str] = {}
for _cluster_name, _members in ALTERNATIVE_TECH_GROUPS.items():
    for _m in _members:
        ENTITY_TO_CLUSTER[_m] = _cluster_name

# Các từ đệm đầu cụm cần bỏ khi chuẩn hóa
STOP_PREFIX_PATTERN: re.Pattern[str] = re.compile(
    r"^(?:k[ỹĩ] năng|phần mềm|công cụ|trình độ|tốt nghiệp|bằng cấp|bằng|chứng chỉ|chuyên ngành|ngành|sử dụng thành thạo|thành thạo|biết sử dụng|ưu tiên biết|có kinh nghiệm về)\s+",
    re.IGNORECASE,
)

# Các từ đơn / mảnh gãy vô nghĩa do NER cắt cụt (lọc bỏ để không làm sai lệch điểm)
NOISE_SINGLE_WORDS: Set[str] = {
    "chính",
    "ngành",
    "chuyên",
    "bằng",
    "cấp",
    "trình",
    "độ",
    "viên",
    "năm",
    "tháng",
    "tốt",
    "khá",
    "giỏi",
    "years",
    "year",
    "months",
    "month",
    "chuẩn",
    "đánh",
    "xử lý",
    "learning",
    "open",
    "case",
    "story",
    "rules",
    "vector",
    "computer",
    "code",
    "hash",
    "allocation",
    "caching",
    "docx",
    "docx/excel",
    "google drive",
    "on-premise/gpu",
    "server/cloud",
    "nghiệm mô hình",
    "tối ưu & triển",
    "định phạm vi",
    "skills",
    "tools",
    "experience",
    "software",
    "system",
    "work",
    "data",
    "project",
    "projects",
    "personal project",
    "7b/1.5b",
    "1.5b",
    "7b",
    "3.1",
    "devign",
    "reveal",
    "fuzzy",
}

# Các cụm tiêu đề/dòng dự án hoặc địa danh hay bị OCR dính đuôi vào tên công cụ / bằng cấp
CV_TRAILING_HEADER_BLEED_RE: re.Pattern[str] = re.compile(
    r"\s+(?:personal\s+project|graduation\s+thesis|capstone\s+project|academic\s+project|"
    r"ho\s+chi\s+minh\s+city|ha\s+noi|da\s+nang|hue\s+city|vietnam|graduated.*)$",
    flags=re.IGNORECASE,
)

# Từ khóa xác nhận chuỗi EXPERIENCE thực sự nói về kinh nghiệm làm việc (tránh "6 years of university certificates")
VALID_EXPERIENCE_CONTEXT_RE: re.Pattern[str] = re.compile(
    r"(?:kinh\s+nghiệm|experience|\bexp\b|fresher|intern|senior|junior|thâm\s+niên|"
    r"làm\s+việc|công\s+tác|trở\s+lên|tối\s+thiểu|ít\s+nhất|chưa\s+có|không\s+yêu\s+cầu)",
    flags=re.IGNORECASE,
)

# Mảnh số/tham số model đứng riêng lẻ (VD: "1.5B", "3.1", "220M", "7B")
NUMERIC_PARAM_FRAGMENT_RE: re.Pattern[str] = re.compile(
    r"^\d+(?:[./]\d+)?[bBmMkK]?$",
)

BROKEN_START_RE: re.Pattern[str] = re.compile(
    r"^(?:&|/|và\s+|hoặc\s+|của\s+|với\s+|cho\s+|định\s+|dựng\s+|nghiệm\s+|triển\s+)",
    re.IGNORECASE,
)
BROKEN_END_RE: re.Pattern[str] = re.compile(
    r"(?:\s+&|\s+và|\s+hoặc|\s+của|\s+triển)$",
    re.IGNORECASE,
)

# Quy tắc suy diễn nền tảng đa ngành (ứng viên sở hữu công nghệ chuyên sâu tự động đáp ứng kỹ năng nền tảng)
FOUNDATIONAL_SKILL_IMPLICATIONS: Dict[str, Set[str]] = {
    "deep learning": {"pytorch", "tensorflow", "keras", "jax", "hugging face transformers", "qlora", "peft", "lora", "llms"},
    "machine learning": {"pytorch", "tensorflow", "scikit-learn", "lightgbm", "xgboost", "hugging face transformers", "qlora", "peft", "llms"},
    "phân tích dữ liệu": {"pandas", "power bi", "tableau", "scikit-learn", "sql", "microsoft excel"},
    "trí tuệ nhân tạo": {"pytorch", "tensorflow", "hugging face transformers", "llms", "machine learning", "deep learning", "explainable ai"},
    "backend": {"fastapi", "django", "flask", "node.js", "nest.js", "spring boot", "rest api"},
    "rest": {"fastapi", "django", "flask", "node.js", "rest api", "google maps api", "api throttling"},
    "rest api": {"fastapi", "django", "flask", "node.js", "rest", "google maps api", "api throttling"},
    "api design": {"fastapi", "django", "flask", "node.js", "rest api", "graphql", "grpc", "google maps api"},
    "lập báo cáo tài chính": {"misa sme", "sap erp", "fast accounting", "quyết toán thuế"},
    "digital marketing": {"google ads", "facebook ads", "tiktok ads", "seo", "google analytics"},
    "thiết kế đồ họa": {"adobe photoshop", "adobe illustrator", "adobe indesign", "figma"},
    "thiết kế cơ khí": {"autocad", "solidworks", "catia", "revit"},
}

# Danh sách các từ khóa chứng chỉ thực thụ (dùng word boundary \b để tránh nhận nhầm tên hội nghị như ICPADS -> CPA)
REAL_CERTIFICATE_PATTERN: re.Pattern[str] = re.compile(
    r"(?:\b(?:ielts|toeic|toefl|jlpt|hsk|topik|acca|cpa|cfa|pmp|mos|ic3|ccna|ccnp|ceh|cissp|comptia|pspo|psm|istqb)\b|kế toán trưởng|aws\s+certified|azure\s+certified|google\s+certified|chứng chỉ|certification|diploma)",
    re.IGNORECASE,
)

# Nhãn dòng liệt kê dạng "Tools: A, B, C" phổ biến trong CV tiếng Việt & tiếng Anh
CV_LIST_LINE_PATTERNS: Tuple[Tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(
            r"^(?:tools?|technologies|tech\s*stack|frameworks?\s*(?:&|and)?\s*devops|languages?|programming\s+languages?|technical|công cụ|phần mềm|ngôn ngữ lập trình)\s*:\s*(.+)$",
            re.IGNORECASE,
        ),
        "TOOL",
    ),
    (
        re.compile(
            r"^(?:skills?|core\s+skills?|business\s+analysis|modeling\s*(?:&|and)?\s*system|machine\s+learning\s*(?:&|and)?\s*ai|k[ỹĩ]\s*năng(?:\s+chuyên\s+môn)?|chuyên\s+môn)\s*:\s*(.+)$",
            re.IGNORECASE,
        ),
        "SKILL",
    ),
)

MONTH_MAP: Dict[str, int] = {
    "jan": 1, "january": 1, "tháng 1": 1, "t1": 1,
    "feb": 2, "february": 2, "tháng 2": 2, "t2": 2,
    "mar": 3, "march": 3, "tháng 3": 3, "t3": 3,
    "apr": 4, "april": 4, "tháng 4": 4, "t4": 4,
    "may": 5, "tháng 5": 5, "t5": 5,
    "jun": 6, "june": 6, "tháng 6": 6, "t6": 6,
    "jul": 7, "july": 7, "tháng 7": 7, "t7": 7,
    "aug": 8, "august": 8, "tháng 8": 8, "t8": 8,
    "sep": 9, "sept": 9, "september": 9, "tháng 9": 9, "t9": 9,
    "oct": 10, "october": 10, "tháng 10": 10, "t10": 10,
    "nov": 11, "november": 11, "tháng 11": 11, "t11": 11,
    "dec": 12, "december": 12, "tháng 12": 12, "t12": 12,
}

# Singleton cho SentenceTransformer dùng cho Cross-lingual Semantic Entity Matching
_SEMANTIC_ENCODER: Any = None


def _get_semantic_encoder() -> Any:
    """
    Trả về mô hình `SentenceTransformer` (`paraphrase-multilingual-MiniLM-L12-v2`) theo cơ chế Singleton.
    Ưu tiên tái sử dụng encoder đã nạp sẵn ở `JobRecommender` để tiết kiệm RAM tối đa.
    """
    global _SEMANTIC_ENCODER
    if _SEMANTIC_ENCODER is not None:
        return _SEMANTIC_ENCODER

    try:
        from backend.services.recommender import JobRecommender

        if JobRecommender._instance is not None and hasattr(JobRecommender._instance, "encoder"):
            _SEMANTIC_ENCODER = JobRecommender._instance.encoder
            return _SEMANTIC_ENCODER
    except Exception:
        pass

    try:
        import torch
        from sentence_transformers import SentenceTransformer

        device = "cuda" if torch.cuda.is_available() else "cpu"
        model_src = (
            str(LOCAL_EMBEDDING_MODEL_DIR)
            if (LOCAL_EMBEDDING_MODEL_DIR / "config.json").exists()
            else DEFAULT_EMBEDDING_MODEL
        )
        logger.info(f"Đang nạp Semantic Encoder cho Skill Gap Matching từ '{model_src}'...")
        _SEMANTIC_ENCODER = SentenceTransformer(model_src, device=device)
        return _SEMANTIC_ENCODER
    except Exception as exc:
        logger.warning(f"Không thể nạp Semantic Encoder (fallback sang Set Matching thuần): {exc}")
        return None


def normalize_entity_text(raw_entity: str) -> str:
    """
    Chuẩn hóa chuỗi thực thể về dạng gốc (canonical form) để phục vụ đối sánh đa ngành & song ngữ.
    """
    if not raw_entity:
        return ""

    text = unicodedata.normalize("NFC", raw_entity).strip().lower()
    text = text.strip(" ,.;:!?()[]{}\"'•-–—/\\\n\t")
    text = re.sub(r"\s+", " ", text)

    if not text:
        return ""

    if text in SYNONYM_MAP:
        return SYNONYM_MAP[text]

    stripped_prefix = STOP_PREFIX_PATTERN.sub("", text).strip()
    if stripped_prefix in SYNONYM_MAP:
        return SYNONYM_MAP[stripped_prefix]

    return stripped_prefix if stripped_prefix else text


def _repair_truncated_span(raw_word: str, source_text: str) -> str:
    """Khôi phục các cụm từ chuyên ngành phổ biến bị mô hình NER cắt cụt đầu/đuôi."""
    lower = raw_word.strip().lower()
    src_lower = source_text.lower()
    repairs: Dict[str, Tuple[str, str]] = {
        "story": ("user story", "User Story"),
        "case": ("test case", "Test Case"),
        "rules": ("business rules", "Business Rules"),
        "computer": ("computer vision", "Computer Vision"),
        "ci": ("ci/cd", "CI/CD"),
        "open": ("open banking", "Open Banking"),
        "explainable": ("explainable ai", "Explainable AI"),
        "hugging": ("hugging face transformers", "Hugging Face Transformers"),
    }
    if lower in repairs:
        needle, fixed = repairs[lower]
        if needle in src_lower:
            return fixed
    return raw_word


SKILL_LEADING_FILLER_RE: re.Pattern[str] = re.compile(
    r"^(?:"
    r"thành thạo|sử dụng thành thạo|biết sử dụng|có kinh nghiệm(?:\s+về|\s+trong)?|"
    r"am hiểu(?:\s+về)?|hiểu biết(?:\s+về|\s+sâu)?|khả năng|kỹ năng|kĩ năng|ưu tiên|"
    r"thực hiện|tham gia|"
    r"strong|good|excellent|proven|deep|solid|basic|hands-on|"
    r"proficient\s+(?:in|with)|proficiency\s+(?:in|with)|"
    r"experience\s+(?:in|with)|knowledge\s+of|understanding\s+of|ability\s+to|familiar(?:ity)?\s+with|"
    r"design,\s*develop,\s*(?:and\s+)?maintain(?:\s+features\s+in)?|"
    r"troubleshoot,\s*debug,\s*(?:and\s+)?optimize|"
    r"(?:develop|build|implement|support|conduct|gather)"
    r"(?:\s+and\s+(?:maintain|support|develop|systematize|execute|optimize))?"
    r"(?:\s+(?:features\s+in|components\s+of|in-depth|new|innovative|responsive,?|real-time|high-performance,?))*"
    r")\s+",
    flags=re.IGNORECASE,
)

SKILL_LEADING_ADJECTIVE_RE: re.Pattern[str] = re.compile(
    r"^(?:high-performance,?|in-depth|new|innovative|responsive,?|real-time)\s+",
    flags=re.IGNORECASE,
)

SKILL_TRAILING_FILLER_RE: re.Pattern[str] = re.compile(
    r"\s+(?:tasks?|skills?|principles?|capabilities)$",
    flags=re.IGNORECASE,
)


def _trim_skill_filler(raw_skill: str) -> str:
    """
    Gọt bỏ tiền tố động từ mô tả nhiệm vụ / tính từ dẫn chuyện ở đầu nhãn `SKILL`
    (VD: `Build and support AI pipelines` -> `AI pipelines`, `strong facilitation skills` -> `facilitation`),
    giữ nguyên các cụm chuyên môn lõi (`quản lý dự án`, `lập báo cáo tài chính`, `Design-Thinking`).
    """
    trimmed = raw_skill.strip()
    for _ in range(4):
        next_val = SKILL_LEADING_FILLER_RE.sub("", trimmed).strip(" ,.;:-/")
        if next_val == trimmed:
            next_val = SKILL_LEADING_ADJECTIVE_RE.sub("", trimmed).strip(" ,.;:-/")
        if next_val == trimmed or len(next_val) < 3:
            break
        trimmed = next_val

    tail_trimmed = SKILL_TRAILING_FILLER_RE.sub("", trimmed).strip(" ,.;:-/")
    if len(tail_trimmed) >= 3:
        trimmed = tail_trimmed
    return trimmed


def sanitize_entity_candidate(
    raw_word: str,
    label: str,
    source_text: str = "",
) -> Optional[str]:
    """
    Bộ lọc & làm sạch thực thể (`Entity Sanitizer`):
    - Khôi phục các cụm chuyên ngành bị cắt cụt dựa trên ngữ cảnh gốc.
    - Gọt bỏ động từ/tính từ dẫn chuyện thừa ở đầu nhãn `SKILL` để giữ cụm kỹ năng lõi.
    - Loại bỏ mảnh vỡ cụt đầu/cụt đuôi (`& xử lý`, `Đánh`, `Chuẩn`, `years`, `nghiệm mô hình`...).
    - Loại bỏ thực thể `EXPERIENCE` không chứa con số hay mốc kinh nghiệm hợp lệ.
    """
    if not raw_word:
        return None
    cleaned = unicodedata.normalize("NFC", raw_word).strip(" ,.;:!?•-\n\t/")
    cleaned = re.sub(r"\s+", " ", cleaned)
    # Chỉ gọt cặp ngoặc bao toàn bộ chuỗi (VD: "(Python)" -> "Python"), giữ nguyên ngoặc cân bằng bên trong như "Oracle Certified Associate (OCA)"
    if (cleaned.startswith("(") and cleaned.endswith(")") and cleaned.count("(") == 1 and cleaned.count(")") == 1) or (
        cleaned.startswith("[") and cleaned.endswith("]") and cleaned.count("[") == 1 and cleaned.count("]") == 1
    ):
        cleaned = cleaned[1:-1].strip()
    # Gọt dấu ngoặc đóng/mở lẻ ở 2 đầu (unbalanced)
    while cleaned.endswith(")") and cleaned.count(")") > cleaned.count("("):
        cleaned = cleaned[:-1].strip()
    while cleaned.startswith(")") or (cleaned.startswith("(") and cleaned.count("(") > cleaned.count(")")):
        cleaned = cleaned[1:].strip()
    # Khắc phục ngoặc đơn mở thiếu ngoặc đóng:
    # - Nếu thêm ')' khớp nguyên văn trong source_text (VD: "Oracle Certified Associate (OCA" -> "... (OCA)"), khôi phục ngoặc đóng.
    # - Ngược lại (cắt cụt giữa câu như "RAG (Retrieval-Augmented"), cắt bỏ phần ngoặc cụt.
    if "(" in cleaned and ")" not in cleaned:
        if source_text and (cleaned + ")").lower() in source_text.lower():
            cleaned = cleaned + ")"
        else:
            cleaned = cleaned.split("(", 1)[0].strip()
    if len(cleaned) < 2:
        return None

    # Loại bỏ mảnh số/tham số model tách lẻ (VD: "1.5B", "3.1", "220M") ở SKILL/TOOL
    if label in {"SKILL", "TOOL"} and NUMERIC_PARAM_FRAGMENT_RE.match(cleaned):
        return None

    # Cắt phần tiêu đề dự án / địa danh bị OCR nối liền vào đuôi thực thể (VD: "Streamlit Personal Project" -> "Streamlit")
    if label in {"TOOL", "DEGREE"}:
        bleed_fixed = CV_TRAILING_HEADER_BLEED_RE.sub("", cleaned).strip(" ,.;:-/")
        if len(bleed_fixed) >= 2:
            cleaned = bleed_fixed

    if source_text:
        cleaned = _repair_truncated_span(cleaned, source_text)

    if label == "SKILL":
        cleaned = _trim_skill_filler(cleaned)
        if len(cleaned) < 2:
            return None

    if BROKEN_START_RE.search(cleaned) or BROKEN_END_RE.search(cleaned):
        return None

    # Bỏ các cụm quá dài (SKILL > 6 từ hoặc thực thể khác > 8 từ không phải thẻ kỹ năng gọn)
    max_words = 6 if label == "SKILL" else 8
    if len(cleaned.split()) > max_words:
        return None

    norm = normalize_entity_text(cleaned)
    if not norm or len(norm) < 2 or norm in NOISE_SINGLE_WORDS:
        return None

    # Riêng EXPERIENCE phải có số năm/tháng hoặc từ khóa không yêu cầu kinh nghiệm
    if label == "EXPERIENCE":
        has_digit = bool(re.search(r"\d", norm))
        is_fresher = any(
            kw in norm
            for kw in ("không yêu cầu", "chưa có kinh nghiệm", "no experience", "fresher")
        )
        if not has_digit and not is_fresher:
            return None

    return cleaned


def _deduplicate_subfragments(items: Sequence[str]) -> List[str]:
    """Loại bỏ các thực thể con bị lặp lại khi đã có cụm đầy đủ hơn (VD: bỏ 'Learning' khi đã có 'Machine Learning')."""
    unique: List[str] = []
    seen_norm: Set[str] = set()
    for it in items:
        n = normalize_entity_text(it)
        if n and n not in seen_norm:
            seen_norm.add(n)
            unique.append(it)

    norm_list = [(orig, normalize_entity_text(orig)) for orig in unique]
    filtered: List[str] = []
    for orig, norm in norm_list:
        is_redundant_sub = False
        # Chỉ loại bỏ từ đơn (1 từ) nếu nó đã nằm trọn trong 1 cụm dài hơn thuộc cùng danh sách
        if len(norm.split()) == 1 and len(norm) >= 4:
            for other_orig, other_norm in norm_list:
                if other_norm != norm and len(other_norm.split()) >= 2:
                    if re.search(r"(?:^|\b)" + re.escape(norm) + r"(?:$|\b)", other_norm):
                        is_redundant_sub = True
                        break
        if not is_redundant_sub:
            filtered.append(orig)
    return filtered


def _expand_slash_alternatives(raw_word: str, label: str) -> List[str]:
    """Tách các công cụ ghép bằng dấu `/` trên JD như `LangChain/LlamaIndex` thành 2 mục sạch nếu không phải tên cố định."""
    keep_intact = {"ci/cd", "ui/ux", "c/c++", "html/css", "tcp/ip", "b2b/b2c"}
    low = raw_word.strip().lower()
    if label in {"TOOL", "SKILL"} and "/" in raw_word and low not in keep_intact:
        parts = [p.strip() for p in raw_word.split("/") if len(p.strip()) >= 2]
        if len(parts) == 2 and all(len(p.split()) <= 3 for p in parts):
            # Không tách kiểu "on-premise/GPU" (đã bị lọc bởi sanitizer)
            return parts
    return [raw_word]


def extract_experience_years(
    exp_strings: Sequence[str],
    is_jd_requirement: bool = False,
) -> Optional[float]:
    """
    Trích xuất số năm kinh nghiệm từ danh sách cụm `EXPERIENCE`.
    - Khi gặp dạng khoảng (VD: "1 - 3 năm kinh nghiệm"), loại bỏ đoạn khoảng đó trước khi quét số đơn
      để tránh lấy nhầm cận trên `3` thay vì mức tối thiểu `1` cho JD.
    """
    if not exp_strings:
        return None

    found_years: List[float] = []
    range_pat = re.compile(
        r"(\d+(?:[.,]\d+)?)\s*[-–—~đến]+\s*(\d+(?:[.,]\d+)?)\s*(?:năm|year|yr|nam)"
    )
    for raw in exp_strings:
        text = unicodedata.normalize("NFC", raw).lower()

        if any(
            kw in text
            for kw in (
                "không yêu cầu kinh nghiệm",
                "chưa có kinh nghiệm",
                "no experience",
                "fresher",
            )
        ):
            found_years.append(0.0)

        for low_str, high_str in range_pat.findall(text):
            low_val = float(low_str.replace(",", "."))
            high_val = float(high_str.replace(",", "."))
            found_years.append(low_val if is_jd_requirement else max(low_val, high_val))

        # Xóa đoạn khoảng đã bắt để không bị single_year_matches bắt trùng cận trên (VD: "3 năm" trong "1 - 3 năm")
        remaining = range_pat.sub(" ", text)

        single_year_matches = re.findall(
            r"(\d+(?:[.,]\d+)?)\s*\+?\s*(?:năm|year|yr|nam)",
            remaining,
        )
        for y_str in single_year_matches:
            found_years.append(float(y_str.replace(",", ".")))

        month_matches = re.findall(
            r"(\d+(?:[.,]\d+)?)\s*\+?\s*(?:tháng|month|thang)",
            remaining,
        )
        for m_str in month_matches:
            months = float(m_str.replace(",", "."))
            found_years.append(round(months / 12.0, 2))

    if not found_years:
        return None
    return min(found_years) if is_jd_requirement else max(found_years)


def extract_cv_date_range_years(cv_text: str) -> Optional[float]:
    """
    Tính tổng số năm kinh nghiệm thực tế từ các khoảng thời gian công tác trong CV
    (VD: `Jul 2025 - Present`, `03/2021 - 08/2024`, `2021 - 2024`) và gộp các khoảng chồng lấp.
    """
    if not cv_text:
        return None

    now = datetime.now()
    current_ym = now.year * 12 + now.month
    intervals: List[Tuple[int, int]] = []

    def _to_ym(month: int, year: int) -> int:
        return year * 12 + max(1, min(12, month))

    # Mẫu 1: "Jul 2025 - Present" / "Jan 2022 - Dec 2024"
    en_pattern = re.compile(
        r"\b(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t|tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\s+(20\d{2})\s*[-–—~to]+\s*(present|now|current|hiện tại|(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t|tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\s+20\d{2})\b",
        re.IGNORECASE,
    )
    for m_start, y_start, end_part in en_pattern.findall(cv_text):
        sm = MONTH_MAP.get(m_start.lower(), 1)
        sy = int(y_start)
        end_low = end_part.strip().lower()
        if end_low in {"present", "now", "current", "hiện tại"}:
            eym = current_ym
        else:
            parts = end_low.split()
            em = MONTH_MAP.get(parts[0], 12)
            ey = int(parts[1])
            eym = _to_ym(em, ey)
        sym = _to_ym(sm, sy)
        if 0 < (eym - sym) <= 240:
            intervals.append((sym, eym))

    # Mẫu 2: "03/2021 - 08/2024" hoặc "03/2022 - Hiện tại"
    num_pattern = re.compile(
        r"\b(\d{1,2})\s*/\s*(20\d{2})\s*[-–—~đến]+\s*(hiện tại|nay|present|now|\d{1,2}\s*/\s*20\d{2})\b",
        re.IGNORECASE,
    )
    for m_start, y_start, end_part in num_pattern.findall(cv_text):
        sym = _to_ym(int(m_start), int(y_start))
        end_low = end_part.strip().lower()
        if end_low in {"hiện tại", "nay", "present", "now"}:
            eym = current_ym
        else:
            em_s, ey_s = [p.strip() for p in end_low.split("/")]
            eym = _to_ym(int(em_s), int(ey_s))
        if 0 < (eym - sym) <= 240:
            intervals.append((sym, eym))

    if not intervals:
        return None

    # Gộp các khoảng thời gian chồng lấp để không đếm đúp
    intervals.sort()
    merged: List[Tuple[int, int]] = [intervals[0]]
    for start_m, end_m in intervals[1:]:
        prev_s, prev_e = merged[-1]
        if start_m <= prev_e:
            merged[-1] = (prev_s, max(prev_e, end_m))
        else:
            merged.append((start_m, end_m))

    total_months = sum(e - s for s, e in merged)
    return round(total_months / 12.0, 1) if total_months >= 3 else None


def _split_text_into_chunks(text: str, max_words: int = 130) -> List[str]:
    """Chia văn bản dài thành các đoạn ~130 từ để không vượt giới hạn 512 subword của XLM-RoBERTa."""
    paragraphs = [p.strip() for p in re.split(r"\n+", text) if p.strip()]
    chunks: List[str] = []
    current_lines: List[str] = []
    current_words: int = 0

    for para in paragraphs:
        w_count = len(para.split())
        if w_count > max_words:
            if current_lines:
                chunks.append("\n".join(current_lines))
                current_lines = []
                current_words = 0
            words = para.split()
            for idx in range(0, len(words), max_words):
                chunks.append(" ".join(words[idx : idx + max_words]))
            continue

        if current_words + w_count > max_words and current_lines:
            chunks.append("\n".join(current_lines))
            current_lines = [para]
            current_words = w_count
        else:
            current_lines.append(para)
            current_words += w_count

    if current_lines:
        chunks.append("\n".join(current_lines))
    return chunks


class LocalNERExtractor:
    """
    Class quản lý việc nạp mô hình NER từ thư mục local `model_training/best_ner_model`
    bằng `transformers.pipeline` theo cơ chế Singleton.
    """

    _instance: Optional["LocalNERExtractor"] = None

    def __init__(
        self,
        model_dir: Path = DEFAULT_NER_MODEL_DIR,
        confidence_threshold: float = 0.45,
        label_thresholds: Optional[Dict[str, float]] = None,
    ) -> None:
        self.model_dir: Path = Path(model_dir)
        self.confidence_threshold: float = confidence_threshold

        resolved_model_dir: Path = self.model_dir
        if not resolved_model_dir.exists() or not (resolved_model_dir / "config.json").exists():
            hf_repo_id = os.getenv("HF_NER_MODEL_REPO", "").strip()
            if hf_repo_id:
                try:
                    from huggingface_hub import snapshot_download
                except ImportError as exc:
                    raise RuntimeError(
                        "Thiếu thư viện 'huggingface_hub' để tải mô hình NER từ Hugging Face Hub."
                    ) from exc

                logger.info(
                    f"Không thấy mô hình local tại '{self.model_dir}'. "
                    f"Đang tải mô hình NER từ Hugging Face Hub '{hf_repo_id}'..."
                )
                downloaded_dir = snapshot_download(
                    repo_id=hf_repo_id,
                    allow_patterns=[
                        "config.json",
                        "model.safetensors",
                        "tokenizer*",
                        "sentencepiece*",
                        "special_tokens*",
                        "optimal_label_thresholds.json",
                    ],
                    token=os.getenv("HF_TOKEN") or None,
                )
                resolved_model_dir = Path(downloaded_dir)
            else:
                raise FileNotFoundError(
                    f"Không tìm thấy mô hình NER tại '{self.model_dir}' và chưa cấu hình biến môi trường "
                    f"'HF_NER_MODEL_REPO'. Vui lòng kiểm tra lại thư mục model_training/best_ner_model."
                )

        self.resolved_model_dir: Path = resolved_model_dir
        calibrated_path = self.resolved_model_dir / "optimal_label_thresholds.json"
        if label_thresholds is not None:
            self.label_thresholds: Dict[str, float] = dict(label_thresholds)
        elif calibrated_path.exists():
            try:
                loaded = json.loads(calibrated_path.read_text(encoding="utf-8"))
                self.label_thresholds = {
                    **DEFAULT_LABEL_CONFIDENCE_THRESHOLDS,
                    **{str(k).upper(): float(v) for k, v in loaded.items()},
                }
            except Exception:
                self.label_thresholds = dict(DEFAULT_LABEL_CONFIDENCE_THRESHOLDS)
        else:
            self.label_thresholds = dict(DEFAULT_LABEL_CONFIDENCE_THRESHOLDS)

        try:
            import torch
            from transformers import (
                AutoModelForTokenClassification,
                AutoTokenizer,
                pipeline,
            )
        except ImportError as exc:
            raise RuntimeError(
                "Thiếu thư viện 'torch' hoặc 'transformers'. "
                "Vui lòng cài đặt: ./venv/bin/pip install torch transformers"
            ) from exc

        device = 0 if torch.cuda.is_available() else -1
        logger.info(
            f"Đang khởi tạo pipeline NER từ '{self.resolved_model_dir}' (device={'CUDA' if device == 0 else 'CPU'})..."
        )
        self.tokenizer = AutoTokenizer.from_pretrained(str(self.resolved_model_dir))
        self.model = AutoModelForTokenClassification.from_pretrained(str(self.resolved_model_dir))
        self.ner_pipeline = pipeline(
            "token-classification",
            model=self.model,
            tokenizer=self.tokenizer,
            aggregation_strategy="simple",
            device=device,
        )

    @classmethod
    def get_singleton(
        cls,
        model_dir: Path = DEFAULT_NER_MODEL_DIR,
        confidence_threshold: float = 0.40,
    ) -> "LocalNERExtractor":
        if cls._instance is None or cls._instance.model_dir != Path(model_dir):
            cls._instance = cls(
                model_dir=model_dir,
                confidence_threshold=confidence_threshold,
            )
        return cls._instance

    def extract_entities(
        self,
        text: str,
        apply_sanitizer: bool = True,
    ) -> Dict[str, List[str]]:
        """
        Nhận đầu vào là văn bản và trả về dictionary gồm 5 nhóm thực thể:
        `SKILL`, `TOOL`, `DEGREE`, `EXPERIENCE`, `CERTIFICATE`.
        """
        entities: Dict[str, List[str]] = {cat: [] for cat in ENTITY_CATEGORIES}
        seen_normalized: Dict[str, Set[str]] = {cat: set() for cat in ENTITY_CATEGORIES}

        if not text or not text.strip():
            return entities

        chunks = _split_text_into_chunks(text)
        for chunk in chunks:
            chunk_len = len(chunk)
            predictions: Sequence[Dict[str, Any]] = self.ner_pipeline(chunk)
            for item in predictions:
                label = str(item.get("entity_group", "")).strip().upper()
                score = float(item.get("score", 0.0))
                min_score = (
                    self.label_thresholds.get(label, self.confidence_threshold)
                    if apply_sanitizer
                    else 0.40
                )
                if label not in entities or score < min_score:
                    continue

                start_pos = item.get("start")
                end_pos = item.get("end")
                if (
                    isinstance(start_pos, int)
                    and isinstance(end_pos, int)
                    and 0 <= start_pos < end_pos <= chunk_len
                ):
                    while start_pos > 0 and re.match(r"[\w./+#-]", chunk[start_pos - 1]):
                        start_pos -= 1
                    while end_pos < chunk_len and re.match(r"[\w+#-]", chunk[end_pos]):
                        end_pos += 1
                    raw_word = chunk[start_pos:end_pos]
                else:
                    raw_word = str(item.get("word", ""))

                for piece in _expand_slash_alternatives(raw_word, label):
                    candidate = (
                        sanitize_entity_candidate(piece, label, source_text=chunk)
                        if apply_sanitizer
                        else piece.strip(" ,.;:!?()[]{}•-\n\t/")
                    )
                    if not candidate:
                        continue
                    norm_key = normalize_entity_text(candidate)
                    if not norm_key or len(norm_key) < 2:
                        continue
                    if norm_key not in seen_normalized[label]:
                        seen_normalized[label].add(norm_key)
                        entities[label].append(candidate)

        if apply_sanitizer:
            for cat in ENTITY_CATEGORIES:
                if cat != "TOOL":
                    entities[cat] = _deduplicate_subfragments(entities[cat])

        return entities


def _strip_cv_pii(text: str) -> str:
    """Lọc thông tin cá nhân (Email, SĐT, URL) khỏi văn bản CV để tránh NER nhận nhầm thành thực thể."""
    cleaned = re.sub(r"https?://\S+|www\.\S+|github\.com/\S+", " ", text, flags=re.IGNORECASE)
    cleaned = re.sub(r"[\w.+-]+@[\w-]+\.[\w.-]+", " ", cleaned)
    cleaned = re.sub(r"(?:\+?84|0)\s*[\d.\-\s]{8,12}\b", " ", cleaned)
    return cleaned


def _extract_structured_cv_lists(cv_text: str) -> Dict[str, List[str]]:
    """
    Bóc tách trực tiếp các dòng liệt kê có cấu trúc phổ biến trong CV (VD: `Tools: Draw.io, StarUML, GitHub`,
    `Languages: Python, Dart, C/C++`, `Business Analysis: Use Case, User Story, Acceptance Criteria`).
    """
    extracted: Dict[str, List[str]] = {"SKILL": [], "TOOL": []}
    for line in cv_text.split("\n"):
        stripped = re.sub(r"^[\-\*•\s]+", "", line).strip()
        if not stripped or ":" not in stripped:
            continue
        for pat, default_cat in CV_LIST_LINE_PATTERNS:
            m = pat.match(stripped)
            if not m:
                continue
            body = m.group(1)
            # Tách theo dấu phẩy bên ngoài ngoặc đơn
            raw_tokens = re.split(r",\s*(?![^()]*\))|;\s*", body)
            for tok in raw_tokens:
                tok_clean = tok.strip(" .;")
                # Nếu có ngoặc giải thích như "PEFT (LoRA, QLoRA NF4)" -> giữ cả gốc và các mục ngắn trong ngoặc
                sub_items: List[str] = []
                paren_match = re.match(r"^([^(]+)\(([^)]+)\)$", tok_clean)
                if paren_match:
                    main_part = paren_match.group(1).strip()
                    inner_part = paren_match.group(2).strip()
                    if main_part:
                        sub_items.append(main_part)
                    for sub in re.split(r"[,/]", inner_part):
                        s_clean = sub.strip()
                        if 2 <= len(s_clean) <= 28:
                            sub_items.append(s_clean)
                else:
                    sub_items.append(tok_clean)

                for item in sub_items:
                    san = sanitize_entity_candidate(item, default_cat, source_text=stripped)
                    if not san:
                        continue
                    norm = normalize_entity_text(san)
                    target_cat = "TOOL" if norm in ENTITY_TO_CLUSTER else default_cat
                    extracted[target_cat].append(san)
            break
    return extracted


def extract_cv_entities(
    cv_text: str,
    model_dir: Path = DEFAULT_NER_MODEL_DIR,
) -> Dict[str, List[str]]:
    """
    Luồng bóc tách thực thể DÀNH RIÊNG CHO CV (`CV Extractor` — tách biệt khỏi JD):
    1. Phân vùng CV bằng `segment_cv_sections()` và lọc bỏ PII gây nhiễu.
    2. Bóc trực tiếp các dòng liệt kê dạng `Tools: ...`, `Languages: ...`, `Skills: ...`.
    3. Kết hợp `LocalNERExtractor` trên phần nội dung năng lực sạch.
    4. Tự cộng dồn số năm kinh nghiệm từ các mốc thời gian (`Jul 2025 - Present`, `03/2021 - 08/2024`).
    5. Kiểm chứng `DEGREE` trong vùng `education` và lọc nhiễu `CERTIFICATE` (tránh nhầm tên hội nghị).
    """
    entities: Dict[str, List[str]] = {cat: [] for cat in ENTITY_CATEGORIES}
    if not cv_text or not cv_text.strip():
        return entities

    sections = segment_cv_sections(cv_text)
    pii_free_full = _strip_cv_pii(cv_text)

    # 1. Chạy NER nền trên văn bản CV đã lọc PII (trừ header liên hệ nếu đã tách được section)
    if len(sections) >= 2:
        ner_input = "\n\n".join(
            _strip_cv_pii(body)
            for sec_name, body in sections.items()
            if sec_name != "header"
        )
        if not ner_input.strip():
            ner_input = pii_free_full
    else:
        ner_input = pii_free_full

    extractor = LocalNERExtractor.get_singleton(model_dir=model_dir)
    ner_entities = extractor.extract_entities(ner_input, apply_sanitizer=True)
    for cat in ENTITY_CATEGORIES:
        entities[cat].extend(ner_entities.get(cat, []))

    # 2. Bổ sung thực thể từ các dòng liệt kê `Tools: A, B, C` / `Skills: ...`
    list_entities = _extract_structured_cv_lists(pii_free_full)
    for cat in ("SKILL", "TOOL"):
        entities[cat].extend(list_entities.get(cat, []))

    # 3. Kiểm tra bằng cấp trong mục `education` hoặc toàn văn nếu NER bỏ sót (VD: "ĐẠI HỌC THỦY LỢI", "Bachelor's in ...")
    edu_text = sections.get("education", "") or pii_free_full
    edu_patterns = (
        r"\b(?:bachelor(?:'s)?|master(?:'s)?|ph\.?d)\s+(?:of|in)\s+[A-Za-z][A-Za-z\s&/-]{2,45}",
        r"(?:đại học|cao đẳng|cử nhân|kỹ sư|thạc sĩ|tiến sĩ)[^\n,.;]{0,50}",
    )
    for pat in edu_patterns:
        for match in re.findall(pat, edu_text, flags=re.IGNORECASE):
            cand = re.sub(r"\s+", " ", match).strip(" ,.;:-")
            cand = CV_TRAILING_HEADER_BLEED_RE.sub("", cand).strip(" ,.;:-")
            if 4 <= len(cand) <= 65 and len(cand.split()) <= 9:
                entities["DEGREE"].append(cand)

    # Khử trùng bằng cấp bị dính hậu tố địa danh/trùng tiền tố (VD: giữ "Bachelor's in Information Technology", bỏ bản dính city)
    cleaned_degrees: List[str] = []
    seen_deg_norm: Set[str] = set()
    for deg in sorted(entities["DEGREE"], key=len):
        deg_clean = CV_TRAILING_HEADER_BLEED_RE.sub("", deg).strip(" ,.;:-")
        d_norm = normalize_entity_text(deg_clean)
        if not d_norm or d_norm in seen_deg_norm:
            continue
        if any(d_norm.startswith(prev + " ") for prev in seen_deg_norm):
            continue
        seen_deg_norm.add(d_norm)
        cleaned_degrees.append(deg_clean)
    entities["DEGREE"] = cleaned_degrees

    # 4. Kinh nghiệm: lọc bỏ các chuỗi không phải kinh nghiệm làm việc (VD: "6 years of university certificates" trong mục Projects),
    # và tự tính số năm kinh nghiệm thực tế từ mốc thời gian công tác (Jul 2025 - Present)
    entities["EXPERIENCE"] = [
        exp_item
        for exp_item in entities["EXPERIENCE"]
        if VALID_EXPERIENCE_CONTEXT_RE.search(exp_item)
        and "certificate" not in exp_item.lower()
        and "chứng chỉ" not in exp_item.lower()
    ]
    exp_text = sections.get("experience", "") or pii_free_full
    explicit_years = extract_experience_years(entities["EXPERIENCE"])
    if explicit_years is None:
        inferred_years = extract_cv_date_range_years(exp_text)
        if inferred_years is not None and inferred_years > 0:
            entities["EXPERIENCE"].append(f"{inferred_years:g} năm kinh nghiệm")

    # 5. Lọc nhiễu CERTIFICATE: chỉ giữ thực thể khớp chứng chỉ thật hoặc nằm trong mục `certificates`
    cert_section_lower = sections.get("certificates", "").lower()
    cleaned_certs: List[str] = []
    for cert in entities["CERTIFICATE"]:
        if REAL_CERTIFICATE_PATTERN.search(cert) or (
            cert_section_lower and cert.lower() in cert_section_lower
        ):
            cleaned_certs.append(cert)
    entities["CERTIFICATE"] = cleaned_certs

    # Khử trùng lặp & mảnh con trên tất cả 5 nhóm
    for cat in ENTITY_CATEGORIES:
        entities[cat] = _deduplicate_subfragments(entities[cat])

    return entities


def extract_jd_entities(
    jd_text: str,
    model_dir: Path = DEFAULT_NER_MODEL_DIR,
) -> Dict[str, List[str]]:
    """Luồng bóc tách thực thể DÀNH RIÊNG CHO JD (`JD Extractor`): XLM-RoBERTa NER + Entity Sanitizer."""
    extractor = LocalNERExtractor.get_singleton(model_dir=model_dir)
    return extractor.extract_entities(jd_text, apply_sanitizer=True)


def extract_entities_from_text(
    text: str,
    model_dir: Path = DEFAULT_NER_MODEL_DIR,
    source_type: str = "jd",
) -> Dict[str, List[str]]:
    """Hàm bọc tiện ích hỗ trợ chọn luồng `cv` hoặc `jd` (mặc định giữ tương thích ngược)."""
    if source_type.lower() == "cv":
        return extract_cv_entities(text, model_dir=model_dir)
    return extract_jd_entities(text, model_dir=model_dir)


def _detect_major_groups(text_list: Sequence[str]) -> Set[str]:
    """Nhận diện nhóm chuyên ngành đào tạo song ngữ Anh-Việt từ danh sách chuỗi học vấn."""
    found: Set[str] = set()
    for raw in text_list:
        low = unicodedata.normalize("NFC", raw).lower()
        for grp_name, keywords in DEGREE_MAJOR_GROUPS.items():
            if any(kw in low for kw in keywords):
                found.add(grp_name)
    return found


def _is_lexical_or_substring_match(cv_norm: str, jd_norm: str) -> bool:
    """Kiểm tra khớp chính xác hoặc bao hàm ranh giới từ (từ >= 4 ký tự)."""
    if not cv_norm or not jd_norm:
        return False
    if cv_norm == jd_norm:
        return True

    if len(cv_norm) >= 4 and len(jd_norm) >= 4:
        pattern_jd_in_cv = r"(?:^|\b|\s)" + re.escape(jd_norm) + r"(?:$|\b|\s)"
        if re.search(pattern_jd_in_cv, cv_norm):
            return True
        pattern_cv_in_jd = r"(?:^|\b|\s)" + re.escape(cv_norm) + r"(?:$|\b|\s)"
        if re.search(pattern_cv_in_jd, jd_norm):
            return True
    return False


def _semantic_match_unmatched_items(
    unmatched_jd_items: Sequence[str],
    cv_reference_phrases: Sequence[str],
    threshold: float = 0.68,
) -> Set[int]:
    """
    Tầng 3 — Cross-lingual Semantic Entity Matching bằng `paraphrase-multilingual-MiniLM-L12-v2`:
    So khớp ngữ nghĩa xuyên ngôn ngữ (Anh <-> Việt) giữa yêu cầu JD chưa khớp và các kỹ năng/câu mô tả trong CV.
    Trả về tập chỉ số trong `unmatched_jd_items` đạt ngưỡng tương đồng ngữ nghĩa.
    """
    if not unmatched_jd_items or not cv_reference_phrases:
        return set()

    encoder = _get_semantic_encoder()
    if encoder is None:
        return set()

    try:
        jd_vecs: np.ndarray = encoder.encode(
            list(unmatched_jd_items),
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        cv_vecs: np.ndarray = encoder.encode(
            list(cv_reference_phrases),
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        sim_matrix = np.matmul(jd_vecs, cv_vecs.T)
        matched_indices: Set[int] = set()
        for idx in range(len(unmatched_jd_items)):
            if float(np.max(sim_matrix[idx])) >= threshold:
                matched_indices.add(idx)
        return matched_indices
    except Exception as exc:
        logger.warning(f"Lỗi khi chạy Semantic Entity Matching: {exc}")
        return set()


def _build_focused_text_for_minilm(text: str, is_cv: bool = False, max_chars: int = 650) -> str:
    """Trích phần nội dung trọng tâm (kỹ năng, kinh nghiệm, yêu cầu) vừa cửa sổ 128 token của MiniLM."""
    if not text or not text.strip():
        return ""
    if is_cv:
        sections = segment_cv_sections(_strip_cv_pii(text))
        if len(sections) >= 2:
            parts: List[str] = []
            header = sections.get("header", "")
            if header:
                parts.append(" ".join(header.splitlines()[:2]))
            for key in ("skills", "experience", "projects", "education", "summary"):
                body = sections.get(key, "")
                if body:
                    parts.append(body)
            focused = re.sub(r"\s+", " ", " | ".join(parts)).strip()
            if focused:
                return focused[:max_chars]
        return re.sub(r"\s+", " ", _strip_cv_pii(text)).strip()[:max_chars]

    clean_jd = re.sub(r"\s+", " ", text).strip()
    req_match = re.search(
        r"(?:yêu cầu ứng viên|yêu cầu công việc|your skills and experience|requirements|kỹ năng yêu cầu|mô tả công việc)",
        clean_jd,
        flags=re.IGNORECASE,
    )
    if req_match:
        head = clean_jd[:140]
        body = clean_jd[req_match.start() : req_match.start() + max_chars]
        return f"{head} | {body}"[:max_chars]
    return clean_jd[:max_chars]


def compute_global_semantic_similarity(cv_text: str, jd_text: str) -> float:
    """Tính độ tương đồng ngữ nghĩa tổng thể (0.0 - 1.0) giữa phần trọng tâm CV và JD bằng MiniLM đa ngôn ngữ."""
    if not cv_text.strip() or not jd_text.strip():
        return 0.0
    encoder = _get_semantic_encoder()
    if encoder is None:
        return 0.0
    try:
        clean_cv = _build_focused_text_for_minilm(cv_text, is_cv=True)
        clean_jd = _build_focused_text_for_minilm(jd_text, is_cv=False)
        vecs = encoder.encode(
            [clean_cv, clean_jd],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        raw_cos = float(np.dot(vecs[0], vecs[1]))
        return round(max(0.0, min(1.0, raw_cos)), 4)
    except Exception:
        return 0.0


def _build_cv_semantic_phrases(
    all_cv_pool: Sequence[str],
    cv_raw_text: str,
) -> List[str]:
    """Tạo danh sách cụm thực thể + các câu ngắn trong CV để làm tập tham chiếu cho Semantic Matching."""
    phrases: List[str] = list(dict.fromkeys(p.strip() for p in all_cv_pool if p.strip()))
    if cv_raw_text:
        for line in re.split(r"[\n.;]+", _strip_cv_pii(cv_raw_text)):
            s = re.sub(r"^[\-\*•\s]+", "", line).strip()
            if 12 <= len(s) <= 180:
                phrases.append(s)
    return phrases[:60]


def match_entity_category(
    cv_items: Sequence[str],
    jd_items: Sequence[str],
    category: str,
    all_cv_Pool_items: Optional[Sequence[str]] = None,
    cv_raw_text: str = "",
    enable_semantic_matching: bool = True,
) -> Dict[str, Any]:
    """
    Thuật toán Đối sánh 3 Tầng công bằng:
    - Tầng 1: Khớp chính xác + Synonym Map + Bậc học vấn & Chuyên ngành song ngữ (`DEGREE_MAJOR_GROUPS`).
    - Tầng 2: Gom nhóm công nghệ tương đương/thay thế (`ALTERNATIVE_TECH_GROUPS` / OR-clusters)
      để tránh phình mẫu số khi JD liệt kê kiểu "AWS / GCP / Azure" hay "PyTorch / TensorFlow".
    - Tầng 3: Cross-lingual Semantic Entity Matching bằng MiniLM đa ngôn ngữ cho các kỹ năng viết khác ngôn ngữ.
    """
    cv_norm_map: List[Tuple[str, str]] = [
        (orig, normalize_entity_text(orig))
        for orig in cv_items
        if normalize_entity_text(orig)
    ]
    pool_source = all_cv_Pool_items if all_cv_Pool_items is not None else cv_items
    pool_norms: List[str] = [
        normalize_entity_text(orig)
        for orig in pool_source
        if normalize_entity_text(orig)
    ]
    pool_clusters: Set[str] = {
        ENTITY_TO_CLUSTER[n] for n in pool_norms if n in ENTITY_TO_CLUSTER
    }
    normalized_cv_full_text = normalize_entity_text(cv_raw_text) if cv_raw_text else ""

    jd_norm_map: List[Tuple[str, str]] = [
        (orig, normalize_entity_text(orig))
        for orig in jd_items
        if normalize_entity_text(orig)
    ]

    if not jd_norm_map:
        return {
            "cv_entities": list(cv_items),
            "jd_entities": [],
            "matched": [],
            "missing": [],
            "extra_in_cv": list(cv_items),
            "score": 1.0,
            "required_by_jd": False,
        }

    # --- Đặc thù 1: EXPERIENCE (so sánh số năm thực tế) ---
    if category == "EXPERIENCE":
        cv_years = extract_experience_years(cv_items, is_jd_requirement=False)
        if cv_years is None and cv_raw_text:
            cv_years = extract_cv_date_range_years(cv_raw_text)
        jd_years = extract_experience_years(jd_items, is_jd_requirement=True)

        if jd_years is not None and jd_years == 0.0:
            return {
                "cv_entities": list(cv_items),
                "jd_entities": list(jd_items),
                "matched": list(jd_items),
                "missing": [],
                "extra_in_cv": [],
                "score": 1.0,
                "required_by_jd": True,
                "experience_comparison": {"cv_years": cv_years or 0.0, "jd_required_years": 0.0},
            }

        if cv_years is not None and jd_years is not None and jd_years > 0:
            if cv_years >= jd_years:
                return {
                    "cv_entities": list(cv_items),
                    "jd_entities": list(jd_items),
                    "matched": list(jd_items),
                    "missing": [],
                    "extra_in_cv": [],
                    "score": 1.0,
                    "required_by_jd": True,
                    "experience_comparison": {"cv_years": cv_years, "jd_required_years": jd_years},
                }
            partial_score = round(max(0.0, min(1.0, cv_years / jd_years)), 4)
            gap_note = f"Cần tối thiểu {jd_years:g} năm kinh nghiệm (CV hiện có {cv_years:g} năm)"
            return {
                "cv_entities": list(cv_items),
                "jd_entities": list(jd_items),
                "matched": [],
                "missing": [gap_note],
                "extra_in_cv": [],
                "score": partial_score,
                "required_by_jd": True,
                "experience_comparison": {"cv_years": cv_years, "jd_required_years": jd_years},
            }

    # --- Đặc thù 2: DEGREE (bậc học vấn + luật OR chuyên ngành song ngữ Anh-Việt) ---
    # Trong JD thực tế: "Tốt nghiệp Đại học chuyên ngành CNTT, KHMT, HTTT, Công nghệ phần mềm, Tự động hóa..."
    # là điều kiện HOẶC (OR) giữa các chuyên ngành — ứng viên chỉ cần khớp bậc học VÀ >= 1 chuyên ngành tương thích = 100%!
    if category == "DEGREE":
        max_cv_degree_level = 0
        for orig, c_norm in cv_norm_map:
            low_orig = orig.lower()
            for deg_key, lvl in DEGREE_HIERARCHY.items():
                if deg_key in c_norm or deg_key in low_orig:
                    max_cv_degree_level = max(max_cv_degree_level, lvl)
        # Chỉ quét chuyên ngành trên thực thể DEGREE và vùng Học vấn (tránh nhận nhầm từ khóa trong mô tả dự án)
        cv_edu_sources: List[str] = list(cv_items)
        if cv_raw_text:
            cv_secs = segment_cv_sections(cv_raw_text)
            if cv_secs.get("education"):
                cv_edu_sources.append(cv_secs["education"])
            elif not cv_items:
                cv_edu_sources.append(cv_raw_text)
        cv_major_groups = _detect_major_groups(cv_edu_sources)

        level_reqs: List[Tuple[str, str]] = []
        major_reqs: List[Tuple[str, str]] = []
        for jd_orig, jd_norm in jd_norm_map:
            is_level_only = any(deg_key == jd_norm or deg_key in jd_norm for deg_key in DEGREE_HIERARCHY)
            has_major = bool(_detect_major_groups([jd_orig]))
            if is_level_only and not has_major:
                level_reqs.append((jd_orig, jd_norm))
            else:
                major_reqs.append((jd_orig, jd_norm))

        deg_matched: List[str] = []
        deg_missing: List[str] = []
        deg_total_units = 0
        deg_matched_units = 0

        # 2a. Bậc học vấn (VD: Đại học / Cao đẳng)
        if level_reqs:
            deg_total_units += 1
            lvl_ok = False
            for jd_orig, jd_norm in level_reqs:
                matched_this = any(_is_lexical_or_substring_match(c_norm, jd_norm) for _, c_norm in cv_norm_map)
                if not matched_this and max_cv_degree_level > 0:
                    for deg_key, req_lvl in DEGREE_HIERARCHY.items():
                        if deg_key in jd_norm and max_cv_degree_level >= req_lvl:
                            matched_this = True
                            break
                if matched_this:
                    deg_matched.append(jd_orig)
                    lvl_ok = True
            if lvl_ok:
                deg_matched_units += 1
            else:
                deg_missing.extend(o for o, _ in level_reqs)

        # 2b. Danh sách chuyên ngành (Luật OR: chỉ cần khớp >= 1 chuyên ngành tương thích là đạt 100%)
        if major_reqs:
            deg_total_units += 1
            matched_majors: List[str] = []
            for jd_orig, jd_norm in major_reqs:
                m_ok = any(_is_lexical_or_substring_match(c_norm, jd_norm) for _, c_norm in cv_norm_map)
                if not m_ok and cv_major_groups:
                    jd_m_groups = _detect_major_groups([jd_orig])
                    if jd_m_groups and (jd_m_groups & cv_major_groups):
                        m_ok = True
                if not m_ok and max_cv_degree_level > 0 and not _detect_major_groups([jd_orig]):
                    for deg_key, req_lvl in DEGREE_HIERARCHY.items():
                        if deg_key in jd_norm and max_cv_degree_level >= req_lvl:
                            m_ok = True
                            break
                if m_ok:
                    matched_majors.append(jd_orig)

            if matched_majors:
                deg_matched.extend(matched_majors)
                deg_matched_units += 1
            else:
                deg_missing.append(" / ".join(o for o, _ in major_reqs[:4]))

        deg_score = round(deg_matched_units / deg_total_units, 4) if deg_total_units else 1.0
        return {
            "cv_entities": list(cv_items),
            "jd_entities": list(jd_items),
            "matched": deg_matched,
            "missing": deg_missing,
            "extra_in_cv": [],
            "score": deg_score,
            "required_by_jd": True,
            "consolidated_units": deg_total_units,
            "matched_units": deg_matched_units,
        }

    # --- Gom nhóm OR-Cluster cho TOOL & SKILL chống phình mẫu số ---
    # Mỗi "requirement unit" là 1 đơn vị yêu cầu (có thể là 1 item đơn hoặc 1 nhóm lựa chọn như AWS/GCP/Azure)
    units: List[Dict[str, Any]] = []
    cluster_to_unit_idx: Dict[str, int] = {}

    for jd_orig, jd_norm in jd_norm_map:
        cluster_id = ENTITY_TO_CLUSTER.get(jd_norm) if category in {"TOOL", "SKILL"} else None
        if cluster_id is not None:
            if cluster_id in cluster_to_unit_idx:
                units[cluster_to_unit_idx[cluster_id]]["items"].append((jd_orig, jd_norm))
            else:
                cluster_to_unit_idx[cluster_id] = len(units)
                units.append({"cluster_id": cluster_id, "items": [(jd_orig, jd_norm)]})
        else:
            units.append({"cluster_id": None, "items": [(jd_orig, jd_norm)]})

    matched: List[str] = []
    missing_units: List[Dict[str, Any]] = []
    matched_cv_indices: Set[int] = set()
    matched_unit_count = 0

    for unit in units:
        cluster_id: Optional[str] = unit["cluster_id"]
        unit_items: List[Tuple[str, str]] = unit["items"]
        unit_matched_labels: List[str] = []

        for jd_orig, jd_norm in unit_items:
            is_found = False
            for cv_idx, (_cv_orig, cv_norm) in enumerate(cv_norm_map):
                if _is_lexical_or_substring_match(cv_norm, jd_norm):
                    is_found = True
                    matched_cv_indices.add(cv_idx)
                    break

            if not is_found:
                for p_norm in pool_norms:
                    if _is_lexical_or_substring_match(p_norm, jd_norm):
                        is_found = True
                        break

            # Kiểm tra suy diễn nền tảng (VD: CV có PyTorch + Transformers + QLoRA -> đáp ứng Deep Learning)
            if not is_found and jd_norm in FOUNDATIONAL_SKILL_IMPLICATIONS:
                implied_by = FOUNDATIONAL_SKILL_IMPLICATIONS[jd_norm]
                if any(p_norm in implied_by for p_norm in pool_norms):
                    is_found = True

            if not is_found and normalized_cv_full_text and len(jd_norm) >= 3:
                pat = r"(?:^|\b|\s)" + re.escape(jd_norm) + r"(?:$|\b|\s)"
                if re.search(pat, normalized_cv_full_text):
                    is_found = True

            if is_found:
                unit_matched_labels.append(jd_orig)

        # Kiểm tra Tầng 2: nếu cùng OR-Cluster công cụ/công nghệ mà CV đã sở hữu 1 công cụ tương đương
        if not unit_matched_labels and cluster_id is not None and cluster_id in pool_clusters:
            # Tìm tên công cụ tương đương trên CV để hiển thị rõ ràng
            equiv_cv = [
                orig
                for orig in pool_source
                if ENTITY_TO_CLUSTER.get(normalize_entity_text(orig)) == cluster_id
            ]
            rep_jd = " / ".join(o for o, _ in unit_items[:2])
            label_note = f"{rep_jd} (tương đương {equiv_cv[0]})" if equiv_cv else rep_jd
            unit_matched_labels.append(label_note)

        if unit_matched_labels:
            matched.extend(unit_matched_labels)
            matched_unit_count += 1
        else:
            missing_units.append(unit)

    # --- Tầng 3: Cross-lingual Semantic Entity Matching cho các SKILL/TOOL chưa khớp ---
    missing: List[str] = []
    optional_unpenalized_units = 0

    # Kiểm tra Option B: nếu JD liệt kê nhiều ngôn ngữ lập trình (VD: Python/Go/C/C++) và CV đã khớp >= 1 ngôn ngữ,
    # các ngôn ngữ còn lại chỉ hiển thị ở cột Cần bổ sung dạng "(kỹ năng thêm — không trừ điểm)" và không trừ điểm TOOL.
    jd_prog_langs_matched = False
    if category == "TOOL":
        jd_prog_langs = [
            n for _, n in jd_norm_map if n in PROGRAMMING_LANGUAGES_SET
        ]
        if len(jd_prog_langs) >= 2:
            matched_norms = {normalize_entity_text(m) for m in matched}
            jd_prog_langs_matched = any(lang in matched_norms for lang in jd_prog_langs)

    if enable_semantic_matching and category in {"SKILL", "TOOL"} and missing_units:
        cv_phrases = _build_cv_semantic_phrases(pool_source, cv_raw_text)
        query_texts = [" / ".join(o for o, _ in u["items"]) for u in missing_units]
        sem_matched_idxs = _semantic_match_unmatched_items(
            unmatched_jd_items=query_texts,
            cv_reference_phrases=cv_phrases,
            threshold=0.66 if category == "SKILL" else 0.74,
        )
        for idx, unit in enumerate(missing_units):
            display_label = " / ".join(o for o, _ in unit["items"])
            if idx in sem_matched_idxs:
                matched.append(f"{display_label} (khớp ngữ nghĩa)")
                matched_unit_count += 1
            elif (
                jd_prog_langs_matched
                and all(n in PROGRAMMING_LANGUAGES_SET for _, n in unit["items"])
            ):
                missing.append(f"{display_label} (kỹ năng thêm — không trừ điểm)")
                optional_unpenalized_units += 1
            else:
                missing.append(display_label)
    else:
        for unit in missing_units:
            display_label = " / ".join(o for o, _ in unit["items"])
            if (
                jd_prog_langs_matched
                and all(n in PROGRAMMING_LANGUAGES_SET for _, n in unit["items"])
            ):
                missing.append(f"{display_label} (kỹ năng thêm — không trừ điểm)")
                optional_unpenalized_units += 1
            else:
                missing.append(display_label)

    extra_in_cv = [
        cv_orig
        for idx, (cv_orig, _cv_norm) in enumerate(cv_norm_map)
        if idx not in matched_cv_indices
    ]

    effective_total_units = max(1, len(units) - optional_unpenalized_units)
    category_score = round(min(1.0, matched_unit_count / effective_total_units), 4) if units else 1.0

    return {
        "cv_entities": list(cv_items),
        "jd_entities": list(jd_items),
        "matched": matched,
        "missing": missing,
        "extra_in_cv": extra_in_cv,
        "score": category_score,
        "required_by_jd": True,
        "consolidated_units": effective_total_units,
        "matched_units": matched_unit_count,
    }


def match_entity_sets(
    cv_entities: Dict[str, List[str]],
    jd_entities: Dict[str, List[str]],
    cv_raw_text: str = "",
    enable_semantic_matching: bool = True,
) -> Dict[str, Dict[str, Any]]:
    """Thực hiện đối sánh 3 tầng cho toàn bộ 5 nhóm thực thể giữa CV và JD."""
    all_cv_pool: List[str] = []
    for cat in ENTITY_CATEGORIES:
        all_cv_pool.extend(cv_entities.get(cat, []))

    comparison: Dict[str, Dict[str, Any]] = {}
    for category in ENTITY_CATEGORIES:
        cv_list = cv_entities.get(category, [])
        jd_list = jd_entities.get(category, [])
        comparison[category] = match_entity_category(
            cv_items=cv_list,
            jd_items=jd_list,
            category=category,
            all_cv_Pool_items=all_cv_pool,
            cv_raw_text=cv_raw_text,
            enable_semantic_matching=enable_semantic_matching,
        )
    return comparison


def calculate_weighted_match_score(
    category_comparison: Dict[str, Dict[str, Any]],
    weights: Optional[Dict[str, float]] = None,
    global_semantic_similarity: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Tính điểm độ khớp tổng hợp công bằng (Hybrid Dynamic Weighted Score):
    - Tính điểm thực thể có trọng số động cho các nhóm mà JD thực sự yêu cầu.
    - Kết hợp độ tương đồng ngữ nghĩa tổng thể (MiniLM) để ứng viên có năng lực mạnh nhưng khác cách diễn đạt
      hoặc viết tiếng Anh không bị chấm điểm thấp bất công, đồng thời vẫn giữ điểm thấp rõ rệt nếu lệch ngành.
    """
    raw_weights = dict(DEFAULT_CATEGORY_WEIGHTS)
    if weights:
        for k, v in weights.items():
            k_upper = k.strip().upper()
            if k_upper in raw_weights:
                raw_weights[k_upper] = float(v)

    active_categories = [
        cat
        for cat in ENTITY_CATEGORIES
        if category_comparison.get(cat, {}).get("required_by_jd", False)
    ]
    if not active_categories:
        active_categories = list(ENTITY_CATEGORIES)

    active_weight_sum = sum(raw_weights[cat] for cat in active_categories)
    if active_weight_sum <= 0:
        active_weight_sum = 1.0

    normalized_weights: Dict[str, float] = {}
    weighted_score_sum: float = 0.0
    category_scores_percent: Dict[str, float] = {}

    for cat in ENTITY_CATEGORIES:
        cat_info = category_comparison.get(cat, {})
        cat_score = float(cat_info.get("score", 0.0))
        category_scores_percent[cat] = round(cat_score * 100.0, 2)

        if cat in active_categories:
            norm_w = raw_weights[cat] / active_weight_sum
            normalized_weights[cat] = round(norm_w, 4)
            weighted_score_sum += norm_w * cat_score
        else:
            normalized_weights[cat] = 0.0

    entity_percentage = round(weighted_score_sum * 100.0, 2)

    if global_semantic_similarity is not None and global_semantic_similarity > 0:
        # Ánh xạ ngưỡng Cosine MiniLM thực tế [0.22, 0.78] -> [0%, 100%]
        scaled_sem = max(0.0, min(1.0, (global_semantic_similarity - 0.22) / 0.56)) * 100.0
        # Nếu lệch ngành hoàn toàn (thực thể < 20% và ngữ nghĩa < 0.45) không cộng đẩy điểm giả
        if entity_percentage < 20.0 and global_semantic_similarity < 0.45:
            overall_percentage = round(0.85 * entity_percentage + 0.15 * scaled_sem, 2)
        else:
            # Cộng điểm thưởng năng lực chuyên sâu bổ sung tối đa +6% nếu ứng viên cùng ngành (entity >= 40%)
            extra_count = len(category_comparison.get("TOOL", {}).get("extra_in_cv", [])) + len(
                category_comparison.get("SKILL", {}).get("extra_in_cv", [])
            )
            depth_bonus = min(6.0, extra_count * 0.6) if entity_percentage >= 40.0 else 0.0
            overall_percentage = round(0.70 * entity_percentage + 0.30 * scaled_sem + depth_bonus, 2)
    else:
        overall_percentage = entity_percentage

    return {
        "overall_match_score": min(100.0, max(0.0, overall_percentage)),
        "entity_match_score": entity_percentage,
        "category_scores": category_scores_percent,
        "configured_weights": raw_weights,
        "effective_weights": normalized_weights,
        "active_jd_categories": active_categories,
    }


def analyze_cv_vs_jd(
    cv_text: str,
    jd_text: str,
    weights: Optional[Dict[str, float]] = None,
    model_dir: Path = DEFAULT_NER_MODEL_DIR,
    enable_semantic_matching: bool = True,
) -> Dict[str, Any]:
    """
    Hàm chính (Main Wrapper) giải quyết trọn vẹn bài toán đối sánh 1-vs-1 giữa CV và JD:
    1. Tách riêng luồng `extract_cv_entities(cv_text)` và `extract_jd_entities(jd_text)`.
    2. Chạy đối sánh 3 tầng (Exact/Synonym + OR-Clusters + Cross-lingual Semantic Matching).
    3. Tính điểm Hybrid Score, tổng hợp Cột Xanh (`matched_entities`), Cột Đỏ (`missing_gaps`)
       và Năng lực nổi bật bổ sung (`extra_strengths`).
    """
    cv_entities = extract_cv_entities(cv_text, model_dir=model_dir)
    jd_entities = extract_jd_entities(jd_text, model_dir=model_dir)

    category_comparison = match_entity_sets(
        cv_entities=cv_entities,
        jd_entities=jd_entities,
        cv_raw_text=cv_text,
        enable_semantic_matching=enable_semantic_matching,
    )

    global_sem = (
        compute_global_semantic_similarity(cv_text, jd_text)
        if enable_semantic_matching
        else 0.0
    )

    score_summary = calculate_weighted_match_score(
        category_comparison=category_comparison,
        weights=weights,
        global_semantic_similarity=global_sem if enable_semantic_matching else None,
    )

    all_matched: Dict[str, List[str]] = {
        cat: category_comparison[cat]["matched"] for cat in ENTITY_CATEGORIES
    }
    all_missing: Dict[str, List[str]] = {
        cat: category_comparison[cat]["missing"] for cat in ENTITY_CATEGORIES
    }

    # Tổng hợp Năng lực nổi bật bổ sung của ứng viên (SKILL & TOOL mạnh CV có thêm ngoài JD)
    extra_strengths: List[str] = []
    seen_extra: Set[str] = set()
    for cat in ("TOOL", "SKILL"):
        for item in category_comparison[cat].get("extra_in_cv", []):
            norm = normalize_entity_text(item)
            if norm and norm not in seen_extra:
                seen_extra.add(norm)
                extra_strengths.append(item)

    total_jd_requirements = sum(
        len(all_matched[cat]) + len(all_missing[cat]) for cat in ENTITY_CATEGORIES
    )
    total_matched_count = sum(len(all_matched[cat]) for cat in ENTITY_CATEGORIES)
    total_missing_count = sum(len(all_missing[cat]) for cat in ENTITY_CATEGORIES)

    return {
        "match_score": score_summary["overall_match_score"],
        "entity_match_score": score_summary["entity_match_score"],
        "semantic_similarity": round(global_sem * 100.0, 2),
        "category_scores": score_summary["category_scores"],
        "effective_weights": score_summary["effective_weights"],
        "summary_counts": {
            "total_jd_requirements": total_jd_requirements,
            "total_matched": total_matched_count,
            "total_missing_gaps": total_missing_count,
        },
        "matched_entities": all_matched,
        "missing_gaps": all_missing,
        "extra_strengths": extra_strengths[:16],
        "cv_extracted_entities": cv_entities,
        "jd_extracted_entities": jd_entities,
        "detailed_comparison": category_comparison,
    }


def main() -> None:
    """CLI chạy thử nghiệm đối sánh CV và JD mẫu trực tiếp trên terminal."""
    parser = argparse.ArgumentParser(
        description="CareerCompass AI - Skill Gap Engine (Đối sánh 1-vs-1 CV vs JD)"
    )
    parser.add_argument("--cv-text", type=str, default=None, help="Văn bản CV")
    parser.add_argument("--jd-text", type=str, default=None, help="Văn bản JD")
    args = parser.parse_args()

    sample_cv = args.cv_text or (
        "Ứng viên Nguyễn Văn A. Tốt nghiệp Cử nhân Kế toán - Kiểm toán tại Đại học Kinh tế Quốc dân. "
        "Có 3 năm kinh nghiệm ở vị trí Kế toán tổng hợp. "
        "Kỹ năng chuyên môn: Lập báo cáo tài chính, kê khai thuế, phân tích dòng tiền, giao tiếp tốt. "
        "Sử dụng thành thạo phần mềm MISA, Microsoft Excel và Word."
    )
    sample_jd = args.jd_text or (
        "Tuyển dụng Kế Toán Tổng Hợp. Yêu cầu: Tốt nghiệp Đại học chuyên ngành Kế toán, Kiểm toán hoặc Tài chính. "
        "Có tối thiểu 2 năm kinh nghiệm ở vị trí tương đương. "
        "Yêu cầu kỹ năng: Lập báo cáo tài chính, quyết toán thuế, kiểm soát nội bộ, chuẩn mực kế toán Việt Nam VAS. "
        "Thành thạo phần mềm MISA SME, SAP ERP, MS Excel và Power BI. Ưu tiên ứng viên có chứng chỉ Kế toán trưởng hoặc ACCA."
    )

    result = analyze_cv_vs_jd(cv_text=sample_cv, jd_text=sample_jd)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
