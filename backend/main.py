"""
Module: backend/main.py
Mô tả: RESTful API Backend chính của hệ thống CareerCompass AI xây dựng bằng FastAPI.
Kết nối trực tiếp 3 module lõi:
  1. `backend/services/cv_parser.py` (Đọc file CV PDF/PNG/DOCX/TXT)
  2. `backend/services/matcher.py` (Bóc tách thực thể NER XLM-RoBERTa & Phân tích lỗ hổng kỹ năng 1-vs-1)
  3. `backend/services/recommender.py` (Gợi ý Top K việc làm đa ngành bằng FAISS Vector Search 1-vs-N)
"""

from __future__ import annotations

import logging
import os
import re
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator, Dict, List, Optional

from fastapi import FastAPI, File, HTTPException, Query, UploadFile, status
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend.services.cv_parser import CVParserService
from backend.services.matcher import (
    ENTITY_CATEGORIES,
    LocalNERExtractor,
    analyze_cv_vs_jd,
    extract_cv_entities,
    normalize_entity_text,
)
from backend.services.recommender import JobRecommender

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - [%(levelname)s] - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


# ============================================================================
# PYDANTIC SCHEMAS (REQUEST & RESPONSE MODELS)
# ============================================================================


class CVUploadResponse(BaseModel):
    """Schema kết quả trả về của API 1: Upload và bóc tách thực thể CV."""

    file_name: str = Field(..., description="Tên file CV đã tải lên")
    file_type: str = Field(..., description="Định dạng file (pdf, png, docx, txt)")
    extraction_method: str = Field(..., description="Phương pháp trích xuất văn bản")
    page_count: int = Field(default=1, description="Số trang của CV")
    raw_text: str = Field(..., description="Văn bản CV sau khi làm sạch")
    entities: Dict[str, List[str]] = Field(
        ...,
        description="Danh sách các thực thể trích xuất được (SKILL, TOOL, DEGREE, EXPERIENCE, CERTIFICATE, EXP)",
    )
    detected_sections: Dict[str, str] = Field(
        default_factory=dict,
        description="Các phân mục trong CV nhận diện được",
    )


class SkillGapRequest(BaseModel):
    """Schema đầu vào của API 2: Phân tích lỗ hổng kỹ năng (1-vs-1)."""

    cv_text: str = Field(..., min_length=10, description="Văn bản hồ sơ ứng viên (CV)")
    jd_text: str = Field(..., min_length=10, description="Văn bản mô tả công việc (JD)")
    weights: Optional[Dict[str, float]] = Field(
        default=None,
        description="Trọng số tùy chỉnh cho 5 nhóm thực thể (SKILL, TOOL, EXPERIENCE, DEGREE, CERTIFICATE)",
    )


class SkillGapResponse(BaseModel):
    """Schema kết quả trả về của API 2: Phân tích lỗ hổng kỹ năng (CV vs JD)."""

    match_percentage: float = Field(
        ..., description="Điểm độ khớp tổng hợp từ 0 đến 100 (%)"
    )
    matched_skills: List[str] = Field(
        ..., description="Danh sách tổng hợp các kỹ năng/yêu cầu ứng viên ĐÃ ĐẠT (Cột Xanh)"
    )
    missing_skills: List[str] = Field(
        ...,
        description="Danh sách tổng hợp các kỹ năng/yêu cầu ứng viên CÒN THIẾU (Cột Đỏ - Skill Gap)",
    )
    matched_by_category: Dict[str, List[str]] = Field(
        ..., description="Kỹ năng đạt phân theo từng nhóm (SKILL, TOOL, DEGREE, EXPERIENCE, CERTIFICATE)"
    )
    missing_by_category: Dict[str, List[str]] = Field(
        ..., description="Kỹ năng thiếu phân theo từng nhóm (SKILL, TOOL, DEGREE, EXPERIENCE, CERTIFICATE)"
    )
    category_scores: Dict[str, float] = Field(
        ..., description="Điểm phần trăm đạt được của từng nhóm thực thể"
    )
    effective_weights: Dict[str, float] = Field(
        ..., description="Trọng số thực tế sau khi chuẩn hóa động"
    )
    cv_entities: Dict[str, List[str]] = Field(
        ..., description="Thực thể trích xuất từ CV"
    )
    jd_entities: Dict[str, List[str]] = Field(
        ..., description="Thực thể trích xuất từ JD"
    )
    extra_strengths: List[str] = Field(
        default_factory=list,
        description="Các năng lực và công nghệ nổi bật ứng viên sở hữu thêm ngoài yêu cầu JD",
    )
    semantic_similarity: float = Field(
        default=0.0,
        description="Độ tương đồng ngữ nghĩa tổng thể CV-JD từ MiniLM đa ngôn ngữ (%)",
    )


class RecommendJobsRequest(BaseModel):
    """Schema đầu vào của API 3: Gợi ý việc làm từ FAISS (1-vs-N)."""

    cv_text: str = Field(..., min_length=10, description="Văn bản hồ sơ ứng viên (CV)")
    top_k: int = Field(default=5, ge=1, le=20, description="Số lượng công việc gợi ý")
    industry: Optional[str] = Field(
        default=None,
        description="Lọc theo ngành nghề tùy chọn (IT, Accounting, Marketing, Sales, HR, Design, Mechanical)",
    )


class RecommendedJobItem(BaseModel):
    """Thông tin một công việc gợi ý trong Top K."""

    id: str = Field(..., description="Mã định danh công việc")
    title: str = Field(..., description="Tiêu đề vị trí tuyển dụng")
    company: str = Field(..., description="Tên công ty tuyển dụng")
    industry: str = Field(..., description="Ngành nghề")
    match_score: float = Field(
        ..., description="Điểm tương đồng ngữ nghĩa hiển thị dạng phần trăm (0 - 100%)"
    )
    similarity_score: float = Field(
        ..., description="Điểm Cosine Similarity gốc (0.0 - 1.0)"
    )
    fit_reason: str = Field(..., description="Lý do công việc này phù hợp với CV")
    skills: List[str] = Field(
        default_factory=list, description="Danh sách từ khóa kỹ năng của công việc"
    )
    job_url: str = Field(default="", description="Đường dẫn gốc của tin tuyển dụng")
    job_description: str = Field(
        default="", description="Toàn bộ nội dung mô tả công việc (JD) để xem chi tiết hoặc đối sánh"
    )


class RecommendJobsResponse(BaseModel):
    """Schema kết quả trả về của API 3: Danh sách Top K công việc phù hợp nhất."""

    total: int = Field(..., description="Số lượng công việc trả về")
    jobs: List[RecommendedJobItem] = Field(
        ..., description="Danh sách các công việc gợi ý"
    )


class RecentJobItem(BaseModel):
    """Thông tin một công việc trong danh sách việc làm mới tuyển gần đây."""

    id: str = Field(..., description="Mã định danh công việc")
    title: str = Field(..., description="Tiêu đề vị trí tuyển dụng")
    company: str = Field(..., description="Tên công ty tuyển dụng")
    industry: str = Field(..., description="Ngành nghề")
    source_portal: str = Field(default="", description="Cổng tuyển dụng nguồn")
    last_seen_at: str = Field(default="", description="Thời điểm cập nhật gần nhất (ISO-8601)")
    seniority_level: str = Field(default="", description="Cấp bậc kinh nghiệm")
    skills: List[str] = Field(default_factory=list, description="Danh sách kỹ năng")
    job_url: str = Field(default="", description="Đường dẫn gốc của tin tuyển dụng")
    job_description: str = Field(default="", description="Toàn bộ nội dung JD để đối sánh")


class RecentJobsResponse(BaseModel):
    """Schema kết quả trả về của API 4: Danh sách việc làm mới tuyển có phân trang."""

    total: int = Field(..., description="Tổng số công việc khớp bộ lọc")
    page: int = Field(..., description="Trang hiện tại (1-indexed)")
    page_size: int = Field(..., description="Số công việc mỗi trang")
    total_pages: int = Field(..., description="Tổng số trang")
    jobs: List[RecentJobItem] = Field(..., description="Danh sách công việc của trang hiện tại")


# ============================================================================
# LIFESPAN & APPLICATION INITIALIZATION
# ============================================================================


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """
    Khởi tạo sẵn (Warm-up) mô hình NER và chỉ mục FAISS ngay khi bật FastAPI server
    để các request từ phía người dùng phản hồi tức thì.
    """
    logger.info("Đang khởi động CareerCompass AI Backend & nạp các mô hình AI...")
    omp_threads_env = os.getenv("OMP_NUM_THREADS", "").strip()
    if omp_threads_env.isdigit():
        try:
            import torch

            n_threads = max(1, int(omp_threads_env))
            torch.set_num_threads(n_threads)
            logger.info(f"Đã giới hạn PyTorch CPU threads = {n_threads} theo OMP_NUM_THREADS.")
        except Exception:
            pass
    try:
        LocalNERExtractor.get_singleton()
        JobRecommender.get_singleton()
        logger.info("Đã nạp thành công mô hình NER (XLM-RoBERTa) và FAISS Vector Index!")
    except Exception as exc:
        logger.warning(f"Cảnh báo khi warm-up mô hình lúc khởi động: {exc}")
    yield
    logger.info("Đang đóng CareerCompass AI Backend...")


app = FastAPI(
    title="CareerCompass AI - Multi-Industry Skill Gap & Job Recommendation API",
    description=(
        "Hệ thống Phân tích Lỗ hổng Kỹ năng (1-vs-1) và Gợi ý Việc làm Đa ngành nghề (1-vs-N) "
        "sử dụng XLM-RoBERTa NER & FAISS Vector Search."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

# Cấu hình CORS an toàn cho Frontend ReactJS (có thể mở rộng qua biến môi trường CORS_ORIGINS)
_raw_cors = os.getenv(
    "CORS_ORIGINS",
    "http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000,http://127.0.0.1:3000",
)
CORS_ALLOWED_ORIGINS: List[str] = [o.strip() for o in _raw_cors.split(",") if o.strip()]
MAX_CV_UPLOAD_BYTES: int = 10 * 1024 * 1024  # Giới hạn tối đa 10 MB cho file CV tải lên

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ALLOWED_ORIGINS,
    allow_credentials="*" not in CORS_ALLOWED_ORIGINS,
    allow_methods=["*"],
    allow_headers=["*"],
)

cv_parser_service = CVParserService()


# ============================================================================
# HELPER FUNCTIONS
# ============================================================================


def _contains_keyword_with_boundary(text: str, keyword: str) -> bool:
    """Kiểm tra từ khóa xuất hiện đúng ranh giới từ (tránh khớp nhầm `Git` trong `digital`, `AI` trong `email`)."""
    kw = keyword.strip()
    if not kw:
        return False
    escaped = re.escape(kw)
    left_bound = r"(?<![0-9A-Za-zÀ-ỹ_])" if kw[0].isalnum() else ""
    right_bound = r"(?![0-9A-Za-zÀ-ỹ_])" if kw[-1].isalnum() else ""
    return re.search(f"{left_bound}{escaped}{right_bound}", text, flags=re.IGNORECASE) is not None


def _build_fit_reason(
    cv_text: str,
    job_item: Dict[str, Any],
) -> str:
    """
    Tạo câu giải thích ngắn gọn, trực quan vì sao JD được gợi ý phù hợp với CV của ứng viên.
    """
    job_skills: List[str] = job_item.get("skills", []) or []
    matched_tags: List[str] = []

    for sk in job_skills:
        sk_clean = str(sk).strip()
        if not sk_clean:
            continue
        norm_sk = normalize_entity_text(sk_clean)
        if _contains_keyword_with_boundary(cv_text, sk_clean) or (
            len(norm_sk) >= 3 and _contains_keyword_with_boundary(cv_text, norm_sk)
        ):
            matched_tags.append(sk_clean)

    sim_pct = job_item.get("similarity_percentage", 0.0)
    industry = job_item.get("industry", "Đa ngành")

    if matched_tags:
        top_tags = ", ".join(matched_tags[:4])
        return (
            f"Trùng khớp các từ khóa năng lực cốt lõi ({top_tags}) và có độ tương đồng ngữ nghĩa "
            f"đạt {sim_pct}% trong nhóm ngành {industry}."
        )

    return (
        f"Nội dung kinh nghiệm và định hướng chuyên môn trong CV có độ tương đồng ngữ nghĩa cao "
        f"({sim_pct}%) với yêu cầu của vị trí thuộc ngành {industry}."
    )


# ============================================================================
# API ENDPOINTS
# ============================================================================


@app.get("/api/v1/health", tags=["System"])
async def health_check() -> Dict[str, Any]:
    """Kiểm tra trạng thái hoạt động và số lượng việc làm đang mở trong FAISS Index."""
    active_jobs_count = 0
    try:
        active_jobs_count = int(JobRecommender.get_singleton().index.ntotal)
    except Exception:
        active_jobs_count = 0
    return {
        "status": "ok",
        "service": "CareerCompass AI Backend",
        "supported_categories": list(ENTITY_CATEGORIES),
        "active_jobs_count": active_jobs_count,
    }


@app.post(
    "/api/v1/cv/upload",
    response_model=CVUploadResponse,
    status_code=status.HTTP_200_OK,
    tags=["1. CV Processing"],
)
async def upload_and_parse_cv(
    file: UploadFile = File(..., description="File CV định dạng PDF, PNG, JPG, DOCX hoặc TXT"),
) -> CVUploadResponse:
    """
    **API 1: Upload và bóc tách văn bản + thực thể từ file CV**
    - Nhận file upload (`.pdf`, `.png`, `.jpg`, `.docx`, `.txt`).
    - Bóc tách văn bản bằng `PyMuPDF` / `EasyOCR` (`CVParserService`).
    - Trích xuất 5 nhóm thực thể (`SKILL`, `TOOL`, `DEGREE`, `EXPERIENCE`, `CERTIFICATE`) bằng mô hình NER.
    """
    filename = file.filename or "uploaded_cv.pdf"
    try:
        file_bytes = await file.read()
        logger.info(f"Nhận file CV upload: '{filename}' ({len(file_bytes):,} bytes)")
        if len(file_bytes) > MAX_CV_UPLOAD_BYTES:
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail="File CV vượt quá dung lượng tối đa 10 MB. Vui lòng nén nhỏ file rồi thử lại.",
            )
        # Chạy đọc PDF/OCR nặng CPU trong threadpool để không làm treo event loop / health probe
        parse_result = await run_in_threadpool(
            cv_parser_service.parse_bytes,
            file_bytes,
            filename,
        )
        logger.info(
            f"Đã đọc xong CV '{filename}': method={parse_result.extraction_method}, "
            f"pages={parse_result.page_count}, chars={parse_result.char_count}"
        )
    except HTTPException:
        raise
    except ValueError as val_err:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(val_err),
        ) from val_err
    except Exception as exc:
        logger.exception("Lỗi khi đọc file CV tải lên:")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Không thể xử lý file CV '{filename}': {exc}",
        ) from exc

    cleaned_text = parse_result.cleaned_text
    extracted_entities = await run_in_threadpool(extract_cv_entities, cleaned_text)

    # Bổ sung khóa đồng nghĩa 'EXP' trỏ tới 'EXPERIENCE' để tương thích với mọi client
    entities_payload: Dict[str, List[str]] = {
        **extracted_entities,
        "EXP": extracted_entities.get("EXPERIENCE", []),
    }

    return CVUploadResponse(
        file_name=parse_result.file_name,
        file_type=parse_result.file_type,
        extraction_method=parse_result.extraction_method,
        page_count=parse_result.page_count,
        raw_text=cleaned_text,
        entities=entities_payload,
        detected_sections=parse_result.detected_sections,
    )


@app.post(
    "/api/v1/analysis/skill-gap",
    response_model=SkillGapResponse,
    status_code=status.HTTP_200_OK,
    tags=["2. Skill Gap Analysis (1-vs-1)"],
)
def analyze_skill_gap_endpoint(
    payload: SkillGapRequest,
) -> SkillGapResponse:
    """
    **API 2: Phân tích Lỗ hổng Kỹ năng giữa 1 CV và 1 JD cụ thể (1-vs-1)**
    - Trả về `match_percentage` (0 - 100%), danh sách `matched_skills` (Cột Xanh - Kỹ năng đã đạt)
      và `missing_skills` (Cột Đỏ - Lộ trình kỹ năng cần bổ sung).
    """
    try:
        analysis = analyze_cv_vs_jd(
            cv_text=payload.cv_text,
            jd_text=payload.jd_text,
            weights=payload.weights,
        )
    except Exception as exc:
        logger.exception("Lỗi trong quá trình phân tích Skill Gap:")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Lỗi khi phân tích đối sánh CV và JD: {exc}",
        ) from exc

    matched_by_cat: Dict[str, List[str]] = analysis["matched_entities"]
    missing_by_cat: Dict[str, List[str]] = analysis["missing_gaps"]

    # Gộp danh sách phẳng (kèm nhãn nhóm phía trước nếu cần hoặc giữ nguyên tên kỹ năng sạch)
    flat_matched: List[str] = []
    flat_missing: List[str] = []

    for cat in ENTITY_CATEGORIES:
        for item in matched_by_cat.get(cat, []):
            if item not in flat_matched:
                flat_matched.append(item)
        for item in missing_by_cat.get(cat, []):
            if item not in flat_missing:
                flat_missing.append(item)

    return SkillGapResponse(
        match_percentage=float(analysis["match_score"]),
        matched_skills=flat_matched,
        missing_skills=flat_missing,
        matched_by_category=matched_by_cat,
        missing_by_category=missing_by_cat,
        category_scores=analysis["category_scores"],
        effective_weights=analysis["effective_weights"],
        cv_entities=analysis["cv_extracted_entities"],
        jd_entities=analysis["jd_extracted_entities"],
        extra_strengths=analysis.get("extra_strengths", []),
        semantic_similarity=float(analysis.get("semantic_similarity", 0.0)),
    )


@app.post(
    "/api/v1/jobs/recommend",
    response_model=RecommendJobsResponse,
    status_code=status.HTTP_200_OK,
    tags=["3. Job Recommendation (1-vs-N)"],
)
def recommend_jobs_endpoint(
    payload: RecommendJobsRequest,
) -> RecommendJobsResponse:
    """
    **API 3: Gợi ý Top K Việc làm phù hợp nhất từ kho JD đang tuyển đa ngành (FAISS Vector Search)**
    - Nhận văn bản CV, mã hóa thành vector và tìm kiếm K-Nearest Neighbors siêu tốc trên tập JD `status = 'active'`.
    - Trả về danh sách công việc kèm điểm tương đồng (%) và lý do phù hợp.
    """
    try:
        recommender = JobRecommender.get_singleton()
        raw_jobs = recommender.recommend_jobs(
            cv_text=payload.cv_text,
            top_k=payload.top_k,
            industry=payload.industry,
            include_full_description=True,
        )
    except Exception as exc:
        logger.exception("Lỗi khi truy vấn gợi ý việc làm FAISS:")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Lỗi khi tìm kiếm việc làm gợi ý: {exc}",
        ) from exc

    formatted_jobs: List[RecommendedJobItem] = []
    for item in raw_jobs:
        reason = _build_fit_reason(cv_text=payload.cv_text, job_item=item)
        formatted_jobs.append(
            RecommendedJobItem(
                id=str(item.get("job_id", "")),
                title=str(item.get("job_title", "")),
                company=str(item.get("company_name", "")),
                industry=str(item.get("industry", "")),
                match_score=float(item.get("similarity_percentage", 0.0)),
                similarity_score=float(item.get("similarity_score", 0.0)),
                fit_reason=reason,
                skills=list(item.get("skills", [])),
                job_url=str(item.get("job_url", "")),
                job_description=str(item.get("job_description", "")),
            )
        )

    return RecommendJobsResponse(
        total=len(formatted_jobs),
        jobs=formatted_jobs,
    )


@app.get(
    "/api/v1/jobs/recent",
    response_model=RecentJobsResponse,
    status_code=status.HTTP_200_OK,
    tags=["3. Job Recommendation (1-vs-N)"],
)
def list_recent_jobs_endpoint(
    page: int = Query(default=1, ge=1, description="Số trang hiện tại (bắt đầu từ 1)"),
    page_size: int = Query(default=10, ge=1, le=50, description="Số lượng công việc trên mỗi trang"),
    industry: Optional[str] = Query(default=None, description="Lọc theo 1 trong 7 ngành nghề"),
    q: Optional[str] = Query(
        default=None,
        max_length=120,
        description="Từ khóa tìm kiếm theo chức danh, công ty hoặc kỹ năng",
    ),
    exclude_ids: Optional[str] = Query(
        default=None,
        description="Danh sách job_id cần loại trừ (phân tách bằng dấu phẩy, VD: Top 5 đã gợi ý)",
    ),
) -> RecentJobsResponse:
    """
    **API 4: Khám phá kho việc làm mới tuyển gần đây (xếp theo thời điểm cập nhật mới nhất -> cũ nhất)**
    - Hỗ trợ tìm kiếm từ khóa tiếng Việt có dấu/không dấu, lọc theo 7 ngành, phân trang 10 tin/trang
      và tự động loại trừ các vị trí đã hiển thị trong Top 5 gợi ý.
    """
    try:
        recommender = JobRecommender.get_singleton()
        excluded = (
            [item.strip() for item in exclude_ids.split(",") if item.strip()]
            if exclude_ids
            else []
        )
        result = recommender.list_recent_jobs(
            page=page,
            page_size=page_size,
            industry=industry,
            query=q,
            exclude_ids=excluded,
        )
    except Exception as exc:
        logger.exception("Lỗi khi tải danh sách việc làm mới tuyển:")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Không thể tải danh sách việc làm mới tuyển: {exc}",
        ) from exc

    items = [
        RecentJobItem(
            id=str(item.get("job_id", "")),
            title=str(item.get("job_title", "")),
            company=str(item.get("company_name", "")),
            industry=str(item.get("industry", "")),
            source_portal=str(item.get("source_portal", "")),
            last_seen_at=str(item.get("last_seen_at", "")),
            seniority_level=str(item.get("seniority_level", "")),
            skills=list(item.get("skills", [])),
            job_url=str(item.get("job_url", "")),
            job_description=str(item.get("job_description", "")),
        )
        for item in result["jobs"]
    ]

    return RecentJobsResponse(
        total=int(result["total"]),
        page=int(result["page"]),
        page_size=int(result["page_size"]),
        total_pages=int(result["total_pages"]),
        jobs=items,
    )


# ============================================================================
# STATIC FRONTEND SERVING (ALL-IN-ONE DEPLOYMENT — HUGGING FACE SPACES / DOCKER)
# ============================================================================

FRONTEND_DIST_DIR: Path = Path(__file__).resolve().parent.parent / "frontend" / "dist"
_FRONTEND_INDEX_FILE: Path = FRONTEND_DIST_DIR / "index.html"

if FRONTEND_DIST_DIR.exists() and _FRONTEND_INDEX_FILE.exists():
    _assets_dir = FRONTEND_DIST_DIR / "assets"
    if _assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=str(_assets_dir)), name="frontend-assets")

    _dist_root = FRONTEND_DIST_DIR.resolve()

    @app.get("/", include_in_schema=False)
    async def serve_spa_root() -> FileResponse:
        """Phục vụ trang chủ ReactJS SPA đã build."""
        return FileResponse(str(_FRONTEND_INDEX_FILE))

    @app.get("/{full_path:path}", include_in_schema=False)
    async def serve_spa_fallback(full_path: str) -> FileResponse:
        """Phục vụ tài nguyên tĩnh hợp lệ trong frontend/dist hoặc fallback về index.html cho SPA."""
        if full_path.startswith("api/"):
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Endpoint không tồn tại.")

        candidate = (FRONTEND_DIST_DIR / full_path).resolve()
        if candidate.is_relative_to(_dist_root) and candidate.is_file():
            return FileResponse(str(candidate))
        return FileResponse(str(_FRONTEND_INDEX_FILE))


