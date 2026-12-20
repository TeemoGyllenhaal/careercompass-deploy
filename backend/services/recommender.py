"""
Module: backend/services/recommender.py
Mô tả: Dịch vụ Gợi ý Việc làm Đa ngành (Job Recommendation Engine - Bài toán 1-vs-N)
sử dụng FAISS Vector Search và mô hình `paraphrase-multilingual-MiniLM-L12-v2`.

Đặc điểm kỹ thuật:
1. Tối ưu tốc độ nạp model (Singleton Pattern):
   - Chỉ nạp `jobs_vector.index`, `jobs_metadata.json` và mô hình `SentenceTransformer`
     vào RAM đúng 1 lần duy nhất khi khởi chạy, giúp mỗi lượt truy vấn `recommend_jobs()`
     chỉ tốn ~15–30 mili-giây.
2. Hỗ trợ lọc theo ngành nghề tùy chọn (`industry`) và khử trùng lặp công việc trùng tiêu đề/công ty.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import re
import unicodedata
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from backend.services.cv_parser import segment_cv_sections
from backend.services.matcher import extract_cv_date_range_years, extract_experience_years

logger = logging.getLogger(__name__)
if not logger.handlers:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - [%(levelname)s] - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

BASE_DIR: Path = Path(__file__).resolve().parent.parent.parent
DEFAULT_FAISS_INDEX_PATH: Path = BASE_DIR / "model_training" / "jobs_vector.index"
DEFAULT_METADATA_PATH: Path = BASE_DIR / "model_training" / "jobs_metadata.json"
DEFAULT_EMBEDDING_MODEL: str = "paraphrase-multilingual-MiniLM-L12-v2"
LOCAL_EMBEDDING_MODEL_DIR: Path = BASE_DIR / "model_training" / "embedding_model"

SENIORITY_ORDER: Dict[str, int] = {
    "intern": 0,
    "fresher": 1,
    "junior": 2,
    "mid": 3,
    "senior": 4,
    "manager": 5,
}

PRIMARY_INDUSTRY_ORDER: Tuple[str, ...] = (
    "IT",
    "Accounting",
    "Marketing",
    "Sales",
    "HR",
    "Design",
    "Mechanical",
)


def _fold_vietnamese(text: str) -> str:
    """Chuyển chuỗi tiếng Việt về chữ thường không dấu để tìm kiếm linh hoạt cả có dấu và không dấu."""
    if not text:
        return ""
    lowered = text.lower().replace("đ", "d")
    decomposed = unicodedata.normalize("NFD", lowered)
    return "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")


def extract_core_cv_summary_for_embedding(cv_text: str, max_chars: int = 650) -> str:
    """
    Trích phần nội dung cốt lõi của CV (chức danh mục tiêu + kỹ năng/công cụ + kinh nghiệm + học vấn)
    đưa lên đầu chuỗi để nằm trọn trong giới hạn 128 token của Multilingual MiniLM, tránh bị cắt cụt
    khi CV có phần thông tin cá nhân/giới thiệu dài ở đầu trang.
    """
    cleaned = re.sub(r"https?://\S+|www\.\S+|[\w.+-]+@[\w-]+\.[\w.-]+", " ", cv_text or "")
    cleaned = re.sub(r"(?:\+?84|0)\s*[\d.\-\s]{8,12}\b", " ", cleaned)
    sections = segment_cv_sections(cleaned)

    if len(sections) >= 2:
        parts: List[str] = []
        header = sections.get("header", "")
        if header:
            header_lines = [ln.strip() for ln in header.splitlines() if ln.strip()][:2]
            if header_lines:
                parts.append(" ".join(header_lines))
        for key in ("skills", "experience", "projects", "education", "summary"):
            body = sections.get(key, "")
            if body:
                parts.append(re.sub(r"\s+", " ", body).strip())
        focused = " | ".join(parts).strip()
        if focused:
            return focused[:max_chars]

    return re.sub(r"\s+", " ", cleaned).strip()[:max_chars]


def infer_cv_seniority_level(cv_text: str) -> Optional[int]:
    """Ước lượng cấp bậc kinh nghiệm của ứng viên (0=Intern .. 5=Manager) từ CV để tái xếp hạng gợi ý."""
    low = (cv_text or "").lower()
    first_lines = " ".join(low.splitlines()[:3])
    if re.search(r"\b(?:intern(?:ship)?|thực\s+tập\s+sinh|thực\s+tập)\b", first_lines):
        return SENIORITY_ORDER["intern"]
    if re.search(r"\b(?:director|giám\s+đốc|head\s+of|manager|trưởng\s+phòng|kế\s+toán\s+trưởng|lead)\b", first_lines):
        return SENIORITY_ORDER["manager"]
    if re.search(r"\b(?:senior|sr\.?|principal|chuyên\s+gia)\b", first_lines):
        return SENIORITY_ORDER["senior"]

    years = extract_experience_years([cv_text], is_jd_requirement=False)
    if years is None:
        years = extract_cv_date_range_years(cv_text)

    if years is not None:
        if years < 0.8:
            return SENIORITY_ORDER["fresher"]
        if years < 2.0:
            return SENIORITY_ORDER["junior"]
        if years < 5.0:
            return SENIORITY_ORDER["mid"]
        return SENIORITY_ORDER["senior"]

    if re.search(r"\b(?:fresher|mới\s+tốt\s+nghiệp|sinh\s+viên\s+năm\s+cuối)\b", low):
        return SENIORITY_ORDER["fresher"]
    # Nếu CV không nhắc đến chức danh quản lý/lead hay kinh nghiệm >= 5 năm, mặc định cấp độ chuyên viên/kỹ sư (mid)
    return SENIORITY_ORDER["mid"]


def _infer_job_seniority_int(job_meta: Dict[str, Any]) -> int:
    """Đọc cấp bậc từ metadata hoặc suy luận nhanh từ tiêu đề công việc."""
    lvl_str = str(job_meta.get("seniority_level") or "").strip().lower()
    if lvl_str in SENIORITY_ORDER:
        return SENIORITY_ORDER[lvl_str]
    title_low = str(job_meta.get("job_title") or "").lower()
    if re.search(r"\b(?:intern(?:ship)?|thực\s+tập|trainee)\b", title_low):
        return SENIORITY_ORDER["intern"]
    if re.search(
        r"\b(?:director|giám\s+đốc|head\s+of|vp|chief|manager|trưởng\s+phòng|"
        r"trưởng\s+nhóm|quản\s+lý|kế\s+toán\s+trưởng|team\s+lead|tech\s+lead|lead\b|supervisor|giám\s+sát)",
        title_low,
    ):
        return SENIORITY_ORDER["manager"]
    if re.search(r"\b(?:senior|sr\.?|principal|staff|chuyên\s+gia|cao\s+cấp)\b", title_low):
        return SENIORITY_ORDER["senior"]
    if re.search(r"\b(?:fresher|mới\s+tốt\s+nghiệp)\b", title_low):
        return SENIORITY_ORDER["fresher"]
    if re.search(r"\b(?:junior|jr\.?)\b", title_low):
        return SENIORITY_ORDER["junior"]
    return SENIORITY_ORDER["mid"]


def _extract_cv_role_and_skill_terms(cv_text: str) -> Tuple[List[str], List[str]]:
    """Extract distinctive role terms (headline) and technical/domain terms from CV for portal-fair re-ranking."""
    clean = re.sub(r"\s+", " ", (cv_text or "").strip()).lower()
    first_lines = " ".join((cv_text or "").splitlines()[:3]).lower()

    # Role-defining phrases (bilingual VI-EN) checked against job_title
    role_vocab = (
        "backend", "back-end", "back end", "frontend", "front-end", "fullstack", "full-stack",
        "python", "java", "golang", "node.js", "nodejs", "reactjs", "flutter", "devops",
        "ai engineer", "machine learning", "deep learning", "data engineer", "data scientist",
        "data analyst", "business analyst", "tester", "qa", "qc",
        "kế toán tổng hợp", "kế toán thuế", "kế toán công nợ", "kiểm toán", "kế toán",
        "digital marketing", "content marketing", "performance marketing", "seo", "brand",
        "kinh doanh b2b", "b2b", "sales", "kinh doanh", "account executive",
        "tuyển dụng", "c&b", "nhân sự", "hr generalist", "hành chính nhân sự",
        "ui/ux", "ux/ui", "graphic design", "product design", "thiết kế đồ họa", "designer",
        "cơ khí", "chế tạo", "khuôn mẫu", "cnc", "autocad", "solidworks", "mep", "hvac",
    )
    role_terms = [t for t in role_vocab if re.search(rf"(?<![0-9a-zà-ỹ_]){re.escape(t)}(?![0-9a-zà-ỹ_])", first_lines)]

    # Domain/tool terms checked across job_title + job_description + skills (portal-agnostic!)
    skill_vocab = (
        "python", "fastapi", "django", "flask", "java", "spring boot", "javascript", "typescript",
        "react", "node.js", "postgresql", "mysql", "mongodb", "redis", "docker", "kubernetes",
        "aws", "gcp", "azure", "pytorch", "tensorflow", "llm", "rag", "nlp", "computer vision",
        "misa", "sap", "fast accounting", "excel", "báo cáo tài chính", "quyết toán thuế", "gtgt",
        "google ads", "facebook ads", "tiktok ads", "google analytics", "ga4", "seo", "sem",
        "crm", "salesforce", "hubspot", "b2b", "chốt hợp đồng", "đàm phán",
        "bhxh", "c&b", "luật lao động", "tính lương", "tuyển dụng",
        "figma", "photoshop", "illustrator", "after effects", "premiere", "wireframe", "ui/ux",
        "autocad", "solidworks", "catia", "revit", "plc", "cnc", "bản vẽ kỹ thuật", "khuôn mẫu",
    )
    skill_terms = [t for t in skill_vocab if re.search(rf"(?<![0-9a-zà-ỹ_]){re.escape(t)}(?![0-9a-zà-ỹ_])", clean)]
    return role_terms, skill_terms


def _compute_portal_fair_lexical_bonus(
    role_terms: Sequence[str],
    skill_terms: Sequence[str],
    job_meta: Dict[str, Any],
) -> float:
    """Compute a portal-agnostic lexical alignment bonus using job_title + job_description + skills."""
    title_low = str(job_meta.get("job_title") or "").lower()
    desc_low = str(job_meta.get("job_description") or "")[:900].lower()
    skills_low = " ".join(str(s).lower() for s in (job_meta.get("skills") or []))
    jd_haystack = f"{title_low} {skills_low} {desc_low}"

    bonus = 0.0
    role_hits = sum(
        1
        for term in role_terms
        if re.search(rf"(?<![0-9a-zà-ỹ_]){re.escape(term)}(?![0-9a-zà-ỹ_])", title_low)
    )
    if role_hits > 0:
        bonus += min(0.045, role_hits * 0.022)

    skill_hits = sum(
        1
        for term in skill_terms
        if re.search(rf"(?<![0-9a-zà-ỹ_]){re.escape(term)}(?![0-9a-zà-ỹ_])", jd_haystack)
    )
    if skill_hits > 0:
        bonus += min(0.045, skill_hits * 0.009)

    return bonus


class JobRecommender:
    """
    Class phụ trách tải chỉ mục FAISS (`jobs_vector.index`), dữ liệu metadata (`jobs_metadata.json`)
    và mô hình `sentence-transformers` để truy vấn Top K công việc phù hợp nhất với CV.
    """

    _instance: Optional["JobRecommender"] = None

    def __init__(
        self,
        index_path: Path = DEFAULT_FAISS_INDEX_PATH,
        metadata_path: Path = DEFAULT_METADATA_PATH,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
    ) -> None:
        self.index_path: Path = Path(index_path)
        self.metadata_path: Path = Path(metadata_path)
        self.model_name: str = model_name

        resolved_index_path: Path = self.index_path
        resolved_metadata_path: Path = self.metadata_path

        if not resolved_index_path.exists() or not resolved_metadata_path.exists():
            hf_repo_id = (
                os.getenv("HF_ARTIFACTS_REPO") or os.getenv("HF_NER_MODEL_REPO") or ""
            ).strip()
            if hf_repo_id:
                try:
                    from huggingface_hub import hf_hub_download
                except ImportError as exc:
                    raise RuntimeError(
                        "Thiếu thư viện 'huggingface_hub' để tải chỉ mục FAISS từ Hugging Face Hub."
                    ) from exc

                hf_token = os.getenv("HF_TOKEN") or None
                if not resolved_index_path.exists():
                    logger.info(
                        f"Đang tải FAISS index từ Hugging Face Hub '{hf_repo_id}/faiss/jobs_vector.index'..."
                    )
                    resolved_index_path = Path(
                        hf_hub_download(
                            repo_id=hf_repo_id,
                            filename="faiss/jobs_vector.index",
                            token=hf_token,
                        )
                    )
                if not resolved_metadata_path.exists():
                    logger.info(
                        f"Đang tải jobs metadata từ Hugging Face Hub '{hf_repo_id}/faiss/jobs_metadata.json'..."
                    )
                    resolved_metadata_path = Path(
                        hf_hub_download(
                            repo_id=hf_repo_id,
                            filename="faiss/jobs_metadata.json",
                            token=hf_token,
                        )
                    )

        if not resolved_index_path.exists():
            raise FileNotFoundError(
                f"Không tìm thấy file FAISS index tại '{self.index_path}'. "
                f"Vui lòng chạy lệnh: ./venv/bin/python -m model_training.build_faiss_index hoặc cấu hình HF_NER_MODEL_REPO!"
            )
        if not resolved_metadata_path.exists():
            raise FileNotFoundError(
                f"Không tìm thấy file metadata tại '{self.metadata_path}'. "
                f"Vui lòng chạy lệnh: ./venv/bin/python -m model_training.build_faiss_index hoặc cấu hình HF_NER_MODEL_REPO!"
            )

        try:
            import faiss  # type: ignore[import-untyped]
            import torch
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError(
                "Thiếu thư viện 'sentence-transformers' hoặc 'faiss-cpu'. "
                "Vui lòng cài đặt: ./venv/bin/pip install sentence-transformers faiss-cpu"
            ) from exc

        logger.info(f"Đang nạp FAISS index từ '{resolved_index_path}'...")
        self.index = faiss.read_index(str(resolved_index_path))

        logger.info(f"Đang nạp metadata từ '{resolved_metadata_path}'...")
        raw_meta = json.loads(resolved_metadata_path.read_text(encoding="utf-8"))
        if not isinstance(raw_meta, list):
            raise ValueError("Cấu trúc file jobs_metadata.json không phải là danh sách (list).")
        self.metadata: List[Dict[str, Any]] = raw_meta

        if self.index.ntotal != len(self.metadata):
            logger.warning(
                f"Số lượng vector trong FAISS ({self.index.ntotal}) khác với số bản ghi metadata ({len(self.metadata)})!"
            )

        device = "cuda" if torch.cuda.is_available() else "cpu"
        resolved_model_path = (
            str(LOCAL_EMBEDDING_MODEL_DIR)
            if (LOCAL_EMBEDDING_MODEL_DIR / "config.json").exists()
            and self.model_name == DEFAULT_EMBEDDING_MODEL
            else self.model_name
        )
        logger.info(
            f"Đang nạp mô hình Sentence-Transformer từ '{resolved_model_path}' (device={device.upper()})..."
        )
        self.encoder = SentenceTransformer(resolved_model_path, device=device)

    @classmethod
    def get_singleton(
        cls,
        index_path: Path = DEFAULT_FAISS_INDEX_PATH,
        metadata_path: Path = DEFAULT_METADATA_PATH,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
    ) -> "JobRecommender":
        """Trả về thực thể Singleton của `JobRecommender` để không phải load lại model giữa các request API."""
        if (
            cls._instance is None
            or cls._instance.index_path != Path(index_path)
            or cls._instance.metadata_path != Path(metadata_path)
        ):
            cls._instance = cls(
                index_path=index_path,
                metadata_path=metadata_path,
                model_name=model_name,
            )
        return cls._instance

    def recommend_jobs(
        self,
        cv_text: str,
        top_k: int = 5,
        industry: Optional[str] = None,
        include_full_description: bool = False,
    ) -> List[Dict[str, Any]]:
        """
        Nhận đầu vào là văn bản CV (`cv_text`), mã hóa thành 1 vector chuẩn hóa L2,
        sau đó dùng hàm `search` của FAISS quét trong index để lấy ra Top K việc làm
        có độ tương đồng Cosine cao nhất.

        Args:
            cv_text: Nội dung văn bản CV của ứng viên.
            top_k: Số lượng công việc gợi ý muốn lấy (mặc định: 5).
            industry: Bộ lọc ngành nghề tùy chọn (VD: `"IT"`, `"Accounting"`, `"Marketing"`...).
            include_full_description: Nếu `True`, trả về toàn bộ `job_description`; nếu `False`, trả về đoạn trích ngắn gọn.

        Returns:
            Danh sách các dictionary chứa thông tin công việc và `similarity_score`.
        """
        if not cv_text or not cv_text.strip():
            raise ValueError("Văn bản CV đầu vào không được để trống.")
        if top_k <= 0:
            raise ValueError("Tham số top_k phải lớn hơn 0.")

        focused_cv = extract_core_cv_summary_for_embedding(cv_text)
        query_vector: np.ndarray = self.encoder.encode(
            [focused_cv],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        query_vector = np.ascontiguousarray(query_vector, dtype=np.float32)

        total_items = int(self.index.ntotal)
        if total_items == 0:
            return []

        # Khi có lọc theo ngành, quét toàn bộ kho vector active (< 1ms trên FAISS IndexFlatIP)
        # Khi không lọc ngành, lấy Top-40 ứng viên để tái xếp hạng theo cấp bậc & kỹ năng lõi
        search_pool_size = (
            total_items
            if industry
            else min(total_items, max(top_k * 8, 40))
        )

        scores, indices = self.index.search(query_vector, search_pool_size)
        raw_scores = scores[0]
        raw_indices = indices[0]

        cv_seniority = infer_cv_seniority_level(cv_text)
        cv_role_terms, cv_skill_terms = _extract_cv_role_and_skill_terms(cv_text)
        target_industry = industry.strip().lower() if industry else None

        candidates: List[Tuple[float, float, int, Dict[str, Any]]] = []
        seen_signatures: Set[Tuple[str, str]] = set()

        for score_val, faiss_idx in zip(raw_scores, raw_indices):
            idx_int = int(faiss_idx)
            if idx_int < 0 or idx_int >= len(self.metadata):
                continue

            job_meta = self.metadata[idx_int]
            job_ind = str(job_meta.get("industry", "")).strip()
            job_industries_raw = job_meta.get("industries")
            job_industries = (
                [str(i).strip().lower() for i in job_industries_raw if str(i).strip()]
                if isinstance(job_industries_raw, list) and job_industries_raw
                else [job_ind.lower()]
            )

            if target_industry and target_industry not in job_industries:
                continue

            title = str(job_meta.get("job_title", "")).strip()
            company = str(job_meta.get("company_name", "")).strip()
            sig = (title.lower(), company.lower())
            if sig in seen_signatures:
                continue
            seen_signatures.add(sig)

            base_sim = float(max(0.0, min(1.0, float(score_val))))
            rerank_score = base_sim

            # Tái xếp hạng nhẹ theo cấp bậc kinh nghiệm (tránh gợi ý Manager cho ứng viên Junior/Fresher hoặc Intern cho Mid/Senior)
            if cv_seniority is not None:
                job_seniority = _infer_job_seniority_int(job_meta)
                level_gap = abs(job_seniority - cv_seniority)
                if level_gap >= 3:
                    rerank_score -= 0.09
                elif level_gap == 2:
                    rerank_score -= 0.05

            # Thưởng công bằng mọi cổng nguồn dựa trên độ khớp vai trò tiêu đề & kỹ năng lõi toàn văn JD
            rerank_score += _compute_portal_fair_lexical_bonus(
                cv_role_terms, cv_skill_terms, job_meta
            )
            rerank_score = float(max(0.0, min(0.9999, rerank_score)))

            candidates.append((rerank_score, base_sim, idx_int, job_meta))
            if len(candidates) >= max(top_k * 8, 40):
                break

        candidates.sort(key=lambda x: (x[0], x[1]), reverse=True)

        # Đa dạng doanh nghiệp trong Top-K (mỗi công ty tối đa 1 vị trí, chỉ chèn thêm nếu thiếu số lượng)
        selected_candidates: List[Tuple[float, float, int, Dict[str, Any]]] = []
        overflow_candidates: List[Tuple[float, float, int, Dict[str, Any]]] = []
        seen_companies: Set[str] = set()
        for cand in candidates:
            comp_key = re.sub(r"\s+", " ", str(cand[3].get("company_name", "")).strip().lower())
            is_named_comp = bool(comp_key and comp_key not in {"chưa cập nhật", "n/a", "unknown"})
            if is_named_comp and comp_key in seen_companies:
                overflow_candidates.append(cand)
                continue
            if is_named_comp:
                seen_companies.add(comp_key)
            selected_candidates.append(cand)
            if len(selected_candidates) >= top_k:
                break
        if len(selected_candidates) < top_k:
            selected_candidates.extend(overflow_candidates[: top_k - len(selected_candidates)])

        recommendations: List[Dict[str, Any]] = []
        for rerank_val, sim_score, idx_int, job_meta in selected_candidates[:top_k]:
            title = str(job_meta.get("job_title", "")).strip()
            company = str(job_meta.get("company_name", "")).strip()
            job_ind = str(job_meta.get("industry", "")).strip()
            full_desc = str(job_meta.get("job_description", ""))
            desc_output = (
                full_desc
                if include_full_description
                else (full_desc[:350] + "..." if len(full_desc) > 350 else full_desc)
            )

            recommendations.append(
                {
                    "rank": len(recommendations) + 1,
                    "job_id": job_meta.get("job_id", f"job_{idx_int}"),
                    "job_title": title,
                    "company_name": company,
                    "industry": job_ind,
                    "industries": job_meta.get("industries") or [job_ind],
                    "seniority_level": job_meta.get("seniority_level", ""),
                    "source_portal": job_meta.get("source_portal", ""),
                    "skills": job_meta.get("skills", []),
                    "job_url": job_meta.get("job_url", ""),
                    "similarity_score": round(rerank_val, 4),
                    "similarity_percentage": round(rerank_val * 100.0, 2),
                    "raw_cosine_percentage": round(sim_score * 100.0, 2),
                    "job_description": desc_output,
                }
            )

        return recommendations

    def list_recent_jobs(
        self,
        page: int = 1,
        page_size: int = 10,
        industry: Optional[str] = None,
        query: Optional[str] = None,
        exclude_ids: Optional[Sequence[str]] = None,
    ) -> Dict[str, Any]:
        """
        Trả về danh sách việc làm đang hoạt động xếp theo thời điểm cập nhật mới nhất -> cũ nhất,
        hỗ trợ lọc theo ngành, tìm kiếm từ khóa (tiếng Việt có dấu & không dấu), loại trừ các ID
        đã nằm trong Top 5 gợi ý và phân trang.
        """
        safe_page = max(1, int(page))
        safe_page_size = max(1, min(50, int(page_size)))
        excluded_set: Set[str] = {str(x).strip() for x in (exclude_ids or []) if str(x).strip()}
        target_industry = industry.strip().lower() if industry and industry.strip() else None
        query_tokens = [tok for tok in _fold_vietnamese((query or "").strip()).split() if tok]
        query_patterns = [
            re.compile(rf"(?<![a-z0-9]){re.escape(tok)}(?![a-z0-9])")
            for tok in query_tokens
        ]

        # 1. Lọc và khử trùng các tin lặp tiêu đề + công ty (ưu tiên giữ bản ghi last_seen_at mới nhất)
        sorted_meta = sorted(
            enumerate(self.metadata),
            key=lambda pair: str(pair[1].get("last_seen_at") or ""),
            reverse=True,
        )

        filtered: List[Tuple[int, Dict[str, Any]]] = []
        seen_signatures: Set[Tuple[str, str]] = set()

        for idx_int, job_meta in sorted_meta:
            job_id = str(job_meta.get("job_id") or f"job_{idx_int}")
            if job_id in excluded_set:
                continue

            job_ind = str(job_meta.get("industry", "")).strip()
            job_industries_raw = job_meta.get("industries")
            job_industries = (
                [str(i).strip().lower() for i in job_industries_raw if str(i).strip()]
                if isinstance(job_industries_raw, list) and job_industries_raw
                else [job_ind.lower()]
            )
            if target_industry and target_industry not in job_industries:
                continue

            title = str(job_meta.get("job_title", "")).strip()
            company = str(job_meta.get("company_name", "")).strip()
            skills_list = [str(s).strip() for s in (job_meta.get("skills") or []) if str(s).strip()]

            if query_patterns:
                searchable = _fold_vietnamese(
                    f"{title} {company} {job_ind} {' '.join(skills_list)}"
                )
                if not all(pat.search(searchable) for pat in query_patterns):
                    continue

            # Gom trùng tin cùng công ty chỉ khác tag khu vực đầu tiêu đề (VD: [BÌNH CHÁNH], [TÂN BÌNH])
            base_title = re.sub(r"^\[[^\]]+\]\s*", "", title.lower()).strip()
            base_title = re.sub(r"\s+", " ", base_title)
            comp_norm = re.sub(r"\s+", " ", company.lower()).strip()
            sig = (base_title, comp_norm)
            if sig in seen_signatures:
                continue
            seen_signatures.add(sig)

            filtered.append((idx_int, job_meta))

        # 2. Xếp theo ngày mới nhất -> cũ nhất; nếu xem tất cả 7 ngành không lọc từ khóa thì xen kẽ đều 7 ngành trong cùng 1 ngày
        ordered: List[Tuple[int, Dict[str, Any]]] = []
        if target_industry is None and not query_tokens:
            by_day: Dict[str, List[Tuple[int, Dict[str, Any]]]] = defaultdict(list)
            for item in filtered:
                day_key = str(item[1].get("last_seen_at") or "")[:10]
                by_day[day_key].append(item)

            for day_key in sorted(by_day.keys(), reverse=True):
                ind_queues: Dict[str, deque[Tuple[int, Dict[str, Any]]]] = defaultdict(deque)
                for item in by_day[day_key]:
                    ind_name = str(item[1].get("industry", "")).strip() or "Other"
                    ind_queues[ind_name].append(item)

                extra_inds = sorted(k for k in ind_queues.keys() if k not in PRIMARY_INDUSTRY_ORDER)
                cycle_order = [k for k in PRIMARY_INDUSTRY_ORDER if k in ind_queues] + extra_inds

                while cycle_order:
                    next_cycle: List[str] = []
                    for ind_name in cycle_order:
                        q = ind_queues[ind_name]
                        if q:
                            ordered.append(q.popleft())
                        if q:
                            next_cycle.append(ind_name)
                    cycle_order = next_cycle
        else:
            ordered = filtered

        total = len(ordered)
        total_pages = max(1, math.ceil(total / safe_page_size)) if total > 0 else 1
        clamped_page = min(safe_page, total_pages)
        start = (clamped_page - 1) * safe_page_size
        page_slice = ordered[start : start + safe_page_size]

        jobs_payload: List[Dict[str, Any]] = []
        for idx_int, job_meta in page_slice:
            jobs_payload.append(
                {
                    "job_id": str(job_meta.get("job_id") or f"job_{idx_int}"),
                    "job_title": str(job_meta.get("job_title", "")).strip(),
                    "company_name": str(job_meta.get("company_name", "")).strip(),
                    "industry": str(job_meta.get("industry", "")).strip(),
                    "source_portal": str(job_meta.get("source_portal", "")).strip(),
                    "last_seen_at": str(job_meta.get("last_seen_at", "")).strip(),
                    "seniority_level": str(job_meta.get("seniority_level", "")).strip(),
                    "skills": list(job_meta.get("skills", []) or []),
                    "job_url": str(job_meta.get("job_url", "")).strip(),
                    "job_description": str(job_meta.get("job_description", "")),
                }
            )

        return {
            "total": total,
            "page": clamped_page,
            "page_size": safe_page_size,
            "total_pages": total_pages,
            "jobs": jobs_payload,
        }


def recommend_jobs(
    cv_text: str,
    top_k: int = 5,
    industry: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Hàm bọc tiện ích gọi Singleton `JobRecommender` để lấy danh sách Top K việc làm."""
    recommender = JobRecommender.get_singleton()
    return recommender.recommend_jobs(
        cv_text=cv_text,
        top_k=top_k,
        industry=industry,
    )


def main() -> None:
    """CLI kiểm thử gợi ý việc làm trực tiếp từ terminal."""
    parser = argparse.ArgumentParser(
        description="CareerCompass AI - Gợi ý Top K việc làm đa ngành từ FAISS Index"
    )
    parser.add_argument("--cv-text", type=str, default=None, help="Văn bản CV")
    parser.add_argument("--top-k", type=int, default=5, help="Số lượng job gợi ý")
    parser.add_argument(
        "--industry",
        type=str,
        default=None,
        help="Lọc theo ngành nghề (IT, Accounting, Marketing, Sales, HR, Design, Mechanical)",
    )
    args = parser.parse_args()

    sample_cv = args.cv_text or (
        "Lập trình viên Backend Python với 3 năm kinh nghiệm phát triển RESTful API bằng FastAPI, Django, "
        "cơ sở dữ liệu PostgreSQL, MongoDB, triển khai hệ thống với Docker, Kubernetes và AWS."
    )

    results = recommend_jobs(
        cv_text=sample_cv,
        top_k=args.top_k,
        industry=args.industry,
    )
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

