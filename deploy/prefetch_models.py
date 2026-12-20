"""
Module: deploy/prefetch_models.py
Mô tả: Script chạy 1 lần trong quá trình `docker build` (ví dụ `az acr build` trên Azure)
để tải sẵn toàn bộ mô hình vào ổ đĩa nội bộ của container:
  1. `paraphrase-multilingual-MiniLM-L12-v2` -> `/app/model_training/embedding_model`
  2. `EasyOCR` (`['vi', 'en']`) -> `$EASYOCR_MODULE_PATH`
  3. (Nếu có biến `HF_NER_MODEL_REPO`) mô hình `XLM-RoBERTa NER` -> `/app/model_training/best_ner_model`
     và chỉ mục `FAISS` (`jobs_vector.index`, `jobs_metadata.json`) -> `/app/model_training/`
Sau khi lưu xong sẽ dọn sạch cache tạm của Hugging Face để không bị nhân đôi dung lượng Docker image.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

APP_MODEL_DIR: Path = Path("/app/model_training")
NER_TARGET_DIR: Path = APP_MODEL_DIR / "best_ner_model"
EMBEDDING_TARGET_DIR: Path = APP_MODEL_DIR / "embedding_model"


def prefetch_all() -> None:
    APP_MODEL_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Pre-bake Multilingual MiniLM directly into local embedding_model directory
    print("[1/3] Pre-downloading SentenceTransformer (paraphrase-multilingual-MiniLM-L12-v2)...")
    from sentence_transformers import SentenceTransformer

    encoder = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2", device="cpu")
    encoder.save(str(EMBEDDING_TARGET_DIR))

    # 2. Pre-bake EasyOCR Vietnamese + English weights into EASYOCR_MODULE_PATH
    #    and run a real smoke test with quantize=False to guarantee zero CPU crash at runtime
    print("[2/3] Pre-downloading & smoke-testing EasyOCR weights (vi, en, quantize=False)...")
    import cv2  # type: ignore[import-untyped]
    import easyocr  # type: ignore[import-untyped]
    import numpy as np

    easyocr_dir = os.environ.get("EASYOCR_MODULE_PATH", "/home/user/.EasyOCR")
    Path(easyocr_dir).mkdir(parents=True, exist_ok=True)
    reader = easyocr.Reader(
        ["vi", "en"],
        gpu=False,
        verbose=False,
        quantize=False,
        model_storage_directory=easyocr_dir,
    )
    smoke_img = np.full((120, 420, 3), 255, dtype=np.uint8)
    cv2.putText(
        smoke_img,
        "Python FastAPI 3 years",
        (16, 72),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (0, 0, 0),
        2,
    )
    smoke_res = reader.readtext(smoke_img, detail=0, canvas_size=640, mag_ratio=1.0)
    print(f"      EasyOCR smoke test OK -> {smoke_res}")
    del reader, smoke_img

    # 3. Pre-bake fine-tuned XLM-RoBERTa NER + FAISS index when HF_NER_MODEL_REPO is provided
    hf_repo = os.environ.get("HF_NER_MODEL_REPO", "").strip()
    if hf_repo:
        print(f"[3/3] Pre-downloading NER model & FAISS index from Hugging Face Hub: {hf_repo}...")
        from huggingface_hub import hf_hub_download, snapshot_download

        NER_TARGET_DIR.mkdir(parents=True, exist_ok=True)
        snapshot_download(
            repo_id=hf_repo,
            local_dir=str(NER_TARGET_DIR),
            allow_patterns=[
                "config.json",
                "model.safetensors",
                "tokenizer*",
                "sentencepiece*",
                "special_tokens*",
                "optimal_label_thresholds.json",
            ],
        )

        for filename in ("jobs_vector.index", "jobs_metadata.json"):
            cached_file = hf_hub_download(repo_id=hf_repo, filename=f"faiss/{filename}")
            shutil.copy2(cached_file, APP_MODEL_DIR / filename)
    else:
        print("[3/3] HF_NER_MODEL_REPO chưa truyền lúc build — mô hình NER/FAISS sẽ được tải khi khởi chạy.")

    # Clean temporary Hugging Face hub cache so model weights aren't duplicated inside image layers
    hf_home = Path(os.environ.get("HF_HOME", "/home/user/.cache/huggingface"))
    if hf_home.exists():
        shutil.rmtree(hf_home, ignore_errors=True)
        hf_home.mkdir(parents=True, exist_ok=True)

    print("Hoàn tất pre-bake toàn bộ mô hình vào Docker image!")


if __name__ == "__main__":
    prefetch_all()
