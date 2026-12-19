# CareerCompass AI

Hệ thống **Phân tích Lỗ hổng Kỹ năng (1-vs-1)** và **Gợi ý Việc làm Đa ngành nghề (1-vs-N)** hỗ trợ song ngữ **Việt – Anh** trên **7 nhóm ngành** (`IT`, `Accounting`, `Marketing`, `Sales`, `HR`, `Design`, `Mechanical`).

---

## 1. Kiến trúc 4 giai đoạn

1. **Data Pipeline & Daily Sync (`data_pipeline/`):**
   - Thu thập tin tuyển dụng thực tế theo phân ngành từ `careerviet.vn` và `itviec.com` (`scraper_real.py`).
   - Lưu trữ tập trung bằng **SQLite** (`data_pipeline/jobs.db`, quản lý qua `job_store.py`) với cơ chế khử trùng URL/nội dung toàn cục và vòng đời `active` / `expired` (mặc định 15 ngày không xuất hiện lại sẽ chuyển `expired`).
   - Đồng bộ tự động hằng ngày qua `daily_sync.py`.
2. **Mô hình NER Đa ngành (`model_training/`):**
   - Nhận diện 5 nhóm thực thể (`SKILL`, `TOOL`, `DEGREE`, `EXPERIENCE`, `CERTIFICATE` — 11 nhãn BIO) bằng **`xlm-roberta-base`** fine-tune trên dữ liệu song ngữ đã lọc sạch Silver Labels (`prepare_ner_dataset.py`, `train_ner.py`, `CareerCompass_NER_Colab.ipynb`).
3. **CV Parser 100% Local & Đối sánh Lỗ hổng 3 tầng (`backend/`):**
   - Đọc PDF số bằng `PyMuPDF`, tiền xử lý ảnh CV (upscale + CLAHE + tự động phát hiện/tách CV 2 cột) bằng `OpenCV` kết hợp `EasyOCR` (`['vi', 'en']`).
   - Tách riêng `CV Extractor` và `JD Extractor`, hậu xử lý `Entity Sanitizer` (gọt tiền tố thừa, lọc mảnh vỡ, ngưỡng tự tin theo từng nhãn).
   - Đối sánh 3 tầng: (1) Khớp chính xác + từ điển đồng nghĩa song ngữ, (2) Gom nhóm công nghệ tương đương (OR-clusters), (3) **Cross-lingual Semantic Matching** bằng `paraphrase-multilingual-MiniLM-L12-v2` + hiển thị **Năng lực nổi bật bổ sung (`extra_strengths`)**.
4. **Hệ thống Gợi ý 1-vs-N & Đánh giá Thực nghiệm (`model_training/`, `evaluation/`):**
   - Lập chỉ mục `FAISS IndexFlatIP` (Cosine Similarity, 384 chiều) chỉ trên các tin `status = 'active'` từ `jobs.db`.
   - Bộ benchmark độc lập (`evaluation/run_benchmarks.py`) đo song song **Strict Exact F1** & **Relaxed Overlap F1** trên **50 JDs Ground Truth** (0% trùng Train/Val), Skill Gap Case Studies, và **FAISS vs Baseline TF-IDF** (`Precision@5`, `MRR`, Latency).

---

## 2. Cấu trúc thư mục

```text
careercompass-ai/
├── data_pipeline/        # scraper_real.py, job_store.py (jobs.db), daily_sync.py, auto_annotate.py
├── model_training/       # prepare_ner_dataset.py, train_ner.py, build_faiss_index.py, best_ner_model/
├── backend/              # main.py (FastAPI), services/{cv_parser,matcher,recommender}.py
├── frontend/             # ReactJS (Vite) + Tailwind CSS v4
├── evaluation/           # prepare_gold_50.py, annotator.html, ANNOTATION_GUIDELINES.md, run_benchmarks.py
├── requirements.txt      # Danh sách thư viện Python cốt lõi
└── .env.example          # Mẫu biến môi trường
```

---

## 3. Hướng dẫn cài đặt & khởi chạy

### Cài đặt môi trường
```bash
# Backend Python
python3 -m venv venv
./venv/bin/pip install -r requirements.txt
cp .env.example .env

# Frontend ReactJS
cd frontend && npm install
```

### Khởi chạy hệ thống Web (2 Terminal)
```bash
# Terminal 1 — FastAPI Backend (Cổng 8000, Swagger UI tại /docs)
cd /home/kulin2345/careercompass-ai
./venv/bin/uvicorn backend.main:app --host 0.0.0.0 --port 8000

# Terminal 2 — ReactJS Frontend (Cổng 5173)
cd /home/kulin2345/careercompass-ai/frontend
npm run dev
```
Mở trình duyệt tại `http://localhost:5173`.

---

## 4. Vận hành Daily Sync & Đánh giá Benchmark

```bash
# Đồng bộ dữ liệu mới (cào mới + khử trùng + cập nhật active/expired 15 ngày + rebuild FAISS)
./venv/bin/python -m data_pipeline.daily_sync --expire-days 15

# Duyệt tay 50 JDs Ground Truth theo quy tắc chuẩn (evaluation/ANNOTATION_GUIDELINES.md)
cd evaluation && python3 -m http.server 8088
# Mở http://localhost:8088/annotator.html

# Chạy bộ Benchmark thực nghiệm 3 tầng (xuất evaluation/benchmark_report.md)
cd /home/kulin2345/careercompass-ai
./venv/bin/python -m evaluation.run_benchmarks
```
