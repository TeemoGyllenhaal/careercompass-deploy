import React, { useEffect, useState } from "react";
import UploadBox from "./components/UploadBox";
import SkillGapBoard from "./components/SkillGapBoard";
import JobCard from "./components/JobCard";
import {
  SAMPLE_PROFILES,
  analyzeSkillGap,
  fetchRecommendedJobs,
  fetchSystemHealth,
  uploadCVFile,
} from "./services/api";

const BASE_INDUSTRIES = [
  { value: "", label: "Tất cả 7 ngành (đang tuyển)" },
  { value: "IT", label: "Công nghệ thông tin (IT)" },
  { value: "Accounting", label: "Kế toán và Kiểm toán" },
  { value: "Marketing", label: "Marketing và Truyền thông" },
  { value: "Sales", label: "Kinh doanh và Bán hàng" },
  { value: "HR", label: "Nhân sự (HR)" },
  { value: "Design", label: "Thiết kế (Design)" },
  { value: "Mechanical", label: "Cơ khí và Kỹ thuật" },
];

export default function App() {
  const defaultSample = SAMPLE_PROFILES.accounting;

  const [cvText, setCvText] = useState(defaultSample.cvText);
  const [jdText, setJdText] = useState(defaultSample.jdText);
  const [selectedJobTitle, setSelectedJobTitle] = useState(
    "Mẫu JD Kế toán tổng hợp"
  );
  const [industryFilter, setIndustryFilter] = useState("");

  const [cvEntities, setCvEntities] = useState(null);
  const [uploadedFileInfo, setUploadedFileInfo] = useState(null);

  const [gapResult, setGapResult] = useState(null);
  const [recommendedJobs, setRecommendedJobs] = useState([]);

  const [isUploading, setIsUploading] = useState(false);
  const [isAnalyzingGap, setIsAnalyzingGap] = useState(false);
  const [isRecommending, setIsRecommending] = useState(false);
  const [errorMessage, setErrorMessage] = useState("");
  const [activeJobsCount, setActiveJobsCount] = useState(null);

  useEffect(() => {
    fetchSystemHealth()
      .then((info) => {
        if (info && typeof info.active_jobs_count === "number" && info.active_jobs_count > 0) {
          setActiveJobsCount(info.active_jobs_count);
        }
      })
      .catch(() => {});
    handleFullPipelineRun(defaultSample.cvText, defaultSample.jdText, "");
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const handleFullPipelineRun = async (
    targetCvText,
    targetJdText,
    targetIndustry = industryFilter
  ) => {
    if (!targetCvText || targetCvText.trim().length < 10) {
      setErrorMessage("Vui lòng nhập hoặc tải lên văn bản CV tối thiểu 10 ký tự.");
      return;
    }

    setErrorMessage("");
    setIsAnalyzingGap(true);
    setIsRecommending(true);

    try {
      const [gapRes, recRes] = await Promise.all([
        targetJdText && targetJdText.trim().length >= 10
          ? analyzeSkillGap(targetCvText, targetJdText)
          : Promise.resolve(null),
        fetchRecommendedJobs(targetCvText, 5, targetIndustry || null),
      ]);

      if (gapRes) {
        setGapResult(gapRes);
        if (gapRes.cv_entities) {
          setCvEntities(gapRes.cv_entities);
        }
      }
      if (recRes && Array.isArray(recRes.jobs)) {
        setRecommendedJobs(recRes.jobs);
      }
    } catch (err) {
      setErrorMessage(
        err.message ||
          "Không thể kết nối tới Backend API (hãy kiểm tra uvicorn đang chạy ở cổng 8000)."
      );
    } finally {
      setIsAnalyzingGap(false);
      setIsRecommending(false);
    }
  };

  const handleFileUpload = async (file) => {
    setErrorMessage("");
    setIsUploading(true);

    try {
      const uploadRes = await uploadCVFile(file);
      setUploadedFileInfo({
        file_name: uploadRes.file_name,
        file_type: uploadRes.file_type,
        extraction_method: uploadRes.extraction_method,
        page_count: uploadRes.page_count,
      });
      setCvText(uploadRes.raw_text);
      setCvEntities(uploadRes.entities);

      await handleFullPipelineRun(uploadRes.raw_text, jdText, industryFilter);
    } catch (err) {
      setErrorMessage(err.message || "Lỗi khi tải file CV lên hệ thống.");
    } finally {
      setIsUploading(false);
    }
  };

  const handleSelectSample = (sample) => {
    setUploadedFileInfo(null);
    setCvText(sample.cvText);
    setJdText(sample.jdText);
    setSelectedJobTitle(sample.label.replace("Mẫu CV:", "Mẫu JD:"));
    handleFullPipelineRun(sample.cvText, sample.jdText, industryFilter);
  };

  const handleRunGapOnly = async () => {
    if (!cvText || cvText.trim().length < 10) {
      setErrorMessage("Vui lòng nhập nội dung CV trước khi phân tích.");
      return;
    }
    if (!jdText || jdText.trim().length < 10) {
      setErrorMessage("Vui lòng nhập nội dung JD mục tiêu để đối sánh.");
      return;
    }

    setErrorMessage("");
    setIsAnalyzingGap(true);
    try {
      const res = await analyzeSkillGap(cvText, jdText);
      setGapResult(res);
      if (res.cv_entities) {
        setCvEntities(res.cv_entities);
      }
    } catch (err) {
      setErrorMessage(err.message || "Lỗi khi phân tích lỗ hổng kỹ năng.");
    } finally {
      setIsAnalyzingGap(false);
    }
  };

  const handleRecommendOnly = async (newIndustry = industryFilter) => {
    if (!cvText || cvText.trim().length < 10) {
      setErrorMessage("Vui lòng nhập hoặc tải lên CV trước khi tìm việc.");
      return;
    }
    setErrorMessage("");
    setIsRecommending(true);
    try {
      const recRes = await fetchRecommendedJobs(
        cvText,
        5,
        newIndustry || null
      );
      setRecommendedJobs(recRes.jobs || []);
    } catch (err) {
      setErrorMessage(err.message || "Lỗi khi truy vấn gợi ý việc làm FAISS.");
    } finally {
      setIsRecommending(false);
    }
  };

  const handleSelectRecommendedJobForGap = async (job) => {
    if (!job.job_description) return;
    setJdText(job.job_description);
    setSelectedJobTitle(`${job.title} (${job.company})`);

    const sectionEl = document.getElementById("skill-gap-section");
    if (sectionEl) {
      sectionEl.scrollIntoView({ behavior: "smooth", block: "start" });
    }

    setIsAnalyzingGap(true);
    setErrorMessage("");
    try {
      const res = await analyzeSkillGap(cvText, job.job_description);
      setGapResult(res);
    } catch (err) {
      setErrorMessage(err.message || "Lỗi khi đối sánh với JD được chọn.");
    } finally {
      setIsAnalyzingGap(false);
    }
  };

  const activeSampleKey = uploadedFileInfo
    ? ""
    : Object.entries(SAMPLE_PROFILES).find(([, s]) => s.cvText === cvText)?.[0] || "";

  const formattedActiveCount =
    typeof activeJobsCount === "number"
      ? activeJobsCount.toLocaleString("vi-VN")
      : null;

  const industries = BASE_INDUSTRIES.map((item) =>
    item.value === "" && formattedActiveCount
      ? { ...item, label: `Tất cả 7 ngành (${formattedActiveCount} JD đang tuyển)` }
      : item
  );

  return (
    <div className="min-h-dvh flex flex-col bg-paper text-ink">
      <a href="#main-workbench" className="cc-skip">
        Chuyển tới nội dung chính
      </a>

      {/* Thanh tiêu đề tối giản */}
      <header className="sticky top-0 z-30 bg-plate border-b border-rule">
        <div className="cc-shell min-h-15 py-3 flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-baseline gap-3 min-w-0">
            <h1 className="text-ink">CareerCompass AI</h1>
            <p className="text-xs text-muted hidden sm:block">
              Đối sánh lỗ hổng kỹ năng và gợi ý việc làm đa ngành
            </p>
          </div>

          <div className="text-xs text-ink-2 font-medium">
            {formattedActiveCount ? (
              <>
                <span className="num text-accent">{formattedActiveCount}</span>
                &nbsp;JD đang tuyển
              </>
            ) : (
              "Kho JD 7 ngành đang tuyển"
            )}
          </div>
        </div>
      </header>

      {/* Không gian làm việc chính */}
      <main id="main-workbench" className="cc-shell flex-1 py-8 space-y-12">
        {errorMessage && (
          <div
            role="alert"
            className="px-4 py-3 bg-error-soft border-l-2 border-error text-error text-sm flex items-center justify-between gap-4"
          >
            <span>{errorMessage}</span>
            <button
              type="button"
              onClick={() => setErrorMessage("")}
              className="cc-btn cc-btn--ghost cc-btn--sm text-error"
            >
              Đóng
            </button>
          </div>
        )}

        {/* Khu vực 1: Bố cục 2 cột bất đối xứng (5/7) - CV bên trái, Đối sánh 1-vs-1 bên phải */}
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-8 lg:gap-10 items-start">
          <div className="lg:col-span-5 min-w-0">
            <UploadBox
              cvText={cvText}
              onCvTextChange={setCvText}
              onFileUpload={handleFileUpload}
              onSelectSample={handleSelectSample}
              cvEntities={cvEntities}
              uploadedFileInfo={uploadedFileInfo}
              isUploading={isUploading}
              activeSampleKey={activeSampleKey}
            />
          </div>

          <div className="lg:col-span-7 min-w-0">
            <SkillGapBoard
              jdText={jdText}
              selectedJobTitle={selectedJobTitle}
              onJdTextChange={(val) => {
                setJdText(val);
                setSelectedJobTitle("Văn bản JD tùy chỉnh");
              }}
              onRunGapAnalysis={handleRunGapOnly}
              gapResult={gapResult}
              isAnalyzingGap={isAnalyzingGap}
            />
          </div>
        </div>

        {/* Khu vực 2: Bảng danh mục Top 5 việc làm đề xuất từ FAISS */}
        <section
          aria-labelledby="jobs-section-heading"
          className="pt-6 border-t-2 border-ink"
        >
          <div className="flex flex-wrap items-center justify-between gap-4 pb-5">
            <div className="flex flex-wrap items-baseline gap-3">
              <h2 id="jobs-section-heading" className="text-ink">
                03. Việc làm phù hợp
              </h2>
              <span className="text-xs text-muted">
                {formattedActiveCount
                  ? `Top 5 đề xuất theo ngữ nghĩa từ ${formattedActiveCount} JD đang tuyển`
                  : "Top 5 đề xuất theo ngữ nghĩa từ kho JD đang tuyển"}
              </span>
            </div>

            <div className="flex flex-wrap items-center gap-2">
              <select
                value={industryFilter}
                onChange={(e) => {
                  const val = e.target.value;
                  setIndustryFilter(val);
                  handleRecommendOnly(val);
                }}
                aria-label="Lọc theo ngành nghề"
                className="cc-select"
              >
                {industries.map((ind) => (
                  <option key={ind.value} value={ind.value}>
                    {ind.label}
                  </option>
                ))}
              </select>

              <button
                type="button"
                onClick={() => handleRecommendOnly(industryFilter)}
                disabled={isRecommending}
                aria-busy={isRecommending}
                className="cc-btn cc-btn--quiet"
              >
                {isRecommending ? "Đang tìm…" : "Làm mới"}
              </button>
            </div>
          </div>

          {/* Đầu bảng cho màn hình desktop */}
          <div className="hidden lg:grid lg:grid-cols-[3rem_minmax(0,1fr)_8rem_8.5rem_11.5rem] gap-5 px-3 py-2 border-t border-b border-rule text-xs font-medium text-muted">
            <span>Hạng</span>
            <span>Vị trí và lý do phù hợp</span>
            <span>Ngành</span>
            <span className="text-right">Độ gần ngữ nghĩa</span>
            <span className="text-right">Thao tác</span>
          </div>

          {isRecommending ? (
            <div className="divide-y divide-rule border-b border-rule" aria-live="polite">
              {[1, 2, 3, 4, 5].map((n) => (
                <div key={n} className="py-4 px-3">
                  <div className="h-14 cc-skeleton" />
                </div>
              ))}
            </div>
          ) : recommendedJobs.length > 0 ? (
            <div>
              {recommendedJobs.map((job, idx) => (
                <JobCard
                  key={job.id || idx}
                  job={job}
                  rank={idx + 1}
                  onSelectForComparison={handleSelectRecommendedJobForGap}
                />
              ))}
            </div>
          ) : (
            <div className="py-8 border-b border-rule text-sm text-muted">
              Chưa có công việc đề xuất. Tải lên CV hoặc bấm “Làm mới” để tìm việc phù hợp.
            </div>
          )}
        </section>
      </main>

      <footer className="border-t border-rule bg-plate mt-10">
        <div className="cc-shell py-4 flex flex-wrap items-center justify-between gap-2 text-xs text-muted">
          <span>CareerCompass AI: Phân tích lỗ hổng kỹ năng và gợi ý việc làm</span>
          <span>FastAPI, XLM-RoBERTa NER, FAISS, ReactJS</span>
        </div>
      </footer>
    </div>
  );
}
