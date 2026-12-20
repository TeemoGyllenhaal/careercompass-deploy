import React, { useEffect, useRef, useState } from "react";

function formatUpdatedDate(isoValue) {
  if (!isoValue) return "—";
  const datePart = String(isoValue).slice(0, 10);
  const parts = datePart.split("-");
  if (parts.length === 3) {
    return `${parts[2]}/${parts[1]}/${parts[0]}`;
  }
  return datePart;
}

export default function JobCard({
  job,
  rank,
  mode = "recommended",
  onSelectForComparison,
}) {
  const [showFullModal, setShowFullModal] = useState(false);
  const triggerBtnRef = useRef(null);
  const closeBtnRef = useRef(null);
  const wasOpenRef = useRef(false);

  const isRecent = mode === "recent";
  const scoreValue = Number(job.match_score ?? 0);
  const formattedDate = formatUpdatedDate(job.last_seen_at);
  const rankCode = String(rank).padStart(2, "0");

  useEffect(() => {
    if (showFullModal) {
      wasOpenRef.current = true;
      closeBtnRef.current?.focus();
      const handleKeyDown = (e) => {
        if (e.key === "Escape") {
          setShowFullModal(false);
        }
      };
      window.addEventListener("keydown", handleKeyDown);
      return () => window.removeEventListener("keydown", handleKeyDown);
    }
    if (wasOpenRef.current) {
      wasOpenRef.current = false;
      triggerBtnRef.current?.focus();
    }
    return undefined;
  }, [showFullModal]);

  return (
    <>
      <article className="cc-spec-row grid grid-cols-1 lg:grid-cols-[3rem_minmax(0,1fr)_8rem_8.5rem_11.5rem] items-start lg:items-center gap-3 lg:gap-5 py-4 px-3 border-b border-rule">
        {/* Hạng (kèm ngành & độ gần ngữ nghĩa trên mobile/tablet) */}
        <div className="flex items-center justify-between gap-3 lg:block">
          <div className="flex items-center gap-2.5">
            <span className="num text-sm text-muted">#{rankCode}</span>
            <span className="text-xs font-medium text-ink-2 lg:hidden">
              {job.industry}
            </span>
          </div>
          {isRecent ? (
            <span className="text-xs text-muted lg:hidden">
              Cập nhật:{" "}
              <span className="num text-ink-2">{formattedDate}</span>
            </span>
          ) : (
            <span className="text-xs text-muted lg:hidden">
              Ngữ nghĩa:{" "}
              <span className="num text-sm text-accent">
                {scoreValue.toFixed(1)}%
              </span>
            </span>
          )}
        </div>

        {/* Vị trí, công ty, lý do phù hợp */}
        <div className="min-w-0 space-y-1">
          <h3 className="text-ink leading-snug">{job.title}</h3>
          <p className="text-xs text-ink-2 font-medium flex flex-wrap items-center gap-x-2 gap-y-0.5">
            <span>{job.company}</span>
            {isRecent && job.source_portal && (
              <span className="text-muted font-normal">· {job.source_portal}</span>
            )}
          </p>
          {!isRecent && job.fit_reason && (
            <p className="text-xs text-muted leading-relaxed max-w-[65ch]">
              {job.fit_reason}
            </p>
          )}
          {Array.isArray(job.skills) && job.skills.length > 0 && (
            <div className="flex flex-wrap gap-1.5 pt-1">
              {job.skills.slice(0, 5).map((sk, idx) => (
                <span
                  key={idx}
                  className="px-2 py-0.5 text-xs bg-paper-2 text-ink-2"
                >
                  {sk}
                </span>
              ))}
            </div>
          )}
        </div>

        {/* Ngành nghề (desktop) */}
        <div className="hidden lg:block text-xs font-medium text-ink-2">
          {job.industry}
        </div>

        {/* Độ gần ngữ nghĩa hoặc Ngày cập nhật (desktop) */}
        {isRecent ? (
          <div
            className="hidden lg:block text-right"
            title={
              job.source_portal
                ? `Ghi nhận từ ${job.source_portal} ngày ${formattedDate}`
                : `Cập nhật ngày ${formattedDate}`
            }
          >
            <span className="num text-xs text-ink-2">{formattedDate}</span>
          </div>
        ) : (
          <div
            className="hidden lg:block text-right"
            title="Độ tương đồng ngữ nghĩa giữa CV và JD từ FAISS; bấm 'Đối sánh' để chấm điểm đáp ứng chi tiết từng kỹ năng"
          >
            <span className="num text-base text-accent">
              {scoreValue.toFixed(1)}%
            </span>
          </div>
        )}

        {/* Thao tác */}
        <div className="flex items-center lg:justify-end gap-2 pt-1 lg:pt-0">
          <button
            type="button"
            onClick={() => onSelectForComparison(job)}
            className="cc-btn cc-btn--quiet cc-btn--sm"
          >
            Đối sánh
          </button>

          <button
            ref={triggerBtnRef}
            type="button"
            onClick={() => setShowFullModal(true)}
            className="cc-btn cc-btn--ghost cc-btn--sm"
          >
            Chi tiết
          </button>
        </div>
      </article>

      {/* Hộp thoại xem chi tiết toàn bộ JD */}
      {showFullModal && (
        <div
          role="dialog"
          aria-modal="true"
          aria-labelledby={`job-modal-title-${rank}`}
          className="cc-modal-backdrop"
          onClick={() => setShowFullModal(false)}
        >
          <div
            className="cc-modal-panel"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="p-5 border-b border-rule flex items-start justify-between gap-4">
              <div className="min-w-0 space-y-1">
                <div className="flex flex-wrap items-center gap-3 text-xs">
                  <span className="font-medium text-ink-2">{job.industry}</span>
                  {isRecent ? (
                    <>
                      <span className="text-muted">
                        Cập nhật <span className="num text-ink-2">{formattedDate}</span>
                      </span>
                      {job.source_portal && (
                        <span className="text-muted">Nguồn: {job.source_portal}</span>
                      )}
                    </>
                  ) : (
                    <span className="text-ink-2">
                      Độ gần ngữ nghĩa{" "}
                      <span className="num text-accent">
                        {scoreValue.toFixed(1)}%
                      </span>
                    </span>
                  )}
                </div>
                <h3 id={`job-modal-title-${rank}`} className="text-lg text-ink">
                  {job.title}
                </h3>
                <p className="text-xs text-muted">{job.company}</p>
              </div>

              <button
                ref={closeBtnRef}
                type="button"
                onClick={() => setShowFullModal(false)}
                className="cc-btn cc-btn--quiet cc-btn--sm shrink-0"
              >
                Đóng
              </button>
            </div>

            <div className="p-5 overflow-y-auto">
              <div className="max-w-[65ch] text-sm text-ink-2 leading-relaxed whitespace-pre-line">
                {job.job_description || "Chưa có mô tả chi tiết cho công việc này."}
              </div>
            </div>

            <div className="p-4 border-t border-rule bg-paper flex flex-wrap items-center justify-between gap-3">
              {job.job_url ? (
                <a
                  href={job.job_url}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="cc-link text-xs font-medium"
                >
                  Mở tin tuyển dụng gốc
                </a>
              ) : (
                <span />
              )}

              <button
                type="button"
                onClick={() => {
                  setShowFullModal(false);
                  onSelectForComparison(job);
                }}
                className="cc-btn cc-btn--sm"
              >
                Đối sánh JD này
              </button>
            </div>
          </div>
        </div>
      )}
    </>
  );
}
