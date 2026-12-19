import React from "react";
import GaugeChart from "./GaugeChart";

const CATEGORY_SHORT_LABELS = {
  SKILL: "Kỹ năng",
  TOOL: "Công cụ",
  DEGREE: "Bằng cấp",
  EXPERIENCE: "Kinh nghiệm",
  CERTIFICATE: "Chứng chỉ",
};

export default function SkillGapBoard({
  jdText,
  selectedJobTitle,
  onJdTextChange,
  onRunGapAnalysis,
  gapResult,
  isAnalyzingGap,
}) {
  const renderGroupedBadges = (byCategoryObj, flatList, variant) => {
    const isMatched = variant === "matched";
    const badgeStyle = isMatched
      ? "bg-accent-soft text-ink border-accent/30"
      : "bg-error-soft text-ink border-error/30";

    if (byCategoryObj && Object.keys(byCategoryObj).length > 0) {
      const nonEmptyCategories = Object.entries(byCategoryObj).filter(
        ([, arr]) => Array.isArray(arr) && arr.length > 0
      );

      if (nonEmptyCategories.length === 0) {
        return (
          <p className="text-sm text-muted py-3">
            {isMatched
              ? "Chưa có yêu cầu trùng khớp giữa CV và JD này."
              : "Hồ sơ đã đáp ứng các yêu cầu chính của JD này."}
          </p>
        );
      }

      return (
        <div className="space-y-3">
          {nonEmptyCategories.map(([catKey, items]) => (
            <div key={catKey} className="space-y-1.5">
              <p className="text-xs font-medium text-muted">
                {CATEGORY_SHORT_LABELS[catKey] || catKey} ({items.length})
              </p>
              <div className="flex flex-wrap gap-1.5">
                {items.map((item, idx) => {
                  const isOptionalBonus =
                    !isMatched && String(item).includes("không trừ điểm");
                  const itemClass = isOptionalBonus
                    ? "bg-warning-soft text-ink border-warning/35"
                    : badgeStyle;
                  return (
                    <span
                      key={idx}
                      className={`inline-block px-2.5 py-1 border text-xs font-medium ${itemClass}`}
                    >
                      {item}
                    </span>
                  );
                })}
              </div>
            </div>
          ))}
        </div>
      );
    }

    if (!flatList || flatList.length === 0) {
      return (
        <p className="text-sm text-muted py-3">
          Không có mục nào trong danh sách này.
        </p>
      );
    }

    return (
      <div className="flex flex-wrap gap-1.5">
        {flatList.map((skill, index) => (
          <span
            key={index}
            className={`px-2.5 py-1 border text-xs font-medium ${badgeStyle}`}
          >
            {skill}
          </span>
        ))}
      </div>
    );
  };

  return (
    <section
      id="skill-gap-section"
      aria-labelledby="gap-section-heading"
      className="cc-plate-pane flex flex-col gap-6 min-w-0"
    >
      <div className="flex flex-wrap items-center justify-between gap-3">
        <h2 id="gap-section-heading" className="text-ink">
          02. Đối sánh kỹ năng với JD
        </h2>

        <button
          type="button"
          onClick={onRunGapAnalysis}
          disabled={isAnalyzingGap}
          aria-busy={isAnalyzingGap}
          className="cc-btn"
        >
          {isAnalyzingGap ? "Đang phân tích…" : "Phân tích độ khớp"}
        </button>
      </div>

      {/* Ô nhập JD mục tiêu */}
      <div className="flex flex-col gap-1.5">
        <div className="flex flex-wrap items-baseline justify-between gap-2">
          <label htmlFor="jd-textarea" className="text-sm font-medium text-ink-2">
            Mô tả công việc (JD) mục tiêu
          </label>
          {selectedJobTitle && (
            <span className="text-xs text-accent font-medium truncate max-w-full">
              Đang chọn: {selectedJobTitle}
            </span>
          )}
        </div>
        <textarea
          id="jd-textarea"
          name="jd_text"
          rows={5}
          value={jdText}
          onChange={(e) => onJdTextChange(e.target.value)}
          placeholder="Dán nội dung JD hoặc bấm “Đối sánh” ở danh sách việc làm bên dưới…"
          className="cc-field p-3 resize-y min-h-28"
        />
      </div>

      {/* Trạng thái đang tải khi chưa có kết quả */}
      {isAnalyzingGap && !gapResult && (
        <div className="space-y-3 py-4 border-t border-rule" aria-live="polite">
          <div className="h-24 cc-skeleton" />
          <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
            <div className="h-36 cc-skeleton" />
            <div className="h-36 cc-skeleton" />
          </div>
        </div>
      )}

      {/* Kết quả: Đồng hồ độ khớp + 2 cột Đạt / Cần bổ sung */}
      {gapResult && (
        <div className="space-y-6">
          <GaugeChart
            percentage={gapResult.match_percentage}
            categoryScores={gapResult.category_scores}
            effectiveWeights={gapResult.effective_weights}
            semanticSimilarity={gapResult.semantic_similarity}
          />

          <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
            {/* Cột Đạt */}
            <div className="pt-4 border-t-2 border-accent min-w-0">
              <div className="flex items-baseline justify-between gap-2 mb-4">
                <h3 className="text-ink">Đã đạt</h3>
                <span className="num text-sm text-accent">
                  {gapResult.matched_skills?.length || 0}
                </span>
              </div>

              {renderGroupedBadges(
                gapResult.matched_by_category,
                gapResult.matched_skills,
                "matched"
              )}
            </div>

            {/* Cột Cần bổ sung */}
            <div className="pt-4 border-t-2 border-error min-w-0">
              <div className="flex items-baseline justify-between gap-2 mb-4">
                <h3 className="text-ink">Cần bổ sung</h3>
                <span className="num text-sm text-error">
                  {gapResult.missing_skills?.length || 0}
                </span>
              </div>

              {renderGroupedBadges(
                gapResult.missing_by_category,
                gapResult.missing_skills,
                "missing"
              )}
            </div>
          </div>

          {/* Năng lực nổi bật bổ sung ngoài JD */}
          {Array.isArray(gapResult.extra_strengths) &&
            gapResult.extra_strengths.length > 0 && (
              <div className="pt-4 border-t border-rule">
                <div className="flex items-baseline justify-between gap-2 mb-2.5">
                  <h3 className="text-sm font-medium text-ink">
                    Năng lực nổi bật bổ sung ngoài JD
                  </h3>
                  <span className="num text-xs text-muted">
                    {gapResult.extra_strengths.length}
                  </span>
                </div>
                <div className="flex flex-wrap gap-1.5">
                  {gapResult.extra_strengths.map((item, idx) => (
                    <span
                      key={idx}
                      className="px-2.5 py-1 text-xs bg-paper-2 text-ink-2 border border-rule"
                    >
                      {item}
                    </span>
                  ))}
                </div>
              </div>
            )}
        </div>
      )}

      {/* Trạng thái trống */}
      {!isAnalyzingGap && !gapResult && (
        <div className="py-6 border-t border-rule text-sm text-muted">
          Nhập nội dung CV và JD rồi bấm “Phân tích độ khớp” để xem mức độ phù hợp và danh sách kỹ năng cần bổ sung.
        </div>
      )}
    </section>
  );
}
