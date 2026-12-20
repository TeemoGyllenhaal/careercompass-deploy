import React from "react";

const CATEGORY_NAMES = {
  SKILL: "Kỹ năng",
  TOOL: "Công cụ",
  EXPERIENCE: "Kinh nghiệm",
  DEGREE: "Bằng cấp",
  CERTIFICATE: "Chứng chỉ",
};

export default function GaugeChart({
  percentage = 0,
  categoryScores = {},
  effectiveWeights = null,
  semanticSimilarity = null,
}) {
  const clamped = Math.max(0, Math.min(100, Number(percentage) || 0));
  const semVal =
    typeof semanticSimilarity === "number" && semanticSimilarity > 0
      ? Math.min(100, Math.max(0, semanticSimilarity))
      : null;

  const radius = 68;
  const strokeWidth = 10;
  const circumference = Math.PI * radius;
  const strokeDashoffset = circumference - (clamped / 100) * circumference;

  let strokeColor = "var(--color-accent)";
  let badgeClass = "bg-accent-soft text-accent";
  let statusLabel = "Phù hợp cao";

  if (clamped < 35) {
    strokeColor = "var(--color-error)";
    badgeClass = "bg-error-soft text-error";
    statusLabel = "Cần bổ sung";
  } else if (clamped < 50) {
    if (semVal !== null && semVal >= 50) {
      strokeColor = "var(--color-warning)";
      badgeClass = "bg-warning-soft text-warning";
      statusLabel = "Đúng hướng — cần bổ sung";
    } else {
      strokeColor = "var(--color-error)";
      badgeClass = "bg-error-soft text-error";
      statusLabel = "Cần bổ sung";
    }
  } else if (clamped < 70) {
    strokeColor = "var(--color-warning)";
    badgeClass = "bg-warning-soft text-warning";
    statusLabel = "Phù hợp khá";
  }

  return (
    <div className="grid grid-cols-1 sm:grid-cols-[minmax(0,12.5rem)_minmax(0,1fr)] gap-6 items-center py-5 border-t border-b border-rule">
      {/* Đồng hồ bán nguyệt đo độ khớp */}
      <div className="flex flex-col items-center justify-center">
        <div className="relative flex flex-col items-center">
          <svg
            width="172"
            height="98"
            viewBox="0 0 172 98"
            role="img"
            aria-label={`Độ khớp tổng thể ${clamped.toFixed(1)} phần trăm, mức ${statusLabel}`}
          >
            <path
              d="M 18 84 A 68 68 0 0 1 154 84"
              fill="none"
              stroke="var(--color-rule)"
              strokeWidth={strokeWidth}
              strokeLinecap="butt"
            />
            <path
              d="M 18 84 A 68 68 0 0 1 154 84"
              fill="none"
              stroke={strokeColor}
              strokeWidth={strokeWidth}
              strokeLinecap="butt"
              strokeDasharray={circumference}
              strokeDashoffset={strokeDashoffset}
              className="cc-gauge-arc"
            />
          </svg>

          <div className="-mt-9 text-center">
            <span className="num text-2xl text-ink leading-none block">
              {clamped.toFixed(1)}%
            </span>
          </div>
        </div>

        <span
          className={`mt-2.5 px-2.5 py-0.5 text-xs font-medium text-center ${badgeClass}`}
        >
          {statusLabel}
        </span>

        <p
          className="mt-1.5 text-xs text-muted text-center"
          title={
            semVal !== null
              ? `Tổng hợp 70% tiêu chí thực thể JD + 30% ngữ nghĩa (tương đồng ngữ nghĩa: ${semVal.toFixed(1)}%)`
              : "Điểm đáp ứng các tiêu chí thực thể yêu cầu trong JD"
          }
        >
          Độ đáp ứng yêu cầu JD
        </p>
      </div>

      {/* Điểm thành phần theo 5 nhóm */}
      <div className="min-w-0 space-y-2.5">
        <h3 className="text-sm font-medium text-ink mb-2">
          Điểm theo từng nhóm năng lực
        </h3>
        {Object.entries(CATEGORY_NAMES).map(([catKey, label]) => {
          const isNotRequired =
            effectiveWeights &&
            Object.prototype.hasOwnProperty.call(effectiveWeights, catKey) &&
            Number(effectiveWeights[catKey]) === 0;
          const val = Math.min(100, Math.max(0, Number(categoryScores?.[catKey] ?? 0)));

          return (
            <div
              key={catKey}
              className="grid grid-cols-[minmax(0,6.5rem)_minmax(0,1fr)_minmax(0,5.25rem)] items-center gap-3"
            >
              <span className="text-xs text-ink-2 truncate">{label}</span>
              <div className="h-1.5 w-full bg-paper-2 overflow-hidden">
                {!isNotRequired && (
                  <div
                    className="cc-bar-fill"
                    style={{ transform: `scaleX(${val / 100})` }}
                  />
                )}
              </div>
              {isNotRequired ? (
                <span className="text-xs text-muted text-right whitespace-nowrap">
                  Không yêu cầu
                </span>
              ) : (
                <span className="num text-xs text-ink text-right">
                  {val.toFixed(0)}%
                </span>
              )}
            </div>
          );
        })}
      </div>
    </div>
  );
}
