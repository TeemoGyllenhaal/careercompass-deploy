import React, { useRef, useState } from "react";
import { SAMPLE_PROFILES } from "../services/api";

const CATEGORY_LABELS = {
  SKILL: "Kỹ năng",
  TOOL: "Công cụ",
  DEGREE: "Học vấn",
  EXPERIENCE: "Kinh nghiệm",
  CERTIFICATE: "Chứng chỉ",
};

const SHORT_SAMPLE_LABELS = {
  accounting: "Kế toán",
  it: "IT Backend",
  marketing: "Marketing",
};

export default function UploadBox({
  cvText,
  onCvTextChange,
  onFileUpload,
  onSelectSample,
  cvEntities,
  uploadedFileInfo,
  isUploading,
  activeSampleKey = "",
}) {
  const fileInputRef = useRef(null);
  const [isDragging, setIsDragging] = useState(false);

  const handleDragOver = (e) => {
    e.preventDefault();
    e.stopPropagation();
    setIsDragging(true);
  };

  const handleDragLeave = (e) => {
    e.preventDefault();
    e.stopPropagation();
    setIsDragging(false);
  };

  const handleDrop = (e) => {
    e.preventDefault();
    e.stopPropagation();
    setIsDragging(false);
    const droppedFile = e.dataTransfer?.files?.[0];
    if (droppedFile) {
      onFileUpload(droppedFile);
    }
  };

  const handleFileChange = (e) => {
    const selectedFile = e.target.files?.[0];
    if (selectedFile) {
      onFileUpload(selectedFile);
    }
  };

  const wordCount = cvText ? cvText.trim().split(/\s+/).filter(Boolean).length : 0;

  return (
    <section
      aria-labelledby="cv-section-heading"
      className="flex flex-col gap-6 pt-6 border-t-2 border-ink min-w-0"
    >
      <div className="flex flex-wrap items-center justify-between gap-3">
        <h2 id="cv-section-heading" className="text-ink">
          01. Hồ sơ ứng viên (CV)
        </h2>

        <div className="cc-seg" role="group" aria-label="Chọn hồ sơ mẫu">
          {Object.entries(SAMPLE_PROFILES).map(([key, sample]) => (
            <button
              key={key}
              type="button"
              aria-pressed={activeSampleKey === key}
              onClick={() => onSelectSample(sample)}
              className="cc-seg__btn"
            >
              {SHORT_SAMPLE_LABELS[key] || sample.label}
            </button>
          ))}
        </div>
      </div>

      {/* Khu vực tải file gọn gàng */}
      <div className="flex flex-col gap-2">
        <div
          role="button"
          tabIndex={0}
          aria-busy={isUploading}
          aria-disabled={isUploading}
          onDragOver={handleDragOver}
          onDragLeave={handleDragLeave}
          onDrop={handleDrop}
          onClick={() => !isUploading && fileInputRef.current?.click()}
          onKeyDown={(e) => {
            if ((e.key === "Enter" || e.key === " ") && !isUploading) {
              e.preventDefault();
              fileInputRef.current?.click();
            }
          }}
          className={`cc-dropzone ${isDragging ? "cc-dropzone--drag" : ""}`}
        >
          <input
            ref={fileInputRef}
            type="file"
            accept=".pdf,.png,.jpg,.jpeg,.webp,.docx,.txt"
            onChange={handleFileChange}
            className="hidden"
          />

          {isUploading ? (
            <div className="flex items-center gap-3">
              <span className="cc-spinner keep-motion" aria-hidden="true" />
              <span className="text-sm font-medium text-accent">
                Đang đọc nội dung và bóc tách thực thể…
              </span>
            </div>
          ) : (
            <>
              <div className="min-w-0">
                <p className="text-sm font-medium text-ink">
                  Tải file CV hoặc kéo thả vào đây
                </p>
                <p className="text-xs text-muted mt-0.5">
                  Hỗ trợ PDF, PNG, JPG, DOCX và TXT
                </p>
              </div>
              <span className="text-sm font-medium text-accent shrink-0">
                Chọn file
              </span>
            </>
          )}
        </div>

        {uploadedFileInfo && (
          <div className="flex items-center justify-between gap-2 px-3 py-2 bg-accent-soft text-xs text-ink">
            <span className="truncate font-medium">
              File: {uploadedFileInfo.file_name} ({uploadedFileInfo.extraction_method})
            </span>
            <span className="shrink-0 text-ink-2">
              <span className="num text-accent">{uploadedFileInfo.page_count}</span>
              &nbsp;trang
            </span>
          </div>
        )}
      </div>

      {/* Nội dung CV */}
      <div className="flex flex-col gap-1.5">
        <div className="flex items-center justify-between gap-2">
          <label htmlFor="cv-textarea" className="text-sm font-medium text-ink-2">
            Nội dung CV (có thể chỉnh sửa)
          </label>
          <span className="text-xs text-muted">
            <span className="num">{wordCount}</span>&nbsp;từ
          </span>
        </div>
        <textarea
          id="cv-textarea"
          name="cv_text"
          rows={7}
          value={cvText}
          onChange={(e) => onCvTextChange(e.target.value)}
          placeholder="Dán nội dung CV hoặc tải file lên ở khung phía trên…"
          className="cc-field p-3 resize-y min-h-36"
        />
      </div>

      {/* Chỉ mục 5 nhóm thực thể trích xuất từ CV dạng dòng kẻ mảnh */}
      {cvEntities && (
        <div className="pt-4 border-t border-rule">
          <div className="flex items-center justify-between gap-2 mb-3">
            <h3 className="text-sm font-medium text-ink">
              Thực thể nhận diện từ CV
            </h3>
            <span className="text-xs text-muted">5 nhóm năng lực</span>
          </div>

          <dl className="divide-y divide-rule border-t border-b border-rule">
            {Object.entries(CATEGORY_LABELS).map(([catKey, catName]) => {
              const items = cvEntities[catKey] || [];
              return (
                <div
                  key={catKey}
                  className="grid grid-cols-[minmax(0,7rem)_minmax(0,1fr)] items-baseline gap-3 py-2.5"
                >
                  <dt className="flex items-baseline justify-between gap-2 text-xs font-medium text-ink-2">
                    <span>{catName}</span>
                    <span className="num text-muted">{items.length}</span>
                  </dt>
                  <dd className="m-0 min-w-0">
                    {items.length > 0 ? (
                      <div className="flex flex-wrap gap-1.5">
                        {items.map((item, idx) => (
                          <span
                            key={idx}
                            className="px-2 py-0.5 text-xs bg-plate border border-rule text-ink"
                          >
                            {item}
                          </span>
                        ))}
                      </div>
                    ) : (
                      <span className="text-xs text-muted">Chưa có</span>
                    )}
                  </dd>
                </div>
              );
            })}
          </dl>
        </div>
      )}
    </section>
  );
}
