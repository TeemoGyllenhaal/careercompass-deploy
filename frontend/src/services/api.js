/**
 * Module: frontend/src/services/api.js
 * Dịch vụ gọi RESTful API kết nối với FastAPI Backend (http://localhost:8000/api/v1)
 */

const API_BASE_URL =
  import.meta.env.VITE_API_BASE_URL ||
  (import.meta.env.PROD ? "/api/v1" : "http://localhost:8000/api/v1");

/**
 * Các mẫu CV và JD đa ngành dựng sẵn giúp thử nghiệm nhanh 1 chạm khi demo đồ án
 */
export const SAMPLE_PROFILES = {
  accounting: {
    label: "Mẫu CV: Kế toán Tổng hợp",
    industry: "Accounting",
    cvText:
      "Họ tên: Nguyễn Thị Minh Anh — Ứng tuyển: Kế toán Tổng hợp / Chuyên viên Phân tích Tài chính.\n" +
      "Trình độ học vấn: Tốt nghiệp Cử nhân chuyên ngành Kế toán - Kiểm toán tại Đại học Kinh tế Quốc dân.\n" +
      "Kinh nghiệm làm việc: Có 3 năm kinh nghiệm ở vị trí Kế toán tổng hợp và Kế toán thuế tại doanh nghiệp thương mại.\n" +
      "Kỹ năng chuyên môn: Lập báo cáo tài chính, kê khai thuế GTGT/TNDN/TNCN, phân tích dòng tiền, đối chiếu công nợ, giao tiếp tốt.\n" +
      "Công cụ sử dụng: Thành thạo phần mềm MISA SME, Microsoft Excel, Microsoft Word.",
    jdText:
      "Vị trí tuyển dụng: Kế Toán Tổng Hợp (Thu nhập 16 - 22 triệu).\n" +
      "Yêu cầu học vấn: Tốt nghiệp Đại học chuyên ngành Kế toán, Kiểm toán hoặc Tài chính.\n" +
      "Kinh nghiệm: Tối thiểu 2 năm kinh nghiệm ở vị trí Kế toán tổng hợp.\n" +
      "Kỹ năng yêu cầu: Lập báo cáo tài chính, quyết toán thuế, kiểm soát nội bộ, nắm vững chuẩn mực kế toán Việt Nam VAS.\n" +
      "Công cụ: Sử dụng thành thạo phần mềm MISA SME, SAP ERP, MS Excel và Power BI.\n" +
      "Chứng chỉ ưu tiên: Có chứng chỉ Kế toán trưởng hoặc ACCA.",
  },
  it: {
    label: "Mẫu CV: Kỹ sư Backend Python",
    industry: "IT",
    cvText:
      "Họ tên: Trần Hoàng Nam — Vị trí: Python Backend Engineer / AI Engineer.\n" +
      "Học vấn: Tốt nghiệp Kỹ sư Công nghệ thông tin, Đại học Bách Khoa Hà Nội.\n" +
      "Kinh nghiệm: 3 năm kinh nghiệm phát triển hệ thống Backend và dịch vụ RESTful API.\n" +
      "Kỹ năng chuyên môn: Lập trình Python, JavaScript, thiết kế REST API, lập trình hướng đối tượng (OOP), Machine Learning.\n" +
      "Công cụ & Hạ tầng: FastAPI, Django, PostgreSQL, MongoDB, Docker, Git.\n" +
      "Chứng chỉ: IELTS 7.0.",
    jdText:
      "Tuyển dụng Senior Python Backend Engineer (AI-Augmented Development).\n" +
      "Yêu cầu: Tốt nghiệp Đại học chuyên ngành Công nghệ thông tin hoặc Khoa học máy tính.\n" +
      "Kinh nghiệm: Tối thiểu 2 năm kinh nghiệm làm việc với Python Backend.\n" +
      "Kỹ năng bắt buộc: Thành thạo Python, xây dựng REST API, lập trình hướng đối tượng (OOP), tối ưu cơ sở dữ liệu, CI/CD.\n" +
      "Công cụ: Sử dụng FastAPI hoặc Django, PostgreSQL, Redis, Docker, Kubernetes và AWS.\n" +
      "Chứng chỉ: Ưu tiên có chứng chỉ AWS Certified Developer hoặc IELTS 6.5+.",
  },
  marketing: {
    label: "Mẫu CV: Digital Marketing",
    industry: "Marketing",
    cvText:
      "Họ tên: Lê Thu Trang — Chuyên viên Digital Marketing & Performance.\n" +
      "Học vấn: Cử nhân Marketing, Đại học Thương mại.\n" +
      "Kinh nghiệm: 2 năm kinh nghiệm triển khai chiến dịch quảng cáo đa kênh.\n" +
      "Kỹ năng: Tối ưu hóa công cụ tìm kiếm (SEO), lập kế hoạch nội dung (Content Marketing), phân tích dữ liệu chiến dịch, làm việc nhóm.\n" +
      "Công cụ: Google Ads, Facebook Ads, Google Analytics, Canva.",
    jdText:
      "Tuyển dụng Senior Digital Marketing Executive.\n" +
      "Yêu cầu: Tốt nghiệp Đại học chuyên ngành Marketing, Truyền thông hoặc Quản trị kinh doanh.\n" +
      "Có ít nhất 2 năm kinh nghiệm ở vị trí Digital Marketing.\n" +
      "Kỹ năng: Thành thạo SEO, Content Marketing, Email Marketing, tối ưu tỷ lệ chuyển đổi (CRO) và quản lý ngân sách.\n" +
      "Công cụ: Sử dụng thành thạo Google Ads, Facebook Ads, TikTok Ads, Google Analytics 4 (GA4), Canva và Semrush.",
  },
};

/**
 * 0. API Kiểm tra trạng thái hệ thống & lấy số lượng JD đang mở trong FAISS
 */
export async function fetchSystemHealth() {
  const response = await fetch(`${API_BASE_URL}/health`);
  if (!response.ok) {
    return null;
  }
  return response.json();
}

/**
 * 1. API Upload file CV (.pdf, .png, .docx, .txt)
 */
export async function uploadCVFile(file) {
  const formData = new FormData();
  formData.append("file", file);

  const response = await fetch(`${API_BASE_URL}/cv/upload`, {
    method: "POST",
    body: formData,
  });

  if (!response.ok) {
    const errData = await response.json().catch(() => ({}));
    throw new Error(errData.detail || `Lỗi upload CV (HTTP ${response.status})`);
  }
  return response.json();
}

/**
 * 2. API Phân tích lỗ hổng kỹ năng 1-vs-1 (CV vs JD)
 */
export async function analyzeSkillGap(cvText, jdText) {
  const response = await fetch(`${API_BASE_URL}/analysis/skill-gap`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      cv_text: cvText,
      jd_text: jdText,
    }),
  });

  if (!response.ok) {
    const errData = await response.json().catch(() => ({}));
    throw new Error(errData.detail || `Lỗi phân tích Skill Gap (HTTP ${response.status})`);
  }
  return response.json();
}

/**
 * 3. API Gợi ý Top K việc làm từ FAISS (1-vs-N)
 */
export async function fetchRecommendedJobs(cvText, topK = 5, industry = null) {
  const payload = {
    cv_text: cvText,
    top_k: topK,
  };
  if (industry) {
    payload.industry = industry;
  }

  const response = await fetch(`${API_BASE_URL}/jobs/recommend`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });

  if (!response.ok) {
    const errData = await response.json().catch(() => ({}));
    throw new Error(errData.detail || `Lỗi gợi ý việc làm (HTTP ${response.status})`);
  }
  return response.json();
}

/**
 * 4. API Khám phá kho việc làm mới tuyển gần đây (phân trang, lọc ngành, tìm kiếm, loại trừ Top 5)
 */
export async function fetchRecentJobs({
  page = 1,
  pageSize = 10,
  industry = null,
  query = "",
  excludeIds = [],
} = {}) {
  const params = new URLSearchParams();
  params.set("page", String(page));
  params.set("page_size", String(pageSize));
  if (industry) {
    params.set("industry", industry);
  }
  if (query && query.trim()) {
    params.set("q", query.trim());
  }
  if (Array.isArray(excludeIds) && excludeIds.length > 0) {
    params.set("exclude_ids", excludeIds.filter(Boolean).join(","));
  }

  const response = await fetch(`${API_BASE_URL}/jobs/recent?${params.toString()}`);
  if (!response.ok) {
    const errData = await response.json().catch(() => ({}));
    throw new Error(
      errData.detail || `Lỗi tải danh sách việc làm mới tuyển (HTTP ${response.status})`
    );
  }
  return response.json();
}

