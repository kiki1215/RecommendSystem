import React, { useState, useEffect, useCallback } from "react";

const API_BASE_URL = "http://localhost:8000";

// Danh sách các preset User để kiểm thử nhanh cả User cũ (Personalized 2-Stage) và User mới (Cold-Start)
const PRESET_USERS = [
  {
    user_id: "U0001",
    label: "U0001 (Khách cũ • 18-24 • Thích Cay)",
    badge: "Thích Cay 🌶️",
    isNew: false,
  },
  {
    user_id: "U0010",
    label: "U0010 (Khách cũ • 35-44 • Thanh Đạm)",
    badge: "Thanh Đạm 🥗",
    isNew: false,
  },
  {
    user_id: "U0025",
    label: "U0025 (Khách cũ • 18-24 • Thích Béo)",
    badge: "Thích Béo 🧀",
    isNew: false,
  },
  {
    user_id: "U0008",
    label: "U0008 (Khách cũ • 25-34 • Thích Ngọt)",
    badge: "Thích Ngọt 🍯",
    isNew: false,
  },
  {
    user_id: "U9999",
    label: "U9999 (Khách mới • Test Cold-Start)",
    badge: "Cold-Start ❄️",
    isNew: true,
  },
  {
    user_id: "GUEST_2026",
    label: "GUEST_2026 (Khách vãng lai • Test Cold-Start)",
    badge: "Cold-Start ❄️",
    isNew: true,
  },
];

const TIME_SLOTS = [
  {
    value: "morning",
    label: "🌅 Buổi sáng (morning • 05h - 10h)",
    hint: "Ưu tiên: Phở, Bánh mì, Xôi",
  },
  {
    value: "lunch",
    label: "☀️ Buổi trưa (lunch • 11h - 15h)",
    hint: "Ưu tiên: Cơm, Bún",
  },
  {
    value: "evening",
    label: "🌆 Buổi tối (evening • 16h - 20h)",
    hint: "Ưu tiên: Lẩu, Nướng, Ăn vặt",
  },
  {
    value: "late_night",
    label: "🌙 Đêm khuya (late_night • 21h - 04h)",
    hint: "Ưu tiên: Đồ nướng, Ăn vặt đêm",
  },
];

const CATEGORY_METADATA = {
  pho: { name: "Phở", icon: "🍜", color: "#0284c7", bg: "#e0f2fe" },
  banh_mi: { name: "Bánh mì", icon: "🥖", color: "#d97706", bg: "#fef3c7" },
  xoi: { name: "Xôi", icon: "🍚", color: "#ca8a04", bg: "#fef9c3" },
  com: { name: "Cơm", icon: "🍛", color: "#16a34a", bg: "#dcfce7" },
  bun: { name: "Bún", icon: "🥣", color: "#0d9488", bg: "#ccfbf1" },
  lau: { name: "Lẩu", icon: "🍲", color: "#dc2626", bg: "#fee2e2" },
  nuong: { name: "Đồ nướng", icon: "🥩", color: "#ea580c", bg: "#ffedd5" },
  an_vat: { name: "Ăn vặt", icon: "🍟", color: "#9333ea", bg: "#f3e8ff" },
};

export default function FoodRecommender() {
  const [userId, setUserId] = useState("U0001");
  const [timeOfDay, setTimeOfDay] = useState("evening");
  const [topK, setTopK] = useState(10);

  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  const fetchRecommendations = useCallback(
    async (targetUserId, targetTime, targetTopK) => {
      const trimmedUser = (targetUserId || "").trim();
      if (!trimmedUser) {
        setError("Vui lòng nhập hoặc chọn một mã người dùng (user_id).");
        return;
      }

      setLoading(true);
      setError(null);

      try {
        const url = `${API_BASE_URL}/api/recommend/${encodeURIComponent(
          trimmedUser
        )}?time_of_day=${encodeURIComponent(targetTime)}&top_k=${targetTopK}`;

        const response = await fetch(url, {
          method: "GET",
          headers: {
            Accept: "application/json",
          },
        });

        if (!response.ok) {
          const errPayload = await response.json().catch(() => ({}));
          throw new Error(
            errPayload.detail ||
              `Lỗi HTTP ${response.status}: Không thể lấy dữ liệu gợi ý từ server.`
          );
        }

        const result = await response.json();
        setData(result);
      } catch (err) {
        setError(
          err.message ||
            "Không thể kết nối tới FastAPI Backend tại http://localhost:8000."
        );
      } finally {
        setLoading(false);
      }
    },
    []
  );

  // Tự động gọi API khi đổi timeOfDay hoặc topK
  useEffect(() => {
    fetchRecommendations(userId, timeOfDay, topK);
  }, [timeOfDay, topK, fetchRecommendations]);

  const handleFormSubmit = (e) => {
    e.preventDefault();
    fetchRecommendations(userId, timeOfDay, topK);
  };

  const handleSelectPresetUser = (presetId) => {
    setUserId(presetId);
    fetchRecommendations(presetId, timeOfDay, topK);
  };

  const formatPriceVND = (price) => {
    return new Intl.NumberFormat("vi-VN").format(price) + " ₫";
  };

  const renderSpicyLevel = (level) => {
    if (level <= 0) {
      return (
        <span style={styles.nonSpicyTag} title="Độ cay: 0/3">
          Không cay (0/3)
        </span>
      );
    }
    const chilies = "🌶️".repeat(level);
    const levelLabels = { 1: "Cay nhẹ", 2: "Cay vừa", 3: "Siêu cay" };
    return (
      <span style={styles.spicyTag} title={`Độ cay: ${level}/3`}>
        {chilies} {levelLabels[level] || `Cay ${level}`} ({level}/3)
      </span>
    );
  };

  const currentSlotObj =
    TIME_SLOTS.find((s) => s.value === timeOfDay) || TIME_SLOTS[2];

  return (
    <div style={styles.pageContainer}>
      <div style={styles.contentWrapper}>
        {/* HEADER */}
        <header style={styles.header}>
          <div>
            <span style={styles.systemBadge}>
              TensorFlow Recommenders • Two-Stage (Retrieval + DCN Ranking)
            </span>
            <h1 style={styles.title}>Hệ Thống Gợi Ý Đồ Ăn Cá Nhân Hóa</h1>
            <p style={styles.subtitle}>
              Giai đoạn 1 lọc nhanh Top-30 món bằng{" "}
              <strong>Two-Tower BruteForce</strong> → Giai đoạn 2 chấm điểm xác
              suất đặt món (CVR) bằng <strong>Deep &amp; Cross Network</strong>
            </p>
          </div>
        </header>

        {/* BẢNG ĐIỀU KHIỂN: CHỌN USER & KHUNG GIỜ */}
        <section style={styles.controlCard}>
          <form onSubmit={handleFormSubmit} style={styles.formRow}>
            {/* Ô nhập user_id */}
            <div style={styles.fieldGroup}>
              <label style={styles.label} htmlFor="user-id-input">
                Mã khách hàng (<code>user_id</code>)
              </label>
              <div style={styles.inputWithButton}>
                <input
                  id="user-id-input"
                  type="text"
                  value={userId}
                  onChange={(e) => setUserId(e.target.value)}
                  placeholder="Nhập mã user (VD: U0001 hoặc U9999)..."
                  style={styles.textInput}
                />
                <button
                  type="submit"
                  disabled={loading}
                  style={styles.primaryButton}
                >
                  {loading ? "Đang gợi ý..." : "Gợi ý ngay"}
                </button>
              </div>
            </div>

            {/* Dropdown chọn khung giờ time_of_day */}
            <div style={styles.fieldGroup}>
              <label style={styles.label} htmlFor="time-of-day-select">
                Khung giờ ăn uống (<code>time_of_day</code>)
              </label>
              <select
                id="time-of-day-select"
                value={timeOfDay}
                onChange={(e) => setTimeOfDay(e.target.value)}
                style={styles.selectInput}
              >
                {TIME_SLOTS.map((slot) => (
                  <option key={slot.value} value={slot.value}>
                    {slot.label}
                  </option>
                ))}
              </select>
              <span style={styles.fieldHint}>{currentSlotObj.hint}</span>
            </div>

            {/* Dropdown chọn số lượng kết quả Top-K */}
            <div style={{ ...styles.fieldGroup, maxWidth: "130px" }}>
              <label style={styles.label} htmlFor="top-k-select">
                Số món (<code>top_k</code>)
              </label>
              <select
                id="top-k-select"
                value={topK}
                onChange={(e) => setTopK(Number(e.target.value))}
                style={styles.selectInput}
              >
                <option value={6}>Top 6</option>
                <option value={10}>Top 10</option>
                <option value={15}>Top 15</option>
              </select>
            </div>
          </form>

          {/* NÚT TEST NHANH USER CŨ VS USER MỚI (COLD-START) */}
          <div style={styles.presetSection}>
            <div style={styles.presetHeader}>
              <span style={styles.presetLabel}>
                ⚡ Kiểm thử nhanh (User cũ vs. Khách mới Cold-Start):
              </span>
            </div>
            <div style={styles.presetButtonsWrap}>
              {PRESET_USERS.map((preset) => {
                const isActive = userId.trim() === preset.user_id;
                return (
                  <button
                    key={preset.user_id}
                    type="button"
                    onClick={() => handleSelectPresetUser(preset.user_id)}
                    style={{
                      ...styles.presetChip,
                      ...(isActive ? styles.presetChipActive : {}),
                      ...(preset.isNew && !isActive
                        ? styles.presetChipColdStart
                        : {}),
                    }}
                  >
                    <strong>{preset.user_id}</strong> • {preset.badge}
                  </button>
                );
              })}
            </div>
          </div>
        </section>

        {/* TRẠNG THÁI LỖI (ERROR STATE) */}
        {error && (
          <div style={styles.errorBanner} role="alert">
            <div style={styles.errorTitle}>⚠️ Không thể tải gợi ý món ăn</div>
            <div style={styles.errorText}>{error}</div>
            <div style={styles.errorHint}>
              Hãy chắc chắn bạn đã chạy FastAPI server:{" "}
              <code>uvicorn serving.app:app --reload --port 8000</code>
            </div>
          </div>
        )}

        {/* BANNER TRẠNG THÁI ENGINE (PERSONALIZED 2-STAGE vs COLD-START FALLBACK) */}
        {!error && data && (
          <div
            style={{
              ...styles.statusBanner,
              ...(data.is_cold_start
                ? styles.statusBannerColdStart
                : styles.statusBannerPersonalized),
            }}
          >
            <div>
              <div style={styles.statusTitle}>
                {data.is_cold_start
                  ? "❄️ Chế độ Cold-Start Fallback (Khách hàng mới)"
                  : "🎯 Chế độ Gợi ý Cá nhân hóa 2 Giai đoạn (TFRS Retrieval + DCN Ranking)"}
              </div>
              <div style={styles.statusDesc}>
                {data.is_cold_start ? (
                  <>
                    Mã người dùng <strong>{data.user_id}</strong> chưa có lịch
                    sử trong <code>users.csv</code>. Hệ thống tự động đề xuất
                    danh sách món ăn <strong>phổ biến nhất</strong> trong khung
                    giờ <strong>{data.time_of_day}</strong>.
                  </>
                ) : (
                  <>
                    Đang hiển thị Top-{data.recommendations.length} món có xác
                    suất đặt hàng (CVR) cao nhất cho khách hàng{" "}
                    <strong>{data.user_id}</strong> vào khung giờ{" "}
                    <strong>{data.time_of_day}</strong>.
                  </>
                )}
              </div>
            </div>
            <span style={styles.jsonFlagBadge}>
              is_cold_start: {String(data.is_cold_start)}
            </span>
          </div>
        )}

        {/* TRẠNG THÁI ĐANG TẢI (LOADING STATE) */}
        {loading && (
          <div style={styles.loadingContainer}>
            <div style={styles.spinner} />
            <p style={styles.loadingText}>
              Đang truy xuất Top-30 ứng viên và chấm điểm DCN Ranking cho{" "}
              <strong>{userId}</strong>...
            </p>
          </div>
        )}

        {/* DANH SÁCH THẺ MÓN ĂN GỢI Ý (FOOD CARDS GRID) */}
        {!loading && !error && data && data.recommendations && (
          <div style={styles.cardsGrid}>
            {data.recommendations.map((item, index) => {
              const catMeta = CATEGORY_METADATA[item.category] || {
                name: item.category,
                icon: "🍽️",
                color: "#475569",
                bg: "#f1f5f9",
              };
              const matchPercent = Math.min(
                100,
                Math.max(0, item.score * 100)
              ).toFixed(1);

              return (
                <article key={item.food_id} style={styles.foodCard}>
                  {/* Dòng trên cùng: Thứ hạng + Category Badge */}
                  <div style={styles.cardTopRow}>
                    <span style={styles.rankBadge}>#{index + 1}</span>
                    <span
                      style={{
                        ...styles.categoryBadge,
                        color: catMeta.color,
                        backgroundColor: catMeta.bg,
                      }}
                    >
                      {catMeta.icon} {catMeta.name}
                    </span>
                  </div>

                  {/* Tên món ăn & Mã món */}
                  <h3 style={styles.foodName}>{item.name}</h3>
                  <div style={styles.foodCode}>Mã món: {item.food_id}</div>

                  {/* Giá tiền & Độ cay */}
                  <div style={styles.metaRow}>
                    <span style={styles.priceText}>
                      {formatPriceVND(item.price)}
                    </span>
                    {renderSpicyLevel(item.spicy_level)}
                  </div>

                  {/* Thanh hiển thị Điểm phù hợp (%) */}
                  <div style={styles.scoreBox}>
                    <div style={styles.scoreHeader}>
                      <span style={styles.scoreLabel}>
                        {data.is_cold_start
                          ? "Độ phổ biến theo buổi"
                          : "Xác suất phù hợp (CVR)"}
                      </span>
                      <span style={styles.scoreValue}>{matchPercent}%</span>
                    </div>
                    <div style={styles.progressTrack}>
                      <div
                        style={{
                          ...styles.progressFill,
                          width: `${matchPercent}%`,
                          backgroundColor: data.is_cold_start
                            ? "#0284c7"
                            : "#16a34a",
                        }}
                      />
                    </div>
                  </div>
                </article>
              );
            })}
          </div>
        )}
      </div>
    </div>
  );
}

// Bộ CSS-in-JS độc lập, chạy ngay trên mọi dự án React (Vite / CRA / Next.js)
const styles = {
  pageContainer: {
    minHeight: "100vh",
    backgroundColor: "#f8fafc",
    color: "#0f172a",
    fontFamily:
      "-apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif",
    padding: "32px 16px",
  },
  contentWrapper: {
    maxWidth: "1160px",
    margin: "0 auto",
  },
  header: {
    marginBottom: "24px",
  },
  systemBadge: {
    display: "inline-block",
    backgroundColor: "#e0e7ff",
    color: "#3730a3",
    fontSize: "12px",
    fontWeight: 700,
    padding: "4px 10px",
    borderRadius: "999px",
    letterSpacing: "0.3px",
    marginBottom: "8px",
  },
  title: {
    fontSize: "28px",
    fontWeight: 800,
    margin: "0 0 8px 0",
    color: "#0f172a",
  },
  subtitle: {
    fontSize: "15px",
    color: "#475569",
    margin: 0,
    lineHeight: 1.5,
  },
  controlCard: {
    backgroundColor: "#ffffff",
    borderRadius: "14px",
    padding: "20px",
    boxShadow: "0 1px 3px rgba(15, 23, 42, 0.08)",
    border: "1px solid #e2e8f0",
    marginBottom: "20px",
  },
  formRow: {
    display: "flex",
    flexWrap: "wrap",
    gap: "16px",
    alignItems: "flex-start",
  },
  fieldGroup: {
    flex: "1 1 260px",
    display: "flex",
    flexDirection: "column",
    gap: "6px",
  },
  label: {
    fontSize: "13px",
    fontWeight: 600,
    color: "#334155",
  },
  inputWithButton: {
    display: "flex",
    gap: "8px",
  },
  textInput: {
    flex: 1,
    padding: "10px 12px",
    fontSize: "14px",
    borderRadius: "8px",
    border: "1px solid #cbd5e1",
    outline: "none",
  },
  selectInput: {
    padding: "10px 12px",
    fontSize: "14px",
    borderRadius: "8px",
    border: "1px solid #cbd5e1",
    backgroundColor: "#ffffff",
    cursor: "pointer",
  },
  fieldHint: {
    fontSize: "12px",
    color: "#64748b",
  },
  primaryButton: {
    backgroundColor: "#2563eb",
    color: "#ffffff",
    border: "none",
    borderRadius: "8px",
    padding: "10px 18px",
    fontSize: "14px",
    fontWeight: 600,
    cursor: "pointer",
    whiteSpace: "nowrap",
  },
  presetSection: {
    marginTop: "16px",
    paddingTop: "14px",
    borderTop: "1px dashed #e2e8f0",
  },
  presetHeader: {
    marginBottom: "10px",
  },
  presetLabel: {
    fontSize: "13px",
    fontWeight: 600,
    color: "#475569",
  },
  presetButtonsWrap: {
    display: "flex",
    flexWrap: "wrap",
    gap: "8px",
  },
  presetChip: {
    padding: "7px 12px",
    fontSize: "13px",
    borderRadius: "999px",
    border: "1px solid #cbd5e1",
    backgroundColor: "#f8fafc",
    color: "#334155",
    cursor: "pointer",
  },
  presetChipActive: {
    backgroundColor: "#1e293b",
    color: "#ffffff",
    borderColor: "#1e293b",
  },
  presetChipColdStart: {
    backgroundColor: "#f0f9ff",
    borderColor: "#7dd3fc",
    color: "#0369a1",
  },
  statusBanner: {
    display: "flex",
    justifyContent: "space-between",
    alignItems: "center",
    flexWrap: "wrap",
    gap: "12px",
    padding: "16px 20px",
    borderRadius: "12px",
    marginBottom: "22px",
  },
  statusBannerPersonalized: {
    backgroundColor: "#f0fdf4",
    border: "1px solid #86efac",
    color: "#14532d",
  },
  statusBannerColdStart: {
    backgroundColor: "#f0f9ff",
    border: "1px solid #7dd3fc",
    color: "#0c4a6e",
  },
  statusTitle: {
    fontSize: "15px",
    fontWeight: 700,
    marginBottom: "4px",
  },
  statusDesc: {
    fontSize: "13.5px",
    lineHeight: 1.4,
  },
  jsonFlagBadge: {
    fontFamily: "monospace",
    fontSize: "12.5px",
    fontWeight: 700,
    backgroundColor: "rgba(255, 255, 255, 0.85)",
    padding: "6px 10px",
    borderRadius: "6px",
    border: "1px solid rgba(0,0,0,0.1)",
  },
  errorBanner: {
    backgroundColor: "#fef2f2",
    border: "1px solid #fca5a5",
    color: "#991b1b",
    padding: "16px 20px",
    borderRadius: "12px",
    marginBottom: "20px",
  },
  errorTitle: {
    fontWeight: 700,
    fontSize: "15px",
    marginBottom: "4px",
  },
  errorText: {
    fontSize: "14px",
    marginBottom: "8px",
  },
  errorHint: {
    fontSize: "12.5px",
    color: "#7f1d1d",
  },
  loadingContainer: {
    textAlign: "center",
    padding: "48px 16px",
    backgroundColor: "#ffffff",
    borderRadius: "12px",
    border: "1px solid #e2e8f0",
  },
  spinner: {
    width: "36px",
    height: "36px",
    margin: "0 auto 12px auto",
    border: "4px solid #e2e8f0",
    borderTopColor: "#2563eb",
    borderRadius: "50%",
  },
  loadingText: {
    fontSize: "14px",
    color: "#475569",
    margin: 0,
  },
  cardsGrid: {
    display: "grid",
    gridTemplateColumns: "repeat(auto-fill, minmax(260px, 1fr))",
    gap: "16px",
  },
  foodCard: {
    backgroundColor: "#ffffff",
    borderRadius: "14px",
    padding: "18px",
    border: "1px solid #e2e8f0",
    boxShadow: "0 1px 2px rgba(15, 23, 42, 0.05)",
    display: "flex",
    flexDirection: "column",
    justifyContent: "space-between",
  },
  cardTopRow: {
    display: "flex",
    justifyContent: "space-between",
    alignItems: "center",
    marginBottom: "12px",
  },
  rankBadge: {
    backgroundColor: "#0f172a",
    color: "#ffffff",
    fontSize: "12px",
    fontWeight: 700,
    padding: "3px 9px",
    borderRadius: "6px",
  },
  categoryBadge: {
    fontSize: "12px",
    fontWeight: 700,
    padding: "4px 10px",
    borderRadius: "999px",
  },
  foodName: {
    fontSize: "17px",
    fontWeight: 700,
    color: "#0f172a",
    margin: "0 0 4px 0",
    lineHeight: 1.35,
  },
  foodCode: {
    fontSize: "12px",
    color: "#64748b",
    marginBottom: "14px",
  },
  metaRow: {
    display: "flex",
    justifyContent: "space-between",
    alignItems: "center",
    marginBottom: "14px",
    paddingBottom: "12px",
    borderBottom: "1px solid #f1f5f9",
  },
  priceText: {
    fontSize: "16px",
    fontWeight: 800,
    color: "#0f172a",
  },
  spicyTag: {
    fontSize: "12px",
    fontWeight: 600,
    color: "#b91c1c",
    backgroundColor: "#fef2f2",
    padding: "3px 8px",
    borderRadius: "6px",
  },
  nonSpicyTag: {
    fontSize: "12px",
    fontWeight: 500,
    color: "#475569",
    backgroundColor: "#f1f5f9",
    padding: "3px 8px",
    borderRadius: "6px",
  },
  scoreBox: {
    backgroundColor: "#f8fafc",
    padding: "10px 12px",
    borderRadius: "8px",
  },
  scoreHeader: {
    display: "flex",
    justifyContent: "space-between",
    alignItems: "center",
    marginBottom: "6px",
  },
  scoreLabel: {
    fontSize: "12px",
    color: "#475569",
    fontWeight: 600,
  },
  scoreValue: {
    fontSize: "14px",
    fontWeight: 800,
    color: "#0f172a",
  },
  progressTrack: {
    width: "100%",
    height: "7px",
    backgroundColor: "#e2e8f0",
    borderRadius: "999px",
    overflow: "hidden",
  },
  progressFill: {
    height: "100%",
    borderRadius: "999px",
    transition: "width 0.3s ease",
  },
};
