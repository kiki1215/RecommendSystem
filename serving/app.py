"""
FastAPI Backend (`serving/app.py`) triển khai hệ thống gợi ý đồ ăn 2 giai đoạn (Retrieval + Ranking DCN).

Tính năng chính:
1. Cấu hình `CORSMiddleware` cho phép gọi API từ React Frontend (`http://localhost:5173`, `http://localhost:3000`).
2. Sử dụng `lifespan` của FastAPI để nạp sẵn vào RAM khi khởi động server:
   - Mô hình Giai đoạn 1 (`saved_models/retrieval_index`) & Giai đoạn 2 (`saved_models/ranking_model`)
     thông qua `TwoStageRecommender`.
   - Bảng metadata người dùng (`data/users.csv`) và danh mục món ăn (`data/food_items.csv`).
   - Bảng xếp hạng các món ăn phổ biến nhất theo từng khung giờ (`time_of_day`) tính từ `data/interactions.csv`
     để phục vụ chiến lược Fallback cho khách hàng mới (Cold-Start User).
3. Endpoint `GET /api/recommend/{user_id}?time_of_day=evening&top_k=10`:
   - Nếu `user_id` đã có trong `users.csv`: Chạy luồng gợi ý cá nhân hóa 2 giai đoạn qua `TwoStageRecommender`
     (`is_cold_start = False`).
   - Nếu `user_id` là khách mới (không tồn tại trong `users.csv`): Tự động fallback trả về danh sách
     món ăn phổ biến nhất theo `time_of_day` hiện tại (`is_cold_start = True`).
"""

from __future__ import annotations

import os

# BẮT BUỘC đặt trước khi import tensorflow để đảm bảo tương thích Keras 2 cho TFRS trên TF 2.16+
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")

import csv
import sys
from collections import defaultdict
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.two_stage import TwoStageRecommender
from src.preprocessing.data_pipeline import TIME_OF_DAY_VOCAB, extract_time_of_day


# =====================================================================
# 1. PYDANTIC SCHEMAS CHO RESPONSE JSON SẠCH & CHUẨN HÓA
# =====================================================================
TimeOfDayType = Literal["morning", "lunch", "evening", "late_night"]


class FoodRecommendationItem(BaseModel):
    food_id: str = Field(..., description="Mã định danh món ăn (đã decode UTF-8 str)")
    name: str = Field(..., description="Tên món ăn")
    category: str = Field(..., description="Danh mục món ăn")
    price: int = Field(..., description="Giá tiền (VND)")
    spicy_level: int = Field(..., ge=0, le=3, description="Độ cay từ 0 đến 3")
    score: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Điểm xác suất phù hợp / đặt món (CVR hoặc Popularity Score)",
    )


class RecommendResponse(BaseModel):
    user_id: str = Field(..., description="Mã người dùng được gợi ý")
    time_of_day: TimeOfDayType = Field(..., description="Khung giờ gợi ý")
    is_cold_start: bool = Field(
        ...,
        description="True nếu user_id là khách mới chưa có trong hệ thống (Cold-Start Fallback)",
    )
    recommendations: List[FoodRecommendationItem] = Field(
        ..., description="Danh sách Top-K món ăn gợi ý"
    )


# =====================================================================
# 2. TRẠNG THÁI IN-MEMORY (LOAD 1 LẦN TRONG LIFESPAN)
# =====================================================================
class AppMemoryState:
    def __init__(self) -> None:
        self.users_map: Dict[str, Dict[str, str]] = {}
        self.food_catalog: Dict[str, Dict[str, Any]] = {}
        self.popular_by_time: Dict[str, List[Dict[str, Any]]] = {}
        self.recommender: Optional[TwoStageRecommender] = None


state = AppMemoryState()


def _load_users_map(users_csv: Path) -> Dict[str, Dict[str, str]]:
    """Nạp toàn bộ `users.csv` vào RAM dưới dạng Hash Map O(1)."""
    if not users_csv.exists():
        raise FileNotFoundError(f"Không tìm thấy file users.csv tại: {users_csv}")

    users_map: Dict[str, Dict[str, str]] = {}
    with open(users_csv, mode="r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            uid = str(row["user_id"]).strip()
            users_map[uid] = {
                "user_id": uid,
                "age_group": str(row["age_group"]).strip(),
                "preferred_taste": str(row["preferred_taste"]).strip(),
            }
    return users_map


def _load_food_catalog(food_csv: Path) -> Dict[str, Dict[str, Any]]:
    """Nạp toàn bộ `food_items.csv` vào RAM."""
    if not food_csv.exists():
        raise FileNotFoundError(f"Không tìm thấy file food_items.csv tại: {food_csv}")

    catalog: Dict[str, Dict[str, Any]] = {}
    with open(food_csv, mode="r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            fid = str(row["food_id"]).strip()
            catalog[fid] = {
                "food_id": fid,
                "name": str(row["name"]).strip(),
                "category": str(row["category"]).strip(),
                "price": int(float(row["price"])),
                "spicy_level": int(row["spicy_level"]),
                "tags": str(row["tags"]).strip(),
            }
    return catalog


def _build_popular_items_by_time_of_day(
    interactions_csv: Path,
    food_catalog: Dict[str, Dict[str, Any]],
) -> Dict[str, List[Dict[str, Any]]]:
    """
    Tính toán danh sách món ăn phổ biến nhất cho từng khung giờ (`morning`, `lunch`,
    `evening`, `late_night`) từ `interactions.csv` để phục vụ Cold-Start Fallback:
    - Trọng số sự kiện: `order = 3.0`, `add_to_cart = 1.5`, `view = 0.3`.
    - Chuẩn hóa điểm phổ biến về khoảng [0.55, 0.96] để hiển thị trực quan (% phù hợp) trên UI.
    """
    event_weights = {"order": 3.0, "add_to_cart": 1.5, "view": 0.3}
    raw_scores_by_slot: Dict[str, Dict[str, float]] = {
        slot: defaultdict(float) for slot in TIME_OF_DAY_VOCAB
    }

    if interactions_csv.exists():
        with open(interactions_csv, mode="r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                fid = str(row["food_id"]).strip()
                ev = str(row["event_type"]).strip()
                ts = int(row["timestamp"])
                slot = extract_time_of_day(ts)
                raw_scores_by_slot[slot][fid] += event_weights.get(ev, 0.2)

    popular_by_time: Dict[str, List[Dict[str, Any]]] = {}
    for slot in TIME_OF_DAY_VOCAB:
        slot_scores = raw_scores_by_slot[slot]
        max_score = max(slot_scores.values()) if slot_scores else 1.0
        min_score = min(slot_scores.values()) if slot_scores else 0.0
        denom = max(max_score - min_score, 1e-6)

        ranked_fids = sorted(
            food_catalog.keys(),
            key=lambda fid: slot_scores.get(fid, 0.0),
            reverse=True,
        )

        slot_items: List[Dict[str, Any]] = []
        for fid in ranked_fids:
            meta = food_catalog[fid]
            raw_val = slot_scores.get(fid, 0.0)
            # Quy đổi điểm phổ biến sang thang xác suất [0.50, 0.95]
            norm_score = 0.50 + 0.45 * ((raw_val - min_score) / denom)
            slot_items.append(
                {
                    "food_id": str(meta["food_id"]),
                    "name": str(meta["name"]),
                    "category": str(meta["category"]),
                    "price": int(meta["price"]),
                    "spicy_level": int(meta["spicy_level"]),
                    "score": round(float(norm_score), 4),
                }
            )
        popular_by_time[slot] = slot_items

    return popular_by_time


# =====================================================================
# 3. FASTAPI LIFESPAN & KHỞI TẠO APP
# =====================================================================
@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Lifespan Manager: Load toàn bộ metadata, bảng Popular Items theo `time_of_day`,
    cùng 2 mô hình `retrieval_index` và `ranking_model` vào RAM khi khởi động server.
    Nếu chưa có `saved_models/`, tự động kích hoạt huấn luyện để server luôn sẵn sàng.
    """
    data_dir = PROJECT_ROOT / "data"
    retrieval_dir = PROJECT_ROOT / "saved_models" / "retrieval_index"
    ranking_dir = PROJECT_ROOT / "saved_models" / "ranking_model"

    print("[LIFESPAN] Đang nạp metadata (users.csv, food_items.csv, interactions.csv) vào RAM...")
    state.users_map = _load_users_map(data_dir / "users.csv")
    state.food_catalog = _load_food_catalog(data_dir / "food_items.csv")
    state.popular_by_time = _build_popular_items_by_time_of_day(
        data_dir / "interactions.csv", state.food_catalog
    )

    if not retrieval_dir.exists():
        print("[LIFESPAN] Chưa tìm thấy `retrieval_index`, bắt đầu huấn luyện Giai đoạn 1...")
        from src.models.retrieval_model import train_and_evaluate_retrieval

        train_and_evaluate_retrieval(data_dir=data_dir, export_dir=retrieval_dir)

    if not ranking_dir.exists():
        print("[LIFESPAN] Chưa tìm thấy `ranking_model`, bắt đầu huấn luyện Giai đoạn 2...")
        from src.models.ranking_model import train_and_evaluate_ranking

        train_and_evaluate_ranking(data_dir=data_dir, export_dir=ranking_dir)

    print("[LIFESPAN] Đang nạp `TwoStageRecommender` (Retrieval Index + Ranking DCN) vào RAM...")
    state.recommender = TwoStageRecommender(
        retrieval_model_dir=retrieval_dir,
        ranking_model_dir=ranking_dir,
        food_items_csv=data_dir / "food_items.csv",
    )
    print(
        f"[LIFESPAN] Khởi động hoàn tất! Đã nạp {len(state.users_map)} users & "
        f"{len(state.food_catalog)} món ăn."
    )
    yield
    print("[LIFESPAN] Đang giải phóng tài nguyên FastAPI Server...")


app = FastAPI(
    title="Two-Stage Food Recommendation System API (TFRS)",
    description="Hệ thống gợi ý đồ ăn 2 giai đoạn (Two-Tower Retrieval + DCN Ranking) với TensorFlow Recommenders",
    version="1.0.0",
    lifespan=lifespan,
)

# Cấu hình CORSMiddleware cho phép gọi API từ React Frontend chạy local
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# =====================================================================
# 4. API ENDPOINTS
# =====================================================================
@app.get(
    "/api/recommend/{user_id}",
    response_model=RecommendResponse,
    summary="Gợi ý Top-K món ăn theo User và Khung giờ (Two-Stage + Cold-Start Fallback)",
)
def get_recommendations_for_user(
    user_id: str,
    time_of_day: TimeOfDayType = Query(
        default="evening",
        description="Khung giờ gợi ý: morning | lunch | evening | late_night",
    ),
    top_k: int = Query(
        default=10,
        ge=1,
        le=30,
        description="Số lượng món ăn gợi ý trả về (1 - 30)",
    ),
) -> RecommendResponse:
    """
    Endpoint gợi ý đồ ăn 2 giai đoạn:
    - **Existing User (`user_id` có trong `users.csv`)**:
      Chạy `TwoStageRecommender` (Retrieval Top-30 -> decode UTF-8 -> ghép metadata -> Ranking DCN Top-K)
      và trả về `"is_cold_start": false`.
    - **Cold-Start User (`user_id` mới chưa có trong `users.csv`)**:
      Tự động fallback trả về Top-K món ăn phổ biến nhất trong khung giờ `time_of_day`
      và gắn cờ `"is_cold_start": true`.
    """
    clean_user_id = str(user_id).strip()

    # 1. Kiểm tra Cold-Start: Nếu user_id không tồn tại trong users.csv
    if clean_user_id not in state.users_map:
        cold_start_items = state.popular_by_time.get(time_of_day, [])[:top_k]
        return RecommendResponse(
            user_id=clean_user_id,
            time_of_day=time_of_day,
            is_cold_start=True,
            recommendations=[FoodRecommendationItem(**item) for item in cold_start_items],
        )

    # 2. Nếu user_id đã tồn tại: Chạy luồng 2 giai đoạn qua TwoStageRecommender
    if state.recommender is None:
        raise HTTPException(
            status_code=503,
            detail="Mô hình gợi ý 2 giai đoạn chưa sẵn sàng trong bộ nhớ.",
        )

    user_profile = state.users_map[clean_user_id]
    ranked_results = state.recommender.recommend(
        user_id=str(user_profile["user_id"]),
        age_group=str(user_profile["age_group"]),
        preferred_taste=str(user_profile["preferred_taste"]),
        time_of_day=str(time_of_day),
        top_k=top_k,
        retrieval_k=30,
    )

    recommendations = [
        FoodRecommendationItem(
            food_id=str(item["food_id"]),
            name=str(item["name"]),
            category=str(item["category"]),
            price=int(item["price"]),
            spicy_level=int(item["spicy_level"]),
            score=round(float(item["score"]), 4),
        )
        for item in ranked_results
    ]

    return RecommendResponse(
        user_id=clean_user_id,
        time_of_day=time_of_day,
        is_cold_start=False,
        recommendations=recommendations,
    )


@app.get("/api/health", summary="Kiểm tra trạng thái Server & Models trong RAM")
def health_check() -> Dict[str, Any]:
    return {
        "status": "ok",
        "models_loaded": state.recommender is not None,
        "num_users_in_ram": len(state.users_map),
        "num_foods_in_ram": len(state.food_catalog),
        "supported_time_of_day": list(TIME_OF_DAY_VOCAB),
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("serving.app:app", host="0.0.0.0", port=8000, reload=False)
