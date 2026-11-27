"""
Bộ gợi ý 2 giai đoạn hợp nhất (`src/models/two_stage.py`):
Kết hợp mô hình Giai đoạn 1 (`saved_models/retrieval_index`) và Giai đoạn 2 (`saved_models/ranking_model`).

Luồng xử lý chuẩn Production của `TwoStageRecommender`:
1. Nhận đầu vào là thông tin người dùng (`user_id`, `age_group`, `preferred_taste`) và `time_of_day`.
2. Giai đoạn 1 (Retrieval):
   - Gọi `retrieval_index` lấy Top-30 `food_id` ứng viên tiềm năng nhất.
   - Decode từng `food_id` từ kiểu `bytes` sang `str` (UTF-8).
3. Enrich Metadata:
   - Tra cứu và ghép đầy đủ metadata của 30 món ăn (`name`, `category`, `price`, `spicy_level`, `tags`)
     từ danh mục món ăn (`data/food_items.csv`).
4. Giai đoạn 2 (Ranking DCN):
   - Đóng gói 30 cặp (User + Context + Food) thành 1 batch Tensor duy nhất (Vectorized Batch Inference).
   - Đưa vào `ranking_model` để dự đoán xác suất đặt món `score = P(order = 1 | user, context, food)`.
   - Sắp xếp giảm dần theo `score` và trả về Top-K món ăn tốt nhất kèm điểm `score`.
"""

from __future__ import annotations

import os

# BẮT BUỘC đặt trước khi import tensorflow để đảm bảo tương thích Keras 2 cho TFRS trên TF 2.16+
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")

import csv
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import tensorflow as tf

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


class TwoStageRecommender:
    """
    Hệ thống gợi ý đồ ăn 2 giai đoạn (Retrieval Top-30 -> Ranking Top-K)
    tải trực tiếp từ 2 thư mục `saved_models/retrieval_index` và `saved_models/ranking_model`.
    """

    def __init__(
        self,
        retrieval_model_dir: Path | str = PROJECT_ROOT / "saved_models" / "retrieval_index",
        ranking_model_dir: Path | str = PROJECT_ROOT / "saved_models" / "ranking_model",
        food_items_csv: Path | str = PROJECT_ROOT / "data" / "food_items.csv",
        retrieval_model: Optional[Any] = None,
        ranking_model: Optional[Any] = None,
    ) -> None:
        self.retrieval_model_dir = Path(retrieval_model_dir)
        self.ranking_model_dir = Path(ranking_model_dir)
        self.food_items_csv = Path(food_items_csv)

        # 1. Load danh mục metadata món ăn vào bộ nhớ (In-memory Hash Map O(1) lookup)
        self.food_catalog: Dict[str, Dict[str, Any]] = self._load_food_catalog(
            self.food_items_csv
        )

        # 2. Load hoặc nhận trực tiếp 2 mô hình SavedModel
        if retrieval_model is not None:
            self.retrieval_index = retrieval_model
        else:
            if not self.retrieval_model_dir.exists():
                raise FileNotFoundError(
                    f"Không tìm thấy Retrieval SavedModel tại: {self.retrieval_model_dir}. "
                    "Hãy chạy huấn luyện Retrieval trước."
                )
            self.retrieval_index = tf.saved_model.load(str(self.retrieval_model_dir))

        if ranking_model is not None:
            self.ranking_model = ranking_model
        else:
            if not self.ranking_model_dir.exists():
                raise FileNotFoundError(
                    f"Không tìm thấy Ranking SavedModel tại: {self.ranking_model_dir}. "
                    "Hãy chạy huấn luyện Ranking trước."
                )
            self.ranking_model = tf.saved_model.load(str(self.ranking_model_dir))

    @staticmethod
    def _load_food_catalog(csv_path: Path) -> Dict[str, Dict[str, Any]]:
        if not csv_path.exists():
            raise FileNotFoundError(f"Không tìm thấy file danh mục món ăn: {csv_path}")

        catalog: Dict[str, Dict[str, Any]] = {}
        with open(csv_path, mode="r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                fid = str(row["food_id"])
                catalog[fid] = {
                    "food_id": fid,
                    "name": str(row["name"]),
                    "category": str(row["category"]),
                    "price": float(row["price"]),
                    "spicy_level": int(row["spicy_level"]),
                    "tags": str(row["tags"]),
                }
        return catalog

    def recommend(
        self,
        user_id: str,
        age_group: str,
        preferred_taste: str,
        time_of_day: str,
        top_k: int = 10,
        retrieval_k: int = 30,
    ) -> List[Dict[str, Any]]:
        """
        Thực thi luồng gợi ý 2 giai đoạn:
        1. Retrieval: Lấy Top-30 `food_id` từ `retrieval_index` và decode bytes -> str (UTF-8).
        2. Metadata Lookup: Tra cứu đầy đủ `name`, `category`, `price`, `spicy_level`, `tags`.
        3. Ranking: Đưa batch 30 cặp (User + Context + Food) vào `ranking_model` chấm điểm xác suất
           đặt món (`score`), sắp xếp giảm dần theo `score` và trả về Top-K món ăn tốt nhất.
        """
        # -----------------------------------------------------------------
        # GIAI ĐOẠN 1: RETRIEVAL (LỌC NHANH TOP-30 ỨNG VIÊN)
        # -----------------------------------------------------------------
        query_input = {
            "user_id": tf.constant([str(user_id)], dtype=tf.string),
            "age_group": tf.constant([str(age_group)], dtype=tf.string),
            "preferred_taste": tf.constant([str(preferred_taste)], dtype=tf.string),
            "time_of_day": tf.constant([str(time_of_day)], dtype=tf.string),
        }

        retrieval_scores_tensor, candidate_ids_tensor = self.retrieval_index(
            query_input
        )
        raw_ids = candidate_ids_tensor[0][:retrieval_k].numpy()
        ret_scores = retrieval_scores_tensor[0][:retrieval_k].numpy()

        # Decode food_id từ bytes sang str (UTF-8) và ghép metadata của 30 món ăn
        candidates_metadata: List[Dict[str, Any]] = []
        for rank_idx, (raw_fid, ret_score) in enumerate(
            zip(raw_ids, ret_scores), start=1
        ):
            decoded_fid = (
                raw_fid.decode("utf-8")
                if isinstance(raw_fid, (bytes, np.bytes_))
                else str(raw_fid)
            )
            food_meta = self.food_catalog.get(decoded_fid)
            if food_meta is None:
                continue

            item_entry = dict(food_meta)
            item_entry["retrieval_rank"] = rank_idx
            item_entry["retrieval_score"] = float(ret_score)
            candidates_metadata.append(item_entry)

        if not candidates_metadata:
            return []

        num_candidates = len(candidates_metadata)

        # -----------------------------------------------------------------
        # GIAI ĐOẠN 2: RANKING (CHẤM ĐIỂM XÁC SUẤT ĐẶT MÓN CHO 30 ỨNG VIÊN)
        # -----------------------------------------------------------------
        # Tạo batch Tensor kích thước [num_candidates] (30 cặp User + Context + Food)
        ranking_batch_input = {
            "user_id": tf.constant([str(user_id)] * num_candidates, dtype=tf.string),
            "age_group": tf.constant(
                [str(age_group)] * num_candidates, dtype=tf.string
            ),
            "preferred_taste": tf.constant(
                [str(preferred_taste)] * num_candidates, dtype=tf.string
            ),
            "time_of_day": tf.constant(
                [str(time_of_day)] * num_candidates, dtype=tf.string
            ),
            "food_id": tf.constant(
                [item["food_id"] for item in candidates_metadata], dtype=tf.string
            ),
            "name": tf.constant(
                [item["name"] for item in candidates_metadata], dtype=tf.string
            ),
            "category": tf.constant(
                [item["category"] for item in candidates_metadata], dtype=tf.string
            ),
            "price": tf.constant(
                [float(item["price"]) for item in candidates_metadata],
                dtype=tf.float32,
            ),
            "spicy_level": tf.constant(
                [int(item["spicy_level"]) for item in candidates_metadata],
                dtype=tf.int64,
            ),
            "tags": tf.constant(
                [item["tags"] for item in candidates_metadata], dtype=tf.string
            ),
        }

        # Chấm điểm xác suất CVR qua Ranking DCN Model
        pred_probs_tensor = self.ranking_model(ranking_batch_input)
        pred_probs = tf.reshape(pred_probs_tensor, (-1,)).numpy()

        for item, prob in zip(candidates_metadata, pred_probs):
            item["score"] = float(prob)

        # Sắp xếp giảm dần theo điểm xác suất đặt món `score` của mô hình Ranking
        ranked_items = sorted(
            candidates_metadata, key=lambda x: x["score"], reverse=True
        )[:top_k]

        for final_rank, item in enumerate(ranked_items, start=1):
            item["final_rank"] = final_rank
            item["price"] = int(item["price"])

        return ranked_items

    def print_recommendations(
        self,
        user_id: str,
        age_group: str,
        preferred_taste: str,
        time_of_day: str,
        top_k: int = 10,
        retrieval_k: int = 30,
    ) -> List[Dict[str, Any]]:
        """In bảng kết quả gợi ý 2 giai đoạn (so sánh thứ hạng Retrieval vs điểm Ranking CVR)."""
        results = self.recommend(
            user_id=user_id,
            age_group=age_group,
            preferred_taste=preferred_taste,
            time_of_day=time_of_day,
            top_k=top_k,
            retrieval_k=retrieval_k,
        )

        print("\n" + "=" * 102)
        print(
            f"GỢI Ý 2 GIAI ĐOẠNH (RETRIEVAL TOP-{retrieval_k} -> RANKING DCN TOP-{top_k}) | "
            f"User: {user_id} ({age_group}, thích: {preferred_taste}) | Khung giờ: {time_of_day}"
        )
        print("=" * 102)
        print(
            f"{'Hạng':<5} | {'Mã món':<7} | {'Tên món ăn':<34} | "
            f"{'Danh mục':<9} | {'Cay':<3} | {'Giá (VND)':<10} | "
            f"{'Hạng GĐ1':<8} | {'Điểm CVR (Score)':<16}"
        )
        print("-" * 102)

        for item in results:
            print(
                f"#{item['final_rank']:<4} | {item['food_id']:<7} | {item['name']:<34} | "
                f"{item['category']:<9} | {item['spicy_level']:<3} | {item['price']:>9,}đ | "
                f"#{item['retrieval_rank']:<7} | {item['score']:.4f} ({item['score'] * 100:5.1f}%)"
            )
        print("=" * 102)
        return results


def run_two_stage_pipeline_and_demo() -> None:
    """
    Hàm tiện ích: Nếu `saved_models/retrieval_index` hoặc `saved_models/ranking_model`
    chưa tồn tại trên ổ đĩa thì tự động huấn luyện cả 2 giai đoạn, sau đó khởi tạo
    `TwoStageRecommender` và chạy kiểm thử thực tế.
    """
    retrieval_dir = PROJECT_ROOT / "saved_models" / "retrieval_index"
    ranking_dir = PROJECT_ROOT / "saved_models" / "ranking_model"

    if not retrieval_dir.exists():
        from src.models.retrieval_model import train_and_evaluate_retrieval

        train_and_evaluate_retrieval(export_dir=retrieval_dir)

    if not ranking_dir.exists():
        from src.models.ranking_model import train_and_evaluate_ranking

        train_and_evaluate_ranking(export_dir=ranking_dir)

    recommender = TwoStageRecommender(
        retrieval_model_dir=retrieval_dir,
        ranking_model_dir=ranking_dir,
    )

    # Kịch bản 1: User thích CAY vào BUỔI SÁNG
    recommender.print_recommendations(
        user_id="U0001",
        age_group="18-24",
        preferred_taste="cay",
        time_of_day="morning",
        top_k=10,
        retrieval_k=30,
    )

    # Kịch bản 2: User thích THANH ĐẠM vào BUỔI TRƯA
    recommender.print_recommendations(
        user_id="U0010",
        age_group="35-44",
        preferred_taste="thanh_dam",
        time_of_day="lunch",
        top_k=10,
        retrieval_k=30,
    )

    # Kịch bản 3: User thích BÉO vào ĐÊM KHUYA
    recommender.print_recommendations(
        user_id="U0025",
        age_group="18-24",
        preferred_taste="beo",
        time_of_day="late_night",
        top_k=10,
        retrieval_k=30,
    )


if __name__ == "__main__":
    run_two_stage_pipeline_and_demo()
