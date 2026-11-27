"""
Module tiền xử lý dữ liệu (`src/preprocessing/data_pipeline.py`) cho hệ thống gợi ý đồ ăn
2 giai đoạn (Retrieval + Ranking) bằng TensorFlow Recommenders (TFRS).

Đặc điểm kỹ thuật:
1. Tương thích TensorFlow 2.15+ / 2.16+ và TFRS thông qua `TF_USE_LEGACY_KERAS=1`.
2. Chia tập Train/Test (80/20) nghiêm ngặt theo thời gian (`timestamp`) để chống Data Leakage.
3. Toàn bộ Keras Preprocessing Layers (`StringLookup`, `IntegerLookup`, `Normalization`,
   `Discretization`, `TextVectorization`) CHỈ gọi `.adapt()` trên tập Train và được đóng gói
   để nhúng trực tiếp vào bên trong mô hình TFRS (Retrieval & Ranking) -> xuất `SavedModel`
   khép kín (Self-contained Artifact), không cần lưu/load file vocabulary hay scaler rời.
4. Xây dựng 2 pipeline `tf.data.Dataset` tối ưu hiệu năng (`.cache()`, `.shuffle()`,
   `.batch()`, `.prefetch(tf.data.AUTOTUNE)`):
   - Retrieval Pipeline: Chỉ giữ tương tác tích cực (`add_to_cart`, `order`) + `candidates_ds`.
   - Ranking Pipeline: Gán `label = 1.0` cho `order`, `label = 0.0` cho `view` không dẫn đến mua hàng.
"""

from __future__ import annotations

import os

# BẮT BUỘC đặt trước khi import tensorflow để đảm bảo tương thích Keras 2 cho TFRS trên TF 2.16+
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")

import csv
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import tensorflow as tf


# =====================================================================
# CẤU HÌNH KÍCH THƯỚC VECTOR EMBEDDING (EMBEDDING DIMENSIONS)
# =====================================================================
EMBEDDING_DIMS: Dict[str, int] = {
    "user_id": 32,          # ~600 users -> 32 chiều đủ sức biểu diễn sở thích cá nhân hóa
    "age_group": 8,         # 4 nhóm tuổi -> 8 chiều tránh overfitting
    "preferred_taste": 8,   # 4 nhóm khẩu vị -> 8 chiều
    "time_of_day": 8,       # 4 khung giờ (morning, lunch, evening, late_night) -> 8 chiều
    "food_id": 32,          # 55 món ăn (mở rộng lên hàng nghìn món) -> đồng bộ 32 chiều với user_id
    "category": 16,         # 8 danh mục món ăn -> 16 chiều nắm bắt ngữ nghĩa nhóm món
    "spicy_level": 8,       # 4 mức độ cay (0..3) -> 8 chiều
    "price_bucket": 8,      # 5 phân khúc giá rời rạc hóa (Discretization) -> 8 chiều
    "name_text": 16,        # TextVectorization + Embedding trung bình cho tên món ăn -> 16 chiều
    "tags_text": 16,        # TextVectorization + Embedding trung bình cho chuỗi tags -> 16 chiều
    "tower_output": 32,     # Kích thước vector đầu ra cuối cùng của Query Tower & Candidate Tower
}

# Các khung giờ chuẩn hóa tách từ `timestamp`
TIME_OF_DAY_VOCAB = ("morning", "lunch", "evening", "late_night")


def extract_time_of_day(timestamp_sec: int) -> str:
    """
    Chuyển đổi Unix timestamp (giây) sang 4 khung giờ ăn uống thực tế trong ngày:
    - `morning`   : 05:00 - 10:59 (Bữa sáng: phở, bánh mì, xôi)
    - `lunch`     : 11:00 - 15:59 (Bữa trưa & đầu giờ chiều: cơm, bún)
    - `evening`   : 16:00 - 20:59 (Bữa chiều tối: lẩu, nướng, ăn vặt)
    - `late_night`: 21:00 - 04:59 (Đêm khuya: đồ nướng, ăn vặt đêm)
    """
    hour = datetime.fromtimestamp(int(timestamp_sec)).hour
    if 5 <= hour <= 10:
        return "morning"
    if 11 <= hour <= 15:
        return "lunch"
    if 16 <= hour <= 20:
        return "evening"
    return "late_night"


@tf.keras.utils.register_keras_serializable(package="food_rec")
def standardize_tags_text(text: tf.Tensor) -> tf.Tensor:
    """
    Hàm chuẩn hóa chuỗi `tags` (ví dụ: 'thanh_dam,truyen_thong,nong,bua_sang')
    bên trong lớp `TextVectorization`:
    - Chuyển chữ thường (lowercase).
    - Thay dấu phẩy `,` bằng khoảng trắng để mỗi tag (kể cả có dấu `_`) được giữ nguyên
      thành 1 token độc lập.
    """
    lower = tf.strings.lower(text)
    return tf.strings.regex_replace(lower, r"[,;]+", " ")


@tf.keras.utils.register_keras_serializable(package="food_rec")
def standardize_vietnamese_name(text: tf.Tensor) -> tf.Tensor:
    """
    Hàm chuẩn hóa tên món ăn tiếng Việt có dấu cho lớp `TextVectorization`:
    - Giữ nguyên ký tự tiếng Việt có dấu, chữ số và khoảng trắng.
    - Loại bỏ các dấu câu đặc biệt.
    """
    lower = tf.strings.lower(text)
    return tf.strings.regex_replace(lower, r"[,\.\!\?\-\(\)\[\]/]+", " ")


# =====================================================================
# 1. ĐỌC DỮ LIỆU CSV & FEATURE ENGINEERING ĐỒNG BỘ BƯỚC 1
# =====================================================================
def _read_csv_records(csv_path: Path) -> List[Dict[str, str]]:
    with open(csv_path, mode="r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_and_merge_raw_data(
    data_dir: Path | str,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Đọc 3 file CSV (`users.csv`, `food_items.csv`, `interactions.csv`), ép kiểu chuẩn xác
    và kết nối (join) thành danh sách các bản ghi tương tác đầy đủ đặc trưng User + Context + Food.

    Trả về:
        - users_list: Danh sách bản ghi người dùng.
        - food_items_list: Danh sách bản ghi món ăn (dùng cho `candidates_ds` và adapt item features).
        - enriched_interactions: Danh sách tương tác đã join đầy đủ các cột và trích xuất `time_of_day`.
    """
    data_path = Path(data_dir)
    users_raw = _read_csv_records(data_path / "users.csv")
    foods_raw = _read_csv_records(data_path / "food_items.csv")
    interactions_raw = _read_csv_records(data_path / "interactions.csv")

    users_list: List[Dict[str, Any]] = []
    user_map: Dict[str, Dict[str, Any]] = {}
    for u in users_raw:
        record = {
            "user_id": str(u["user_id"]),
            "age_group": str(u["age_group"]),
            "preferred_taste": str(u["preferred_taste"]),
        }
        users_list.append(record)
        user_map[record["user_id"]] = record

    food_items_list: List[Dict[str, Any]] = []
    food_map: Dict[str, Dict[str, Any]] = {}
    for item in foods_raw:
        record = {
            "food_id": str(item["food_id"]),
            "name": str(item["name"]),
            "category": str(item["category"]),
            "price": float(item["price"]),
            "spicy_level": int(item["spicy_level"]),
            "tags": str(item["tags"]),
        }
        food_items_list.append(record)
        food_map[record["food_id"]] = record

    enriched_interactions: List[Dict[str, Any]] = []
    for inter in interactions_raw:
        uid = str(inter["user_id"])
        fid = str(inter["food_id"])
        ts = int(inter["timestamp"])
        ev = str(inter["event_type"])

        u_info = user_map[uid]
        f_info = food_map[fid]

        enriched_interactions.append(
            {
                # User & Context features
                "user_id": uid,
                "age_group": u_info["age_group"],
                "preferred_taste": u_info["preferred_taste"],
                "timestamp": ts,
                "time_of_day": extract_time_of_day(ts),
                # Food features
                "food_id": fid,
                "name": f_info["name"],
                "category": f_info["category"],
                "price": f_info["price"],
                "spicy_level": f_info["spicy_level"],
                "tags": f_info["tags"],
                # Interaction target
                "event_type": ev,
            }
        )

    return users_list, food_items_list, enriched_interactions


# =====================================================================
# 2. CHIA TẬP TRAIN / TEST (80/20) THEO THỜI GIAN (TIME-BASED SPLIT)
# =====================================================================
def time_based_train_test_split(
    interactions: List[Dict[str, Any]],
    train_ratio: float = 0.8,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], int]:
    """
    Chia tập dữ liệu Train/Test (80/20) nghiêm ngặt theo trục thời gian (`timestamp`).
    - Sắp xếp toàn bộ tương tác theo `timestamp` tăng dần.
    - 80% tương tác xảy ra trước -> Tập Train.
    - 20% tương tác xảy ra sau   -> Tập Test.
    Đảm bảo tuyệt đối không xảy ra hiện tượng rò rỉ dữ liệu từ tương lai (Data Leakage).
    """
    if not 0.0 < train_ratio < 1.0:
        raise ValueError("train_ratio phải nằm trong khoảng (0, 1).")

    sorted_interactions = sorted(interactions, key=lambda x: int(x["timestamp"]))
    split_idx = int(len(sorted_interactions) * train_ratio)

    train_records = sorted_interactions[:split_idx]
    test_records = sorted_interactions[split_idx:]
    cutoff_timestamp = int(train_records[-1]["timestamp"]) if train_records else 0

    return train_records, test_records, cutoff_timestamp


# =====================================================================
# 3. ĐÓNG GÓI KERAS PREPROCESSING LAYERS (CHỈ .ADAPT() TRÊN TẬP TRAIN)
# =====================================================================
def _records_to_tensor_dict(
    records: List[Dict[str, Any]],
    include_label: bool = False,
) -> Dict[str, tf.Tensor]:
    """Chuyển danh sách dict sang dict các `tf.Tensor` đồng nhất kiểu dữ liệu."""
    tensor_dict: Dict[str, tf.Tensor] = {
        "user_id": tf.constant([r["user_id"] for r in records], dtype=tf.string),
        "age_group": tf.constant([r["age_group"] for r in records], dtype=tf.string),
        "preferred_taste": tf.constant(
            [r["preferred_taste"] for r in records], dtype=tf.string
        ),
        "time_of_day": tf.constant(
            [r["time_of_day"] for r in records], dtype=tf.string
        ),
        "food_id": tf.constant([r["food_id"] for r in records], dtype=tf.string),
        "name": tf.constant([r["name"] for r in records], dtype=tf.string),
        "category": tf.constant([r["category"] for r in records], dtype=tf.string),
        "price": tf.constant([float(r["price"]) for r in records], dtype=tf.float32),
        "spicy_level": tf.constant(
            [int(r["spicy_level"]) for r in records], dtype=tf.int64
        ),
        "tags": tf.constant([r["tags"] for r in records], dtype=tf.string),
    }
    if include_label:
        tensor_dict["label"] = tf.constant(
            [float(r["label"]) for r in records], dtype=tf.float32
        )
    return tensor_dict


def build_preprocessing_layers(
    train_records: List[Dict[str, Any]],
    max_name_tokens: int = 256,
    name_seq_length: int = 8,
    max_tag_tokens: int = 128,
    tag_seq_length: int = 6,
) -> Dict[str, tf.keras.layers.Layer]:
    """
    Khởi tạo toàn bộ các lớp Keras Preprocessing và CHỈ gọi `.adapt()` trên dữ liệu `train_records`.

    Các lớp được trả về có thể nhúng trực tiếp vào `tf.keras.Model` (Query Tower, Candidate Tower,
    và Ranking Model) ở Bước 3 & Bước 4. Khi gọi `model.save()`, toàn bộ vocabulary, biên phân vị
    (discretization bin boundaries) và mean/variance của `Normalization` sẽ được đóng gói
    tự động vào trong `SavedModel`.

    Danh sách các lớp tiền xử lý:
    1. User & Context:
       - `user_id_lookup`         : `StringLookup`
       - `age_group_lookup`       : `StringLookup`
       - `preferred_taste_lookup` : `StringLookup`
       - `time_of_day_lookup`     : `StringLookup`
    2. Food:
       - `food_id_lookup`         : `StringLookup`
       - `category_lookup`        : `StringLookup`
       - `spicy_level_lookup`     : `IntegerLookup`
       - `price_norm`             : `Normalization` (chuẩn hóa Z-score cho biến liên tục)
       - `price_discretizer`      : `Discretization` (chia phân vị giá thành 5 buckets trên tập Train)
       - `name_vectorizer`        : `TextVectorization` (tách từ tên món ăn)
       - `tags_vectorizer`        : `TextVectorization` (tách các tag phân cách bởi dấu phẩy)
    """
    if not train_records:
        raise ValueError("train_records không được rỗng khi adapt các lớp Preprocessing.")

    # Tạo tf.data.Dataset chỉ từ tập Train để adapt
    train_tensors = _records_to_tensor_dict(train_records, include_label=False)
    train_ds = tf.data.Dataset.from_tensor_slices(train_tensors).batch(512)

    # --- A. USER & CONTEXT PREPROCESSING LAYERS ---
    user_id_lookup = tf.keras.layers.StringLookup(
        mask_token=None, name="user_id_lookup"
    )
    user_id_lookup.adapt(train_ds.map(lambda x: x["user_id"]))

    age_group_lookup = tf.keras.layers.StringLookup(
        mask_token=None, name="age_group_lookup"
    )
    age_group_lookup.adapt(train_ds.map(lambda x: x["age_group"]))

    preferred_taste_lookup = tf.keras.layers.StringLookup(
        mask_token=None, name="preferred_taste_lookup"
    )
    preferred_taste_lookup.adapt(train_ds.map(lambda x: x["preferred_taste"]))

    time_of_day_lookup = tf.keras.layers.StringLookup(
        mask_token=None, name="time_of_day_lookup"
    )
    time_of_day_lookup.adapt(train_ds.map(lambda x: x["time_of_day"]))

    # --- B. FOOD ITEM PREPROCESSING LAYERS ---
    food_id_lookup = tf.keras.layers.StringLookup(
        mask_token=None, name="food_id_lookup"
    )
    food_id_lookup.adapt(train_ds.map(lambda x: x["food_id"]))

    category_lookup = tf.keras.layers.StringLookup(
        mask_token=None, name="category_lookup"
    )
    category_lookup.adapt(train_ds.map(lambda x: x["category"]))

    spicy_level_lookup = tf.keras.layers.IntegerLookup(
        mask_token=None, name="spicy_level_lookup"
    )
    spicy_level_lookup.adapt(train_ds.map(lambda x: x["spicy_level"]))

    # Normalization cho cột `price` (dùng trực tiếp ở tầng MLP của Ranking hoặc nối vào Candidate Tower)
    price_norm = tf.keras.layers.Normalization(axis=None, name="price_normalization")
    price_norm.adapt(train_ds.map(lambda x: x["price"]))

    # Discretization cho cột `price`: Tính các ngưỡng phân vị (quantiles: 20%, 40%, 60%, 80%)
    # CHỈ trên tập Train để tạo 5 phân khúc giá (buckets 0..4) cho lớp Embedding
    train_prices_np = np.array([float(r["price"]) for r in train_records], dtype=np.float32)
    price_bins = np.quantile(train_prices_np, [0.2, 0.4, 0.6, 0.8]).tolist()
    # Loại bỏ trùng lặp nếu có và giữ thứ tự tăng dần
    unique_bins = sorted(list(set(round(b, 2) for b in price_bins)))
    price_discretizer = tf.keras.layers.Discretization(
        bin_boundaries=unique_bins, name="price_discretization"
    )

    # TextVectorization cho `name`
    name_vectorizer = tf.keras.layers.TextVectorization(
        max_tokens=max_name_tokens,
        output_mode="int",
        output_sequence_length=name_seq_length,
        standardize=standardize_vietnamese_name,
        name="name_text_vectorizer",
    )
    name_vectorizer.adapt(train_ds.map(lambda x: x["name"]))

    # TextVectorization cho `tags` (tách theo dấu phẩy thành các token tag)
    tags_vectorizer = tf.keras.layers.TextVectorization(
        max_tokens=max_tag_tokens,
        output_mode="int",
        output_sequence_length=tag_seq_length,
        standardize=standardize_tags_text,
        name="tags_text_vectorizer",
    )
    tags_vectorizer.adapt(train_ds.map(lambda x: x["tags"]))

    return {
        "user_id_lookup": user_id_lookup,
        "age_group_lookup": age_group_lookup,
        "preferred_taste_lookup": preferred_taste_lookup,
        "time_of_day_lookup": time_of_day_lookup,
        "food_id_lookup": food_id_lookup,
        "category_lookup": category_lookup,
        "spicy_level_lookup": spicy_level_lookup,
        "price_norm": price_norm,
        "price_discretizer": price_discretizer,
        "name_vectorizer": name_vectorizer,
        "tags_vectorizer": tags_vectorizer,
    }


# =====================================================================
# 4. XÂY DỰNG 2 PIPELINE tf.data.Dataset CHO RETRIEVAL VÀ RANKING
# =====================================================================
def _filter_retrieval_records(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Pipeline Retrieval: Chỉ giữ lại các tương tác tích cực (`add_to_cart`, `order`)
    để mô hình Two-Tower học không gian nhúng thu hút các món người dùng thực sự quan tâm.
    """
    return [r for r in records if r["event_type"] in ("add_to_cart", "order")]


def _prepare_ranking_records(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Pipeline Ranking:
    - Gán `label = 1.0` cho sự kiện `order` (mua hàng thành công).
    - Gán `label = 0.0` cho sự kiện `view` KHÔNG dẫn đến mua hàng (loại bỏ các `view`
      mà cùng `user_id` đã đặt mua `food_id` đó trong cùng tập dữ liệu để tránh nhãn nhiễu
      False Negative khi huấn luyện bộ phân loại xác suất đặt món).
    """
    ordered_pairs = {
        (r["user_id"], r["food_id"])
        for r in records
        if r["event_type"] == "order"
    }

    ranking_records: List[Dict[str, Any]] = []
    for r in records:
        ev = r["event_type"]
        if ev == "order":
            item_copy = dict(r)
            item_copy["label"] = 1.0
            ranking_records.append(item_copy)
        elif ev == "view":
            # Chỉ gán nhãn 0.0 cho lượt `view` không dẫn tới mua món đó
            if (r["user_id"], r["food_id"]) not in ordered_pairs:
                item_copy = dict(r)
                item_copy["label"] = 0.0
                ranking_records.append(item_copy)

    return ranking_records


def _build_optimized_tf_dataset(
    tensor_dict: Dict[str, tf.Tensor],
    batch_size: int,
    is_training: bool,
    shuffle_buffer_size: int = 5000,
    seed: int = 42,
) -> tf.data.Dataset:
    """
    Đóng gói `tf.data.Dataset` với chuỗi tối ưu hóa chuẩn Production:
    `.cache()` -> (`.shuffle()` nếu là tập Train) -> `.batch()` -> `.prefetch(tf.data.AUTOTUNE)`.
    """
    ds = tf.data.Dataset.from_tensor_slices(tensor_dict)
    ds = ds.cache()
    if is_training:
        ds = ds.shuffle(
            buffer_size=min(shuffle_buffer_size, len(next(iter(tensor_dict.values())))),
            seed=seed,
            reshuffle_each_iteration=True,
        )
    ds = ds.batch(batch_size)
    ds = ds.prefetch(tf.data.AUTOTUNE)
    return ds


class FoodRecDataPipeline:
    """
    Class quản lý toàn bộ luồng dữ liệu cho hệ thống gợi ý đồ ăn 2 giai đoạn:
    - Đọc & kết nối dữ liệu từ `data/`.
    - Chia Train/Test (80/20) theo `timestamp`.
    - Khởi tạo & `.adapt()` các lớp Keras Preprocessing CHỈ trên tập Train.
    - Cung cấp các `tf.data.Dataset` tối ưu cho Retrieval (`retrieval_train_ds`,
      `retrieval_test_ds`, `candidates_ds`) và Ranking (`ranking_train_ds`, `ranking_test_ds`).
    """

    def __init__(
        self,
        data_dir: Path | str,
        train_ratio: float = 0.8,
        retrieval_batch_size: int = 256,
        ranking_batch_size: int = 256,
        candidate_batch_size: int = 32,
        random_seed: int = 42,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.train_ratio = train_ratio
        self.retrieval_batch_size = retrieval_batch_size
        self.ranking_batch_size = ranking_batch_size
        self.candidate_batch_size = candidate_batch_size
        self.random_seed = random_seed

        self.users_list: List[Dict[str, Any]] = []
        self.food_items_list: List[Dict[str, Any]] = []
        self.all_interactions: List[Dict[str, Any]] = []

        self.train_records: List[Dict[str, Any]] = []
        self.test_records: List[Dict[str, Any]] = []
        self.cutoff_timestamp: int = 0

        self.preprocessing_layers: Dict[str, tf.keras.layers.Layer] = {}

    def setup(self) -> "FoodRecDataPipeline":
        """Thực thi toàn bộ bước đọc dữ liệu, chia Train/Test theo thời gian và adapt Preprocessing."""
        (
            self.users_list,
            self.food_items_list,
            self.all_interactions,
        ) = load_and_merge_raw_data(self.data_dir)

        (
            self.train_records,
            self.test_records,
            self.cutoff_timestamp,
        ) = time_based_train_test_split(
            self.all_interactions, train_ratio=self.train_ratio
        )

        # QUY TẮC BẮT BUỘC: Chỉ gọi .adapt() trên self.train_records
        self.preprocessing_layers = build_preprocessing_layers(self.train_records)
        return self

    def get_candidates_dataset(self) -> tf.data.Dataset:
        """
        Tạo `candidates_ds` chứa toàn bộ danh mục `food_items` để dùng cho:
        - `tfrs.tasks.Retrieval(metrics=tfrs.metrics.FactorizedTopK(candidates=...))`
        - Đánh chỉ mục `BruteForce` / `ScaNN` khi serving.
        """
        candidate_tensors = {
            "food_id": tf.constant(
                [item["food_id"] for item in self.food_items_list], dtype=tf.string
            ),
            "name": tf.constant(
                [item["name"] for item in self.food_items_list], dtype=tf.string
            ),
            "category": tf.constant(
                [item["category"] for item in self.food_items_list], dtype=tf.string
            ),
            "price": tf.constant(
                [float(item["price"]) for item in self.food_items_list],
                dtype=tf.float32,
            ),
            "spicy_level": tf.constant(
                [int(item["spicy_level"]) for item in self.food_items_list],
                dtype=tf.int64,
            ),
            "tags": tf.constant(
                [item["tags"] for item in self.food_items_list], dtype=tf.string
            ),
        }
        return (
            tf.data.Dataset.from_tensor_slices(candidate_tensors)
            .cache()
            .batch(self.candidate_batch_size)
            .prefetch(tf.data.AUTOTUNE)
        )

    def get_retrieval_datasets(
        self,
    ) -> Tuple[tf.data.Dataset, tf.data.Dataset, tf.data.Dataset]:
        """
        Trả về `(retrieval_train_ds, retrieval_test_ds, candidates_ds)`:
        - Chỉ giữ các tương tác tích cực (`add_to_cart`, `order`).
        """
        ret_train_records = _filter_retrieval_records(self.train_records)
        ret_test_records = _filter_retrieval_records(self.test_records)

        ret_train_tensors = _records_to_tensor_dict(
            ret_train_records, include_label=False
        )
        ret_test_tensors = _records_to_tensor_dict(
            ret_test_records, include_label=False
        )

        retrieval_train_ds = _build_optimized_tf_dataset(
            ret_train_tensors,
            batch_size=self.retrieval_batch_size,
            is_training=True,
            seed=self.random_seed,
        )
        retrieval_test_ds = _build_optimized_tf_dataset(
            ret_test_tensors,
            batch_size=self.retrieval_batch_size,
            is_training=False,
        )
        candidates_ds = self.get_candidates_dataset()

        return retrieval_train_ds, retrieval_test_ds, candidates_ds

    def get_ranking_datasets(self) -> Tuple[tf.data.Dataset, tf.data.Dataset]:
        """
        Trả về `(ranking_train_ds, ranking_test_ds)`:
        - Gán `label = 1.0` cho `order`.
        - Gán `label = 0.0` cho `view` không dẫn đến mua hàng.
        """
        rank_train_records = _prepare_ranking_records(self.train_records)
        rank_test_records = _prepare_ranking_records(self.test_records)

        rank_train_tensors = _records_to_tensor_dict(
            rank_train_records, include_label=True
        )
        rank_test_tensors = _records_to_tensor_dict(
            rank_test_records, include_label=True
        )

        ranking_train_ds = _build_optimized_tf_dataset(
            rank_train_tensors,
            batch_size=self.ranking_batch_size,
            is_training=True,
            seed=self.random_seed,
        )
        ranking_test_ds = _build_optimized_tf_dataset(
            rank_test_tensors,
            batch_size=self.ranking_batch_size,
            is_training=False,
        )

        return ranking_train_ds, ranking_test_ds

    def summary(self) -> None:
        """In báo cáo kiểm tra pipeline tiền xử lý dữ liệu và thống kê các tập."""
        ret_train = _filter_retrieval_records(self.train_records)
        ret_test = _filter_retrieval_records(self.test_records)

        rank_train = _prepare_ranking_records(self.train_records)
        rank_test = _prepare_ranking_records(self.test_records)

        rank_train_pos = sum(1 for r in rank_train if r["label"] == 1.0)
        rank_test_pos = sum(1 for r in rank_test if r["label"] == 1.0)

        min_train_ts = int(self.train_records[0]["timestamp"])
        max_train_ts = int(self.train_records[-1]["timestamp"])
        min_test_ts = int(self.test_records[0]["timestamp"])
        max_test_ts = int(self.test_records[-1]["timestamp"])

        print("=" * 78)
        print("BÁO CÁO KIỂM CHỨNG PIPELINE TIỀN XỬ LÝ DỮ LIỆU (TF.DATA & PREPROCESSING)")
        print("=" * 78)
        print("1. Chia tập Train / Test (80/20) theo thời gian (Time-based Split):")
        print(
            f"   - Tập Train : {len(self.train_records):>5,} dòng | "
            f"{datetime.fromtimestamp(min_train_ts)} -> {datetime.fromtimestamp(max_train_ts)}"
        )
        print(
            f"   - Tập Test  : {len(self.test_records):>5,} dòng | "
            f"{datetime.fromtimestamp(min_test_ts)} -> {datetime.fromtimestamp(max_test_ts)}"
        )
        print(
            f"   - Kiểm tra chống Data Leakage (max_train_ts <= min_test_ts): "
            f"{max_train_ts <= min_test_ts} ({max_train_ts} <= {min_test_ts})"
        )

        print("\n2. Kích thước Vocabulary của các lớp Keras Preprocessing (chỉ adapt trên Train):")
        for name, layer in self.preprocessing_layers.items():
            if hasattr(layer, "vocabulary_size"):
                print(f"   - {name:<24}: vocab_size = {layer.vocabulary_size()}")
            elif isinstance(layer, tf.keras.layers.Normalization):
                mean_val = float(np.squeeze(layer.mean.numpy()))
                var_val = float(np.squeeze(layer.variance.numpy()))
                print(
                    f"   - {name:<24}: mean = {mean_val:,.1f} VND, std = {np.sqrt(var_val):,.1f} VND"
                )
            elif isinstance(layer, tf.keras.layers.Discretization):
                print(
                    f"   - {name:<24}: bin_boundaries = {layer.bin_boundaries} "
                    f"({len(layer.bin_boundaries) + 1} buckets)"
                )

        print("\n3. Thống kê Pipeline tf.data.Dataset:")
        print(
            f"   - Retrieval Dataset (chỉ lấy `add_to_cart` & `order`): "
            f"Train = {len(ret_train):,} mẫu | Test = {len(ret_test):,} mẫu | "
            f"Candidates = {len(self.food_items_list)} món"
        )
        print(
            f"   - Ranking Dataset (`order`=1.0 vs `view` không mua=0.0): "
            f"Train = {len(rank_train):,} mẫu (Positive: {rank_train_pos:,} - "
            f"{rank_train_pos / len(rank_train) * 100:.2f}%) | "
            f"Test = {len(rank_test):,} mẫu (Positive: {rank_test_pos:,} - "
            f"{rank_test_pos / len(rank_test) * 100:.2f}%)"
        )
        print("=" * 78)


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent.parent
    pipeline = FoodRecDataPipeline(data_dir=project_root / "data").setup()
    pipeline.summary()

    ret_train_ds, ret_test_ds, cand_ds = pipeline.get_retrieval_datasets()
    rank_train_ds, rank_test_ds = pipeline.get_ranking_datasets()

    # Kiểm tra nhanh 1 batch thực tế từ Retrieval và Ranking
    sample_ret_batch = next(iter(ret_train_ds))
    sample_rank_batch = next(iter(rank_train_ds))
    print(
        f"\n[OK] Retrieval Train Batch keys : {list(sample_ret_batch.keys())} | "
        f"Batch size = {sample_ret_batch['user_id'].shape[0]}"
    )
    print(
        f"[OK] Ranking Train Batch keys   : {list(sample_rank_batch.keys())} | "
        f"Labels sample = {sample_rank_batch['label'][:8].numpy()}"
    )
