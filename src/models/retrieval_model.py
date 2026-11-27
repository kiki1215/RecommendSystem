"""
Mô hình Giai đoạn 1: Retrieval (Two-Tower Architecture) sử dụng TensorFlow Recommenders (TFRS).

Kiến trúc chi tiết:
1. QueryTower (Tháp Người dùng & Ngữ cảnh):
   - Nhúng trực tiếp các lớp Keras Preprocessing đã `.adapt()` trên tập Train:
     `user_id`, `age_group`, `preferred_taste`, `time_of_day`.
   - Ghép nối (Concatenate) các vector Embedding -> đi qua mạng MLP (Dense 64 -> Dense 32)
     -> chuẩn hóa L2 để xuất vector biểu diễn kích thước 32.
2. CandidateTower (Tháp Món ăn):
   - Nhúng trực tiếp các lớp Keras Preprocessing của Food đã `.adapt()` trên tập Train:
     `food_id`, `category`, `spicy_level`, `price` (cả Normalization & Discretization),
     `name` (TextVectorization + Embedding + GlobalAveragePooling1D),
     `tags` (TextVectorization + Embedding + GlobalAveragePooling1D).
   - Ghép nối toàn bộ đặc trưng -> đi qua mạng MLP (Dense 64 -> Dense 32)
     -> chuẩn hóa L2 để xuất vector biểu diễn cùng kích thước 32.
3. FoodRetrievalModel (`tfrs.models.Model`):
   - Sử dụng `tfrs.tasks.Retrieval` với `remove_accidental_hits=True` và truyền `candidate_ids`
     trong `compute_loss` để không phạt nhầm các món ăn trùng lặp trong cùng mini-batch.
   - Đánh giá bằng `tfrs.metrics.FactorizedTopK` (Top-10 và Top-50) trên toàn bộ `candidates_ds`.
4. Đóng gói & Xuất `SavedModel`:
   - Sử dụng `tfrs.layers.factorized_top_k.BruteForce(model.query_tower)` đánh chỉ mục toàn bộ
     `candidates_ds` và lưu ra `saved_models/retrieval_index`.
"""

from __future__ import annotations

import os

# BẮT BUỘC đặt trước khi import tensorflow để đảm bảo tương thích Keras 2 cho TFRS trên TF 2.16+
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import tensorflow as tf
import tensorflow_recommenders as tfrs

# Đảm bảo import được package `src` khi chạy trực tiếp `python src/models/retrieval_model.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing.data_pipeline import EMBEDDING_DIMS, FoodRecDataPipeline


# =====================================================================
# 1. QUERY TOWER (THÁP NGƯỜI DÙNG & NGỮ CẢNH THỜI GIAN)
# =====================================================================
class QueryTower(tf.keras.Model):
    """
    Tháp Người dùng (Query Tower):
    Nhúng trực tiếp các lớp Preprocessing của User & Context (`user_id`, `age_group`,
    `preferred_taste`, `time_of_day`), ghép nối các vector Embedding và đưa qua mạng Dense
    để xuất vector biểu diễn 32 chiều.
    """

    def __init__(
        self,
        preprocessing_layers: Dict[str, tf.keras.layers.Layer],
        embedding_dims: Dict[str, int] = EMBEDDING_DIMS,
        l2_normalize: bool = True,
        name: str = "query_tower",
    ) -> None:
        super().__init__(name=name)
        self.l2_normalize = l2_normalize

        # 1. Nhúng trực tiếp các lớp Preprocessing đã adapt trên tập Train
        self.user_id_lookup = preprocessing_layers["user_id_lookup"]
        self.age_group_lookup = preprocessing_layers["age_group_lookup"]
        self.preferred_taste_lookup = preprocessing_layers["preferred_taste_lookup"]
        self.time_of_day_lookup = preprocessing_layers["time_of_day_lookup"]

        # 2. Khởi tạo các lớp Embedding tương ứng
        self.user_id_embedding = tf.keras.layers.Embedding(
            input_dim=self.user_id_lookup.vocabulary_size(),
            output_dim=embedding_dims["user_id"],
            name="user_id_embedding",
        )
        self.age_group_embedding = tf.keras.layers.Embedding(
            input_dim=self.age_group_lookup.vocabulary_size(),
            output_dim=embedding_dims["age_group"],
            name="age_group_embedding",
        )
        self.preferred_taste_embedding = tf.keras.layers.Embedding(
            input_dim=self.preferred_taste_lookup.vocabulary_size(),
            output_dim=embedding_dims["preferred_taste"],
            name="preferred_taste_embedding",
        )
        self.time_of_day_embedding = tf.keras.layers.Embedding(
            input_dim=self.time_of_day_lookup.vocabulary_size(),
            output_dim=embedding_dims["time_of_day"],
            name="time_of_day_embedding",
        )

        # 3. Mạng Dense ánh xạ về không gian chung 32 chiều
        tower_dim = embedding_dims["tower_output"]
        self.mlp = tf.keras.Sequential(
            [
                tf.keras.layers.Dense(64, activation="relu", name="query_dense_1"),
                tf.keras.layers.BatchNormalization(name="query_bn_1"),
                tf.keras.layers.Dense(tower_dim, activation=None, name="query_projection"),
            ],
            name="query_mlp",
        )

    def call(
        self, inputs: Dict[str, tf.Tensor], training: bool = False
    ) -> tf.Tensor:
        user_emb = self.user_id_embedding(self.user_id_lookup(inputs["user_id"]))
        age_emb = self.age_group_embedding(self.age_group_lookup(inputs["age_group"]))
        taste_emb = self.preferred_taste_embedding(
            self.preferred_taste_lookup(inputs["preferred_taste"])
        )
        time_emb = self.time_of_day_embedding(
            self.time_of_day_lookup(inputs["time_of_day"])
        )

        concat_features = tf.concat(
            [user_emb, age_emb, taste_emb, time_emb], axis=-1
        )
        output_vector = self.mlp(concat_features, training=training)

        if self.l2_normalize:
            output_vector = tf.math.l2_normalize(output_vector, axis=-1)
        return output_vector


# =====================================================================
# 2. CANDIDATE TOWER (THÁP MÓN ĂN)
# =====================================================================
class CandidateTower(tf.keras.Model):
    """
    Tháp Món ăn (Candidate Tower):
    Nhúng trực tiếp các lớp Preprocessing của Food (`food_id`, `category`, `price`,
    `spicy_level`, `name`, `tags`), ghép nối toàn bộ các biểu diễn và đưa qua mạng Dense
    để xuất vector biểu diễn cùng kích thước 32 chiều.
    """

    def __init__(
        self,
        preprocessing_layers: Dict[str, tf.keras.layers.Layer],
        embedding_dims: Dict[str, int] = EMBEDDING_DIMS,
        l2_normalize: bool = True,
        name: str = "candidate_tower",
    ) -> None:
        super().__init__(name=name)
        self.l2_normalize = l2_normalize

        # 1. Nhúng trực tiếp các lớp Preprocessing của Food đã adapt trên tập Train
        self.food_id_lookup = preprocessing_layers["food_id_lookup"]
        self.category_lookup = preprocessing_layers["category_lookup"]
        self.spicy_level_lookup = preprocessing_layers["spicy_level_lookup"]
        self.price_norm = preprocessing_layers["price_norm"]
        self.price_discretizer = preprocessing_layers["price_discretizer"]
        self.name_vectorizer = preprocessing_layers["name_vectorizer"]
        self.tags_vectorizer = preprocessing_layers["tags_vectorizer"]

        # 2. Các lớp Embedding cho biến phân loại & rời rạc
        self.food_id_embedding = tf.keras.layers.Embedding(
            input_dim=self.food_id_lookup.vocabulary_size(),
            output_dim=embedding_dims["food_id"],
            name="food_id_embedding",
        )
        self.category_embedding = tf.keras.layers.Embedding(
            input_dim=self.category_lookup.vocabulary_size(),
            output_dim=embedding_dims["category"],
            name="category_embedding",
        )
        self.spicy_level_embedding = tf.keras.layers.Embedding(
            input_dim=self.spicy_level_lookup.vocabulary_size(),
            output_dim=embedding_dims["spicy_level"],
            name="spicy_level_embedding",
        )

        num_price_buckets = len(self.price_discretizer.bin_boundaries) + 1
        self.price_bucket_embedding = tf.keras.layers.Embedding(
            input_dim=num_price_buckets + 1,
            output_dim=embedding_dims["price_bucket"],
            name="price_bucket_embedding",
        )

        # 3. Các lớp Embedding + Pooling cho biến văn bản (`name` và `tags`)
        self.name_token_embedding = tf.keras.layers.Embedding(
            input_dim=self.name_vectorizer.vocabulary_size(),
            output_dim=embedding_dims["name_text"],
            mask_zero=True,
            name="name_token_embedding",
        )
        self.name_pooling = tf.keras.layers.GlobalAveragePooling1D(name="name_pooling")

        self.tags_token_embedding = tf.keras.layers.Embedding(
            input_dim=self.tags_vectorizer.vocabulary_size(),
            output_dim=embedding_dims["tags_text"],
            mask_zero=True,
            name="tags_token_embedding",
        )
        self.tags_pooling = tf.keras.layers.GlobalAveragePooling1D(name="tags_pooling")

        # 4. Mạng Dense ánh xạ về không gian chung 32 chiều
        tower_dim = embedding_dims["tower_output"]
        self.mlp = tf.keras.Sequential(
            [
                tf.keras.layers.Dense(64, activation="relu", name="candidate_dense_1"),
                tf.keras.layers.BatchNormalization(name="candidate_bn_1"),
                tf.keras.layers.Dense(
                    tower_dim, activation=None, name="candidate_projection"
                ),
            ],
            name="candidate_mlp",
        )

    def call(
        self, inputs: Dict[str, tf.Tensor], training: bool = False
    ) -> tf.Tensor:
        food_emb = self.food_id_embedding(self.food_id_lookup(inputs["food_id"]))
        cat_emb = self.category_embedding(self.category_lookup(inputs["category"]))
        spicy_emb = self.spicy_level_embedding(
            self.spicy_level_lookup(inputs["spicy_level"])
        )

        # Đặc trưng giá: kết hợp cả giá trị liên tục đã chuẩn hóa (Z-score) và vector phân khúc giá
        price_float = tf.cast(inputs["price"], tf.float32)
        price_normalized = tf.reshape(self.price_norm(price_float), (-1, 1))
        price_bucket_emb = self.price_bucket_embedding(
            self.price_discretizer(price_float)
        )

        # Đặc trưng văn bản: `name` và `tags`
        name_tokens = self.name_vectorizer(inputs["name"])
        name_emb = self.name_pooling(self.name_token_embedding(name_tokens))

        tags_tokens = self.tags_vectorizer(inputs["tags"])
        tags_emb = self.tags_pooling(self.tags_token_embedding(tags_tokens))

        concat_features = tf.concat(
            [
                food_emb,
                cat_emb,
                spicy_emb,
                price_normalized,
                price_bucket_emb,
                name_emb,
                tags_emb,
            ],
            axis=-1,
        )
        output_vector = self.mlp(concat_features, training=training)

        if self.l2_normalize:
            output_vector = tf.math.l2_normalize(output_vector, axis=-1)
        return output_vector


# =====================================================================
# 3. MÔ HÌNH TFRS RETRIEVAL (TWO-TOWER + FACTORIZED TOP-K)
# =====================================================================
class FoodRetrievalModel(tfrs.models.Model):
    """
    Mô hình Retrieval 2 tháp kế thừa từ `tfrs.models.Model`:
    - Sử dụng `tfrs.tasks.Retrieval(remove_accidental_hits=True, temperature=0.08)`
    - Đánh giá `tfrs.metrics.FactorizedTopK` ở ngưỡng Top-10 và Top-50 trên toàn bộ `candidates_ds`.
    - Bắt buộc truyền `candidate_ids=features["food_id"]` vào `self.task(...)` để loại bỏ
      các va chạm ngẫu nhiên (accidental hits) khi cùng 1 món ăn xuất hiện nhiều lần trong batch.
    """

    def __init__(
        self,
        query_tower: QueryTower,
        candidate_tower: CandidateTower,
        candidates_ds: tf.data.Dataset,
        temperature: float = 0.08,
    ) -> None:
        super().__init__()
        self.query_tower = query_tower
        self.candidate_tower = candidate_tower

        # Ánh xạ tập ứng viên sang cặp (food_id, candidate_embedding) để FactorizedTopK
        # đối chiếu chính xác với true_candidate_ids (kiểu tf.string)
        candidate_embeddings_ds = candidates_ds.map(
            lambda x: (x["food_id"], self.candidate_tower(x, training=False))
        )

        # Khởi tạo metric FactorizedTopK đánh giá đồng thời Top-10 và Top-50
        factorized_top_k_metric = tfrs.metrics.FactorizedTopK(
            candidates=candidate_embeddings_ds,
            ks=[10, 50],
            name="factorized_top_k",
        )

        # Khởi tạo Retrieval Task với remove_accidental_hits=True
        self.task: tf.keras.layers.Layer = tfrs.tasks.Retrieval(
            metrics=factorized_top_k_metric,
            temperature=temperature,
            remove_accidental_hits=True,
        )

    def compute_loss(
        self,
        features: Dict[str, tf.Tensor],
        training: bool = False,
    ) -> tf.Tensor:
        query_embeddings = self.query_tower(
            {
                "user_id": features["user_id"],
                "age_group": features["age_group"],
                "preferred_taste": features["preferred_taste"],
                "time_of_day": features["time_of_day"],
            },
            training=training,
        )
        candidate_embeddings = self.candidate_tower(
            {
                "food_id": features["food_id"],
                "name": features["name"],
                "category": features["category"],
                "price": features["price"],
                "spicy_level": features["spicy_level"],
                "tags": features["tags"],
            },
            training=training,
        )

        # Truyền candidate_ids=features["food_id"] để kết hợp với remove_accidental_hits=True.
        # Lưu ý: Tắt compute_metrics khi training=True để tăng tốc độ train,
        # và bật đầy đủ khi đánh giá trên tập Test (model.evaluate).
        return self.task(
            query_embeddings=query_embeddings,
            candidate_embeddings=candidate_embeddings,
            candidate_ids=features["food_id"],
            compute_metrics=not training,
        )


# =====================================================================
# 4. ĐÓNG GÓI CHỈ MỤC BRUTEFORCE & LƯU SAVEDMODEL
# =====================================================================
def build_and_export_bruteforce_index(
    retrieval_model: FoodRetrievalModel,
    candidates_ds: tf.data.Dataset,
    export_dir: Path | str,
    top_k: int = 30,
) -> tfrs.layers.factorized_top_k.BruteForce:
    """
    Đóng gói tầng truy xuất bằng `tfrs.layers.factorized_top_k.BruteForce`:
    - Đánh chỉ mục toàn bộ `candidates_ds` với cặp `(food_id, candidate_embedding)`.
    - Trace input signature dạng Dict Tensor (`user_id`, `age_group`, `preferred_taste`, `time_of_day`)
      và xuất ra `saved_models/retrieval_index`.
    """
    export_path = Path(export_dir)
    os.makedirs(export_path.parent, exist_ok=True)

    index = tfrs.layers.factorized_top_k.BruteForce(
        query_model=retrieval_model.query_tower,
        k=top_k,
    )

    # Index toàn bộ danh mục món ăn từ candidates_ds
    index.index_from_dataset(
        candidates_ds.map(
            lambda x: (
                x["food_id"],
                retrieval_model.candidate_tower(x, training=False),
            )
        )
    )

    # BẮT BUỘC gọi thử 1 sample query dict trước khi save để TensorFlow trace đúng
    # input signature dạng Dict[str, tf.Tensor] cho SavedModel
    sample_query = {
        "user_id": tf.constant(["U0001"], dtype=tf.string),
        "age_group": tf.constant(["18-24"], dtype=tf.string),
        "preferred_taste": tf.constant(["cay"], dtype=tf.string),
        "time_of_day": tf.constant(["morning"], dtype=tf.string),
    }
    _ = index(sample_query)

    tf.saved_model.save(index, str(export_path))
    return index


# =====================================================================
# 5. HÀM KIỂM THỬ (INFERENCE TEST & DECODE BYTES -> UTF-8 STR)
# =====================================================================
def test_user_retrieval(
    index_model: Any,
    food_items_list: List[Dict[str, Any]],
    user_id: str,
    age_group: str,
    preferred_taste: str,
    time_of_day: str,
    top_k: int = 10,
) -> List[Dict[str, Any]]:
    """
    Hàm kiểm thử truy xuất Top-K món ăn cho 1 người dùng theo ngữ cảnh thời gian:
    - Nhận thông tin User (`user_id`, `age_group`, `preferred_taste`) + `time_of_day`.
    - Gọi mô hình chỉ mục `BruteForce` (hoặc `SavedModel` đã load từ ổ đĩa).
    - Decode kết quả `food_id` từ kiểu `bytes` sang `str` (UTF-8) và tra cứu tên món ăn.
    - In bảng kết quả Top-10 trực quan.
    """
    food_map = {item["food_id"]: item for item in food_items_list}

    query_input = {
        "user_id": tf.constant([str(user_id)], dtype=tf.string),
        "age_group": tf.constant([str(age_group)], dtype=tf.string),
        "preferred_taste": tf.constant([str(preferred_taste)], dtype=tf.string),
        "time_of_day": tf.constant([str(time_of_day)], dtype=tf.string),
    }

    scores_tensor, food_ids_tensor = index_model(query_input)
    scores = scores_tensor[0][:top_k].numpy()
    raw_food_ids = food_ids_tensor[0][:top_k].numpy()

    print("\n" + "=" * 88)
    print(
        f"KẾT QUẢ GỢI Ý TOP-{top_k} MÓN ĂN (RETRIEVAL STAGE) | "
        f"User: {user_id} (Tuổi: {age_group}, Khẩu vị: {preferred_taste}) | "
        f"Khung giờ: {time_of_day}"
    )
    print("=" * 88)
    print(
        f"{'Hạng':<5} | {'Mã món':<7} | {'Tên món ăn':<34} | "
        f"{'Danh mục':<10} | {'Độ cay':<6} | {'Giá (VND)':<10} | {'Score':<6}"
    )
    print("-" * 88)

    recommendations: List[Dict[str, Any]] = []
    for rank, (raw_fid, score) in enumerate(zip(raw_food_ids, scores), start=1):
        # Decode food_id từ bytes sang str (UTF-8)
        decoded_food_id = (
            raw_fid.decode("utf-8") if isinstance(raw_fid, (bytes, np.bytes_)) else str(raw_fid)
        )
        food_info = food_map.get(decoded_food_id, {})
        food_name = food_info.get("name", "Unknown")
        category = food_info.get("category", "-")
        spicy_level = food_info.get("spicy_level", 0)
        price = int(food_info.get("price", 0))

        print(
            f"#{rank:<4} | {decoded_food_id:<7} | {food_name:<34} | "
            f"{category:<10} | {spicy_level:<6} | {price:>9,}đ | {float(score):.4f}"
        )

        recommendations.append(
            {
                "rank": rank,
                "food_id": decoded_food_id,
                "name": food_name,
                "category": category,
                "spicy_level": spicy_level,
                "price": price,
                "tags": food_info.get("tags", ""),
                "retrieval_score": float(score),
            }
        )

    print("=" * 88)
    return recommendations


# =====================================================================
# 6. LUỒNG HUẤN LUYỆN, ĐÁNH GIÁ & XUẤT MÔ HÌNH END-TO-END
# =====================================================================
def train_and_evaluate_retrieval(
    data_dir: Path | str = PROJECT_ROOT / "data",
    export_dir: Path | str = PROJECT_ROOT / "saved_models" / "retrieval_index",
    epochs: int = 15,
    learning_rate: float = 0.005,
    batch_size: int = 256,
    random_seed: int = 42,
) -> Tuple[FoodRetrievalModel, tfrs.layers.factorized_top_k.BruteForce, Dict[str, float]]:
    """
    Luồng thực thi chuẩn cho Giai đoạn 1 (Retrieval):
    1. Khởi tạo `FoodRecDataPipeline` (chia Train/Test theo thời gian, adapt Preprocessing trên Train).
    2. Xây dựng `QueryTower`, `CandidateTower`, và `FoodRetrievalModel`.
    3. Huấn luyện (`model.fit`) và đánh giá (`model.evaluate`) với Top-10 & Top-50 FactorizedTopK.
    4. Đóng gói `BruteForce` index và lưu ra `saved_models/retrieval_index`.
    5. Chạy kiểm thử gợi ý trên các ngữ cảnh thời gian & khẩu vị khác nhau.
    """
    tf.keras.utils.set_random_seed(random_seed)

    # 1. Khởi tạo Data Pipeline từ Bước 2
    pipeline = FoodRecDataPipeline(
        data_dir=data_dir,
        retrieval_batch_size=batch_size,
        random_seed=random_seed,
    ).setup()
    pipeline.summary()

    retrieval_train_ds, retrieval_test_ds, candidates_ds = (
        pipeline.get_retrieval_datasets()
    )

    # 2. Khởi tạo 2 tháp (nhúng trực tiếp preprocessing_layers vào trong tháp)
    query_tower = QueryTower(preprocessing_layers=pipeline.preprocessing_layers)
    candidate_tower = CandidateTower(preprocessing_layers=pipeline.preprocessing_layers)

    model = FoodRetrievalModel(
        query_tower=query_tower,
        candidate_tower=candidate_tower,
        candidates_ds=candidates_ds,
    )
    model.compile(optimizer=tf.keras.optimizers.Adagrad(learning_rate=learning_rate))

    # 3. Huấn luyện mô hình
    print(f"\n[BẮT ĐẦU HUẤN LUYỆN MÔ HÌNH RETRIEVAL TWO-TOWER ({epochs} EPOCHS)]...")
    model.fit(
        retrieval_train_ds,
        epochs=epochs,
        verbose=1,
    )

    # 4. Đánh giá trên tập Test (20% tương tác tương lai)
    print("\n[ĐÁNH GIÁ MÔ HÌNH RETRIEVAL TRÊN TẬP TEST (TIME-BASED SPLIT)]...")
    eval_metrics = model.evaluate(retrieval_test_ds, return_dict=True, verbose=1)
    print("\nKết quả Metrics trên tập Test:")
    for k, v in eval_metrics.items():
        print(f" - {k:<48}: {v:.4f}")

    # 5. Đóng gói BruteForce Index (Top-30 ứng viên cho giai đoạn Ranking) và lưu ra saved_models/retrieval_index
    print(f"\n[ĐÓNG GÓI BRUTEFORCE INDEX (TOP-30) & LƯU SAVEDMODEL -> {export_dir}]...")
    bruteforce_index = build_and_export_bruteforce_index(
        retrieval_model=model,
        candidates_ds=candidates_ds,
        export_dir=export_dir,
        top_k=30,
    )
    print("[OK] Đã lưu thành công SavedModel của Retrieval Index!")

    # 6. Tải lại từ SavedModel trên ổ đĩa để kiểm chứng tính khép kín (Self-contained)
    loaded_index = tf.saved_model.load(str(export_dir))

    # Kịch bản kiểm thử 1: User thích ăn CAY vào BUỔI SÁNG (kỳ vọng: Phở cay, Bánh mì cay, Xôi cay)
    test_user_retrieval(
        index_model=loaded_index,
        food_items_list=pipeline.food_items_list,
        user_id="U0001",
        age_group="18-24",
        preferred_taste="cay",
        time_of_day="morning",
        top_k=10,
    )

    # Kịch bản kiểm thử 2: User thích THANH ĐẠM vào BUỔI TRƯA (kỳ vọng: Cơm/Bún thanh đạm, ít cay)
    test_user_retrieval(
        index_model=loaded_index,
        food_items_list=pipeline.food_items_list,
        user_id="U0010",
        age_group="35-44",
        preferred_taste="thanh_dam",
        time_of_day="lunch",
        top_k=10,
    )

    # Kịch bản kiểm thử 3: User thích CAY vào BUỔI TỐI (kỳ vọng: Lẩu cay, Nướng cay, Ăn vặt cay)
    test_user_retrieval(
        index_model=loaded_index,
        food_items_list=pipeline.food_items_list,
        user_id="U0001",
        age_group="18-24",
        preferred_taste="cay",
        time_of_day="evening",
        top_k=10,
    )

    return model, bruteforce_index, eval_metrics


if __name__ == "__main__":
    train_and_evaluate_retrieval()
