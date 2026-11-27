"""
Mô hình Giai đoạn 2: Ranking Model (Deep & Cross Network - DCN) sử dụng TensorFlow Recommenders (TFRS)
để dự đoán xác suất đặt món (Conversion Rate - CVR: P(order = 1 | user, context, food)).

Kiến trúc chi tiết:
1. Nhúng trực tiếp toàn bộ 11 lớp Keras Preprocessing của User, Context và Food đã `.adapt()`
   trên tập Train vào bên trong `FoodRankingModel`.
2. Biểu diễn đặc trưng (Feature Representation):
   - User & Context: `user_id`, `age_group`, `preferred_taste`, `time_of_day` -> Embeddings.
   - Food: `food_id`, `category`, `spicy_level`, `price` (cả Z-score `Normalization` và
     5-bucket `Discretization` Embedding), `name` và `tags` (`TextVectorization` + `Embedding` +
     `GlobalAveragePooling1D`).
   - Ghép nối (Concatenate) tất cả thành vector đặc trưng tổng hợp duy nhất `x0`.
3. Mạng Deep & Cross Network (DCN):
   - Hỗ trợ cả 2 cấu trúc:
     * Song song (`dcn_mode="parallel"` - mặc định): `x0` đi qua 3 lớp `tfrs.layers.dcn.Cross`
       song song với nhánh Deep MLP (`Dense(128) -> Dense(64)`), sau đó ghép nối hai nhánh.
     * Tuần tự (`dcn_mode="stacked"`): `x0` đi qua 3 lớp `tfrs.layers.dcn.Cross` rồi nối tiếp
       vào mạng Deep MLP (`Dense(128) -> Dense(64)`).
   - Đầu ra cuối cùng đi qua `Dense(1, activation="sigmoid")` xuất xác suất đặt món `score` trong [0, 1].
4. Task, Loss & Metrics:
   - Sử dụng `tfrs.tasks.Ranking` với `tf.keras.losses.BinaryCrossentropy()` và
     các metric `AUC`, `BinaryAccuracy`.
"""

from __future__ import annotations

import os

# BẮT BUỘC đặt trước khi import tensorflow để đảm bảo tương thích Keras 2 cho TFRS trên TF 2.16+
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")

import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import tensorflow as tf
import tensorflow_recommenders as tfrs

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing.data_pipeline import EMBEDDING_DIMS, FoodRecDataPipeline


# =====================================================================
# 1. MÔ HÌNH RANKING DCN (DEEP & CROSS NETWORK)
# =====================================================================
class FoodRankingModel(tfrs.models.Model):
    """
    Mô hình Ranking dựa trên kiến trúc Deep & Cross Network (DCN) kế thừa từ `tfrs.models.Model`.
    Dự đoán xác suất người dùng đặt món (CVR) từ bộ đặc trưng kết hợp (User + Context + Food).
    """

    def __init__(
        self,
        preprocessing_layers: Dict[str, tf.keras.layers.Layer],
        embedding_dims: Dict[str, int] = EMBEDDING_DIMS,
        num_cross_layers: int = 3,
        deep_layer_sizes: Tuple[int, ...] = (128, 64),
        dcn_mode: str = "parallel",
        dropout_rate: float = 0.2,
        name: str = "food_ranking_dcn_model",
    ) -> None:
        super().__init__(name=name)
        if dcn_mode not in ("parallel", "stacked"):
            raise ValueError("dcn_mode phải là 'parallel' hoặc 'stacked'.")
        self.dcn_mode = dcn_mode

        # -----------------------------------------------------------------
        # A. NHÚNG TRỰC TIẾP CÁC LỚP PREPROCESSING ĐÃ ADAPT TRÊN TẬP TRAIN
        # -----------------------------------------------------------------
        # User & Context preprocessing
        self.user_id_lookup = preprocessing_layers["user_id_lookup"]
        self.age_group_lookup = preprocessing_layers["age_group_lookup"]
        self.preferred_taste_lookup = preprocessing_layers["preferred_taste_lookup"]
        self.time_of_day_lookup = preprocessing_layers["time_of_day_lookup"]

        # Food preprocessing
        self.food_id_lookup = preprocessing_layers["food_id_lookup"]
        self.category_lookup = preprocessing_layers["category_lookup"]
        self.spicy_level_lookup = preprocessing_layers["spicy_level_lookup"]
        self.price_norm = preprocessing_layers["price_norm"]
        self.price_discretizer = preprocessing_layers["price_discretizer"]
        self.name_vectorizer = preprocessing_layers["name_vectorizer"]
        self.tags_vectorizer = preprocessing_layers["tags_vectorizer"]

        # -----------------------------------------------------------------
        # B. CÁC LỚP EMBEDDING CHO USER, CONTEXT & FOOD
        # -----------------------------------------------------------------
        self.user_id_embedding = tf.keras.layers.Embedding(
            input_dim=self.user_id_lookup.vocabulary_size(),
            output_dim=embedding_dims["user_id"],
            name="rank_user_id_emb",
        )
        self.age_group_embedding = tf.keras.layers.Embedding(
            input_dim=self.age_group_lookup.vocabulary_size(),
            output_dim=embedding_dims["age_group"],
            name="rank_age_group_emb",
        )
        self.preferred_taste_embedding = tf.keras.layers.Embedding(
            input_dim=self.preferred_taste_lookup.vocabulary_size(),
            output_dim=embedding_dims["preferred_taste"],
            name="rank_preferred_taste_emb",
        )
        self.time_of_day_embedding = tf.keras.layers.Embedding(
            input_dim=self.time_of_day_lookup.vocabulary_size(),
            output_dim=embedding_dims["time_of_day"],
            name="rank_time_of_day_emb",
        )

        self.food_id_embedding = tf.keras.layers.Embedding(
            input_dim=self.food_id_lookup.vocabulary_size(),
            output_dim=embedding_dims["food_id"],
            name="rank_food_id_emb",
        )
        self.category_embedding = tf.keras.layers.Embedding(
            input_dim=self.category_lookup.vocabulary_size(),
            output_dim=embedding_dims["category"],
            name="rank_category_emb",
        )
        self.spicy_level_embedding = tf.keras.layers.Embedding(
            input_dim=self.spicy_level_lookup.vocabulary_size(),
            output_dim=embedding_dims["spicy_level"],
            name="rank_spicy_level_emb",
        )

        num_price_buckets = len(self.price_discretizer.bin_boundaries) + 1
        self.price_bucket_embedding = tf.keras.layers.Embedding(
            input_dim=num_price_buckets + 1,
            output_dim=embedding_dims["price_bucket"],
            name="rank_price_bucket_emb",
        )

        self.name_token_embedding = tf.keras.layers.Embedding(
            input_dim=self.name_vectorizer.vocabulary_size(),
            output_dim=embedding_dims["name_text"],
            mask_zero=True,
            name="rank_name_token_emb",
        )
        self.name_pooling = tf.keras.layers.GlobalAveragePooling1D(
            name="rank_name_pooling"
        )

        self.tags_token_embedding = tf.keras.layers.Embedding(
            input_dim=self.tags_vectorizer.vocabulary_size(),
            output_dim=embedding_dims["tags_text"],
            mask_zero=True,
            name="rank_tags_token_emb",
        )
        self.tags_pooling = tf.keras.layers.GlobalAveragePooling1D(
            name="rank_tags_pooling"
        )

        # -----------------------------------------------------------------
        # C. KIẾN TRÚC DEEP & CROSS NETWORK (DCN)
        # -----------------------------------------------------------------
        # 1. Cross Network: Học tự động các tương tác đặc trưng bậc cao (Explicit Feature Crossing)
        # như (preferred_taste == 'cay' x spicy_level >= 2) hoặc (time_of_day x category)
        self.cross_layers: List[tfrs.layers.dcn.Cross] = [
            tfrs.layers.dcn.Cross(
                projection_dim=None,
                kernel_initializer="glorot_uniform",
                name=f"dcn_cross_layer_{i + 1}",
            )
            for i in range(num_cross_layers)
        ]

        # 2. Deep Network (MLP): Học tương tác phi tuyến bậc cao (Implicit Feature Interactions)
        deep_layers: List[tf.keras.layers.Layer] = []
        for idx, units in enumerate(deep_layer_sizes, start=1):
            deep_layers.append(
                tf.keras.layers.Dense(
                    units,
                    activation="relu",
                    kernel_regularizer=tf.keras.regularizers.l2(1e-5),
                    name=f"dcn_deep_dense_{idx}",
                )
            )
            deep_layers.append(
                tf.keras.layers.BatchNormalization(name=f"dcn_deep_bn_{idx}")
            )
            if dropout_rate > 0.0:
                deep_layers.append(
                    tf.keras.layers.Dropout(
                        dropout_rate, name=f"dcn_deep_dropout_{idx}"
                    )
                )
        self.deep_network = tf.keras.Sequential(deep_layers, name="dcn_deep_mlp")

        # 3. Output Head: Hợp nhất và dự đoán xác suất đặt món qua Sigmoid
        self.final_hidden = tf.keras.layers.Dense(
            32, activation="relu", name="dcn_fusion_dense"
        )
        self.output_prob_layer = tf.keras.layers.Dense(
            1, activation="sigmoid", name="order_probability"
        )

        # -----------------------------------------------------------------
        # D. RANKING TASK, LOSS & METRICS
        # -----------------------------------------------------------------
        self.task: tf.keras.layers.Layer = tfrs.tasks.Ranking(
            loss=tf.keras.losses.BinaryCrossentropy(from_logits=False),
            metrics=[
                tf.keras.metrics.AUC(name="auc"),
                tf.keras.metrics.BinaryAccuracy(name="binary_accuracy"),
            ],
        )

    def _encode_all_features(self, inputs: Dict[str, tf.Tensor]) -> tf.Tensor:
        """
        Biến đổi toàn bộ đặc trưng thô (User + Context + Food) thành 1 vector ghép nối duy nhất `x0`
        có kích thước 32+8+8+8 + 32+16+8+1+8+16+16 = 153 chiều.
        """
        # 1. Đặc trưng User & Context
        user_emb = self.user_id_embedding(self.user_id_lookup(inputs["user_id"]))
        age_emb = self.age_group_embedding(self.age_group_lookup(inputs["age_group"]))
        taste_emb = self.preferred_taste_embedding(
            self.preferred_taste_lookup(inputs["preferred_taste"])
        )
        time_emb = self.time_of_day_embedding(
            self.time_of_day_lookup(inputs["time_of_day"])
        )

        # 2. Đặc trưng Food
        food_emb = self.food_id_embedding(self.food_id_lookup(inputs["food_id"]))
        cat_emb = self.category_embedding(self.category_lookup(inputs["category"]))
        spicy_emb = self.spicy_level_embedding(
            self.spicy_level_lookup(inputs["spicy_level"])
        )

        price_float = tf.cast(inputs["price"], tf.float32)
        price_normalized = tf.reshape(self.price_norm(price_float), (-1, 1))
        price_bucket_emb = self.price_bucket_embedding(
            self.price_discretizer(price_float)
        )

        name_tokens = self.name_vectorizer(inputs["name"])
        name_emb = self.name_pooling(self.name_token_embedding(name_tokens))

        tags_tokens = self.tags_vectorizer(inputs["tags"])
        tags_emb = self.tags_pooling(self.tags_token_embedding(tags_tokens))

        # 3. Ghép nối tất cả thành vector duy nhất x0
        x0 = tf.concat(
            [
                user_emb,
                age_emb,
                taste_emb,
                time_emb,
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
        return x0

    def call(
        self, inputs: Dict[str, tf.Tensor], training: bool = False
    ) -> tf.Tensor:
        x0 = self._encode_all_features(inputs)

        # Lan truyền qua chuỗi các lớp tfrs.layers.dcn.Cross
        x_cross = x0
        for cross_layer in self.cross_layers:
            x_cross = cross_layer(x0, x_cross)

        if self.dcn_mode == "parallel":
            # Cấu trúc song song (Parallel DCN): Nhánh Cross và nhánh Deep chạy độc lập từ x0
            x_deep = self.deep_network(x0, training=training)
            combined = tf.concat([x_cross, x_deep], axis=-1)
        else:
            # Cấu trúc tuần tự (Stacked DCN): Đầu ra của Cross đi tiếp vào mạng Deep
            combined = self.deep_network(x_cross, training=training)

        hidden = self.final_hidden(combined)
        return self.output_prob_layer(hidden)

    def compute_loss(
        self,
        features: Dict[str, tf.Tensor],
        training: bool = False,
    ) -> tf.Tensor:
        labels = tf.reshape(tf.cast(features["label"], tf.float32), (-1, 1))
        # Chỉ truyền 10 đặc trưng đầu vào (loại bỏ 'label') để SavedModel trace đúng
        # input signature phục vụ suy luận (inference) không cần 'label'
        model_inputs = {k: v for k, v in features.items() if k != "label"}
        predictions = self(model_inputs, training=training)
        return self.task(labels=labels, predictions=predictions)


# =====================================================================
# 2. ĐÓNG GÓI & LƯU SAVEDMODEL CHO RANKING MODEL
# =====================================================================
def export_ranking_saved_model(
    ranking_model: FoodRankingModel,
    export_dir: Path | str,
) -> None:
    """
    Trace chữ ký đầu vào (10 trường User + Context + Food) và xuất `FoodRankingModel`
    ra thư mục `saved_models/ranking_model`.
    """
    export_path = Path(export_dir)
    os.makedirs(export_path.parent, exist_ok=True)

    sample_input = {
        "user_id": tf.constant(["U0001"], dtype=tf.string),
        "age_group": tf.constant(["18-24"], dtype=tf.string),
        "preferred_taste": tf.constant(["cay"], dtype=tf.string),
        "time_of_day": tf.constant(["morning"], dtype=tf.string),
        "food_id": tf.constant(["F004"], dtype=tf.string),
        "name": tf.constant(["Phở bò cay Tứ Xuyên"], dtype=tf.string),
        "category": tf.constant(["pho"], dtype=tf.string),
        "price": tf.constant([60000.0], dtype=tf.float32),
        "spicy_level": tf.constant([3], dtype=tf.int64),
        "tags": tf.constant(["cay,nong,bua_sang,dam_da"], dtype=tf.string),
    }
    _ = ranking_model(sample_input, training=False)

    tf.saved_model.save(ranking_model, str(export_path))


# =====================================================================
# 3. LUỒNG HUẤN LUYỆN, ĐÁNH GIÁ & LƯU MÔ HÌNH RANKING
# =====================================================================
def train_and_evaluate_ranking(
    data_dir: Path | str = PROJECT_ROOT / "data",
    export_dir: Path | str = PROJECT_ROOT / "saved_models" / "ranking_model",
    epochs: int = 15,
    learning_rate: float = 0.002,
    batch_size: int = 256,
    dcn_mode: str = "parallel",
    random_seed: int = 42,
) -> Tuple[FoodRankingModel, Dict[str, float]]:
    """
    Luồng thực thi chuẩn cho Giai đoạn 2 (Ranking DCN):
    1. Khởi tạo `FoodRecDataPipeline` (chia Train/Test theo thời gian, adapt Preprocessing trên Train).
    2. Xây dựng `FoodRankingModel` (kiến trúc Deep & Cross Network).
    3. Huấn luyện (`model.fit`) trên `ranking_train_ds` và đánh giá (`model.evaluate`)
       trên `ranking_test_ds` với các chỉ số `AUC`, `BinaryAccuracy`, `loss`.
    4. Lưu `SavedModel` ra thư mục `saved_models/ranking_model`.
    """
    tf.keras.utils.set_random_seed(random_seed)

    pipeline = FoodRecDataPipeline(
        data_dir=data_dir,
        ranking_batch_size=batch_size,
        random_seed=random_seed,
    ).setup()

    ranking_train_ds, ranking_test_ds = pipeline.get_ranking_datasets()

    ranking_model = FoodRankingModel(
        preprocessing_layers=pipeline.preprocessing_layers,
        num_cross_layers=3,
        deep_layer_sizes=(128, 64),
        dcn_mode=dcn_mode,
        dropout_rate=0.2,
    )
    ranking_model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate)
    )

    print(
        f"\n[BẮT ĐẦU HUẤN LUYỆN MÔ HÌNH RANKING DCN ({dcn_mode.upper()}, {epochs} EPOCHS)]..."
    )
    ranking_model.fit(
        ranking_train_ds,
        epochs=epochs,
        verbose=1,
    )

    print("\n[ĐÁNH GIÁ MÔ HÌNH RANKING TRÊN TẬP TEST (TIME-BASED SPLIT)]...")
    eval_metrics = ranking_model.evaluate(
        ranking_test_ds, return_dict=True, verbose=1
    )
    print("\nKết quả Metrics của Ranking Model trên tập Test:")
    for k, v in eval_metrics.items():
        print(f" - {k:<32}: {v:.4f}")

    print(f"\n[LƯU RANKING SAVEDMODEL -> {export_dir}]...")
    export_ranking_saved_model(ranking_model=ranking_model, export_dir=export_dir)
    print("[OK] Đã lưu thành công SavedModel của Ranking Model!")

    return ranking_model, eval_metrics


if __name__ == "__main__":
    train_and_evaluate_ranking()
