"""
Script sinh dữ liệu giả lập (Synthetic Data Generator) có quy luật thực tế
cho hệ thống gợi ý đồ ăn 2 giai đoạn (Retrieval + Ranking) với TensorFlow Recommenders.

Quy luật (Latent Patterns) được thiết kế để mô hình TFRS học được:
1. Context Time-of-Day:
   - Buổi sáng (05:00 - 10:59): Ưu tiên Phở, Bánh mì, Xôi (`pho`, `banh_mi`, `xoi`).
   - Buổi trưa (11:00 - 14:59): Ưu tiên Cơm, Bún (`com`, `bun`).
   - Buổi chiều (15:00 - 17:59): Ưu tiên Đồ ăn vặt, Bánh mì, Bún (`an_vat`, `banh_mi`, `bun`).
   - Buổi tối & đêm khuya (18:00 - 04:59): Ưu tiên Lẩu, Nướng, Đồ ăn vặt (`lau`, `nuong`, `an_vat`).
2. User Taste vs. Item Attributes:
   - User có `preferred_taste == 'cay'` có xác suất chọn & đặt món có `spicy_level >= 2` cao vượt trội.
   - User có `preferred_taste` là `ngot`, `thanh_dam`, `beo` có xác suất tương tác và chuyển đổi
     thành `order` cao hơn rõ rệt khi món ăn có `tags` khớp với khẩu vị và đúng nhóm tuổi (`age_group`).
3. Funnel & Class Balance cho bài toán Ranking:
   - Tỷ lệ `order` được kiểm soát trong khoảng 15% - 25% tổng lượng tương tác (~20%).
"""

from __future__ import annotations

import csv
import os
import random
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Tuple


RANDOM_SEED = 42
NUM_USERS = 600
NUM_INTERACTIONS = 10_000


def get_food_catalog() -> List[Dict[str, Any]]:
    """Khởi tạo danh mục 55 món ăn thực tế tại Việt Nam với đầy đủ thuộc tính."""
    catalog = [
        # --- NHÓM BUỔI SÁNG (Phở, Bánh mì, Xôi) ---
        ("Phở bò tái nạm", "pho", 45000, 1, "thanh_dam,truyen_thong,nong,bua_sang"),
        ("Phở bò sốt vang", "pho", 55000, 1, "beo,nong,bua_sang,dam_da"),
        ("Phở gà ta lá chanh", "pho", 45000, 0, "thanh_dam,it_calo,nong,bua_sang"),
        ("Phở bò cay Tứ Xuyên", "pho", 60000, 3, "cay,nong,bua_sang,dam_da"),
        ("Phở cuốn Hà Nội", "pho", 40000, 0, "thanh_dam,healthy,it_calo,bua_sang"),
        ("Bánh mì thịt nguội pate", "banh_mi", 25000, 1, "beo,tien_loi,bua_sang"),
        ("Bánh mì heo quay da giòn", "banh_mi", 30000, 1, "beo,gion,bua_sang"),
        ("Bánh mì gà xé sốt cay", "banh_mi", 28000, 2, "cay,tien_loi,bua_sang"),
        ("Bánh mì chảo bò né trứng ốp", "banh_mi", 50000, 1, "beo,nong,bua_sang,giau_dam"),
        ("Bánh mì que cay Hải Phòng", "banh_mi", 20000, 3, "cay,gion,bua_sang,an_vat"),
        ("Bánh mì chay rau củ thanh đạm", "banh_mi", 22000, 0, "thanh_dam,healthy,chay,bua_sang"),
        ("Xôi xéo hành phi mỡ gà", "xoi", 25000, 0, "beo,truyen_thong,bua_sang,no_lau"),
        ("Xôi gà xé nấm hương", "xoi", 35000, 0, "beo,no_lau,bua_sang"),
        ("Xôi sườn cay đậm vị", "xoi", 40000, 2, "cay,no_lau,bua_sang,dam_da"),
        ("Xôi xoài cốt dừa Thái Lan", "xoi", 38000, 0, "ngot,beo,bua_sang,trang_mieng"),
        ("Xôi bắp đậu xanh đường", "xoi", 20000, 0, "ngot,thanh_dam,bua_sang"),

        # --- NHÓM BUỔI TRƯA (Cơm, Bún) ---
        ("Cơm tấm sườn bì chả", "com", 50000, 1, "beo,no_lau,bua_trua,giau_dam"),
        ("Cơm gà xối mỡ sốt mật ong", "com", 48000, 0, "ngot,beo,gion,bua_trua"),
        ("Cơm gà Hải Nam luộc thanh vị", "com", 52000, 0, "thanh_dam,healthy,bua_trua"),
        ("Cơm bò lúc lắc tiêu đen", "com", 65000, 2, "cay,giau_dam,bua_trua"),
        ("Cơm gà xào sả ớt siêu cay", "com", 45000, 3, "cay,no_lau,bua_trua,dam_da"),
        ("Cơm gạo lứt ức gà áp chảo", "com", 55000, 0, "thanh_dam,healthy,it_calo,bua_trua"),
        ("Cơm sườn xào chua ngọt", "com", 48000, 0, "ngot,no_lau,bua_trua"),
        ("Cơm cá hồi sốt Teriyaki", "com", 75000, 0, "ngot,thanh_dam,healthy,bua_trua"),
        ("Cơm rang dưa bò", "com", 45000, 1, "beo,no_lau,bua_trua"),
        ("Bún bò Huế đặc biệt", "bun", 55000, 3, "cay,nong,dam_da,bua_trua"),
        ("Bún chả Hà Nội truyền thống", "bun", 50000, 1, "ngot,beo,truyen_thong,bua_trua"),
        ("Bún riêu cua đồng sườn sụn", "bun", 48000, 1, "thanh_dam,nong,truyen_thong,bua_trua"),
        ("Bún thái hải sản chua cay", "bun", 60000, 3, "cay,hai_san,nong,bua_trua"),
        ("Bún thịt nướng chả giò", "bun", 45000, 1, "ngot,beo,bua_trua"),
        ("Bún mọc sườn non thanh mát", "bun", 45000, 0, "thanh_dam,it_calo,bua_trua"),
        ("Bún đậu mắm tôm thập cẩm", "bun", 55000, 1, "beo,dam_da,bua_trua"),
        ("Bún cá cay Hải Phòng", "bun", 48000, 2, "cay,hai_san,bua_trua"),

        # --- NHÓM BUỔI TỐI & ĐÊM KHUYA (Lẩu, Nướng, Đồ ăn vặt) ---
        ("Lẩu Thái Tomyum hải sản", "lau", 220000, 3, "cay,hai_san,nong,bua_toi,nhom"),
        ("Lẩu bò nhúng dấm", "lau", 250000, 1, "thanh_dam,nong,bua_toi,nhom"),
        ("Lẩu gà lá é Phú Yên", "lau", 200000, 2, "cay,thanh_dam,nong,bua_toi"),
        ("Lẩu nấm thiên nhiên chay", "lau", 180000, 0, "thanh_dam,healthy,chay,bua_toi"),
        ("Lẩu kim chi Hàn Quốc ba chỉ bò", "lau", 190000, 3, "cay,beo,nong,bua_toi"),
        ("Lẩu riêu cua bắp bò sườn sụn", "lau", 230000, 1, "beo,truyen_thong,nong,bua_toi"),
        ("Ba chỉ bò Mỹ nướng sốt phô mai", "nuong", 150000, 0, "beo,pho_mai,bua_toi,dem_khuya"),
        ("Sườn heo nướng mật ong BBQ", "nuong", 140000, 0, "ngot,beo,bua_toi"),
        ("Bạch tuộc nướng sa tế siêu cay", "nuong", 130000, 3, "cay,hai_san,bua_toi,dem_khuya"),
        ("Chân gà nướng muối ớt", "nuong", 85000, 3, "cay,an_vat,bua_toi,dem_khuya"),
        ("Lòng bò nướng Hàn Quốc", "nuong", 160000, 2, "cay,beo,bua_toi,dem_khuya"),
        ("Gà nướng lu xôi cháy", "nuong", 170000, 1, "beo,gion,bua_toi"),
        ("Cá lóc nướng trui cuốn rau sống", "nuong", 145000, 1, "thanh_dam,healthy,bua_toi"),
        ("Gà rán sốt cay Hàn Quốc", "an_vat", 65000, 2, "cay,gion,an_vat,dem_khuya"),
        ("Gà rán lắc phô mai tuyết", "an_vat", 65000, 0, "beo,ngot,pho_mai,an_vat,dem_khuya"),
        ("Tokbokki phô mai cay nồng", "an_vat", 55000, 3, "cay,beo,pho_mai,an_vat,dem_khuya"),
        ("Khoai tây chiên sốt bơ tỏi", "an_vat", 35000, 0, "beo,gion,an_vat,dem_khuya"),
        ("Chè khúc bạch hạnh nhân", "an_vat", 35000, 0, "ngot,thanh_dam,trang_mieng,an_vat"),
        ("Trà sữa trân châu đường đen kem trứng", "an_vat", 45000, 0, "ngot,beo,an_vat"),
        ("Xoài lắc muối ớt cay", "an_vat", 30000, 2, "cay,ngot,an_vat"),
        ("Salad ức gà sốt mè rang", "an_vat", 50000, 0, "thanh_dam,healthy,it_calo,bua_toi"),
        ("Nem chua rán Hà Nội sốt tương ớt", "an_vat", 40000, 2, "cay,beo,gion,an_vat,dem_khuya"),
    ]

    food_rows = []
    for idx, (name, category, price, spicy_level, tags) in enumerate(catalog, start=1):
        food_rows.append(
            {
                "food_id": f"F{idx:03d}",
                "name": name,
                "category": category,
                "price": int(price),
                "spicy_level": int(spicy_level),
                "tags": tags,
            }
        )
    return food_rows


def generate_users(rng: random.Random, num_users: int) -> List[Dict[str, str]]:
    """
    Sinh bảng `users` với phân phối khẩu vị phụ thuộc thực tế vào nhóm tuổi:
    - Gen Z (18-24) và Young Adult (25-34) chuộng vị cay & béo/ngọt hơn.
    - Nhóm 35-44 và 45+ chuộng vị thanh đạm hơn.
    """
    age_groups = ["18-24", "25-34", "35-44", "45+"]
    age_probs = [0.35, 0.40, 0.17, 0.08]

    taste_by_age = {
        "18-24": (["cay", "ngot", "beo", "thanh_dam"], [0.40, 0.25, 0.25, 0.10]),
        "25-34": (["cay", "beo", "thanh_dam", "ngot"], [0.35, 0.25, 0.22, 0.18]),
        "35-44": (["thanh_dam", "cay", "beo", "ngot"], [0.45, 0.22, 0.18, 0.15]),
        "45+": (["thanh_dam", "ngot", "beo", "cay"], [0.65, 0.15, 0.12, 0.08]),
    }

    users = []
    sampled_ages = rng.choices(age_groups, weights=age_probs, k=num_users)
    for idx, age_grp in enumerate(sampled_ages, start=1):
        tastes, probs = taste_by_age[age_grp]
        pref_taste = rng.choices(tastes, weights=probs, k=1)[0]
        users.append(
            {
                "user_id": f"U{idx:04d}",
                "age_group": age_grp,
                "preferred_taste": pref_taste,
            }
        )
    return users


def get_time_slot(hour: int) -> str:
    """Phân loại khung giờ trong ngày."""
    if 5 <= hour <= 10:
        return "morning"       # 05:00 - 10:59
    if 11 <= hour <= 14:
        return "lunch"         # 11:00 - 14:59
    if 15 <= hour <= 17:
        return "afternoon"     # 15:00 - 17:59
    return "evening_late"      # 18:00 - 04:59


def compute_item_weights_for_context(
    food_rows: List[Dict[str, Any]],
    preferred_taste: str,
    age_group: str,
    time_slot: str,
) -> Tuple[List[float], List[float]]:
    """
    Tính trọng số chọn món (Retrieval affinity) và điểm khớp sở thích (Ranking affinity)
    dựa trên ngữ cảnh thời gian và hồ sơ người dùng.
    """
    combined_weights: List[float] = []
    affinity_scores: List[float] = []

    for item in food_rows:
        cat = item["category"]
        spicy = item["spicy_level"]
        item_tags = item["tags"].split(",")

        # 1. Trọng số theo khung giờ (Time-of-Day Pattern)
        if time_slot == "morning":
            if cat in ("pho", "banh_mi", "xoi"):
                t_w = 12.0
            elif cat in ("com", "bun"):
                t_w = 1.2
            else:
                t_w = 0.15
        elif time_slot == "lunch":
            if cat in ("com", "bun"):
                t_w = 12.0
            elif cat in ("pho", "banh_mi"):
                t_w = 1.5
            elif cat == "an_vat":
                t_w = 1.2
            else:
                t_w = 0.25
        elif time_slot == "afternoon":
            if cat == "an_vat":
                t_w = 9.0
            elif cat in ("banh_mi", "bun"):
                t_w = 3.5
            else:
                t_w = 0.6
        else:  # evening_late
            if cat in ("lau", "nuong", "an_vat"):
                t_w = 12.0
            elif cat in ("com", "bun", "pho"):
                t_w = 1.3
            else:
                t_w = 0.4

        # 2. Trọng số theo Khẩu vị (Taste Affinity Pattern)
        taste_w = 1.0
        affinity = 0.0

        if preferred_taste == "cay":
            if spicy >= 2:
                taste_w = 6.5 if spicy == 3 else 4.8
                affinity += 1.5
            elif spicy == 1:
                taste_w = 1.0
                affinity -= 0.2
            else:
                taste_w = 0.35
                affinity -= 0.8
        else:
            if preferred_taste in item_tags:
                taste_w = 5.2
                affinity += 1.4
            else:
                taste_w = 0.85
                affinity -= 0.3

            if preferred_taste == "thanh_dam" and spicy >= 2:
                taste_w *= 0.25
                affinity -= 0.9

        # 3. Yếu tố nhóm tuổi (Age Group Signal)
        if age_group in ("35-44", "45+") and ("healthy" in item_tags or "truyen_thong" in item_tags):
            taste_w *= 1.5
            affinity += 0.4
        elif age_group == "18-24" and ("pho_mai" in item_tags or "an_vat" in item_tags):
            taste_w *= 1.5
            affinity += 0.4

        combined_weights.append(t_w * taste_w)
        affinity_scores.append(affinity)

    return combined_weights, affinity_scores


def generate_interactions(
    rng: random.Random,
    users: List[Dict[str, str]],
    food_rows: List[Dict[str, Any]],
    num_interactions: int,
) -> List[Dict[str, Any]]:
    """
    Sinh 10.000 dòng tương tác (view, add_to_cart, order) theo phân phối thời gian
    và sở thích cá nhân hóa. Đảm bảo tỷ lệ `order` nằm trong ngưỡng 15% - 25% (~20%).
    """
    hours = list(range(24))
    hour_weights = [
        0.015, 0.010, 0.005, 0.003, 0.003,          # 00h - 04h (khuya)
        0.010, 0.035, 0.075, 0.085, 0.055, 0.030,   # 05h - 10h (bữa sáng)
        0.095, 0.115, 0.065, 0.025,                 # 11h - 14h (bữa trưa)
        0.025, 0.030, 0.035,                        # 15h - 17h (bữa xế)
        0.070, 0.090, 0.065, 0.035, 0.024,          # 18h - 22h (bữa tối)
        0.020                                       # 23h (đêm khuya)
    ]

    tastes = ["cay", "ngot", "thanh_dam", "beo"]
    age_groups = ["18-24", "25-34", "35-44", "45+"]
    slots = ["morning", "lunch", "afternoon", "evening_late"]

    cache_weights: Dict[Tuple[str, str, str], Tuple[List[float], List[float]]] = {}
    for taste in tastes:
        for age_grp in age_groups:
            for slot in slots:
                cache_weights[(taste, age_grp, slot)] = compute_item_weights_for_context(
                    food_rows, taste, age_grp, slot
                )

    user_activity_weights = [rng.paretovariate(2.5) + 1.0 for _ in range(len(users))]
    sampled_users = rng.choices(users, weights=user_activity_weights, k=num_interactions)
    sampled_hours = rng.choices(hours, weights=hour_weights, k=num_interactions)

    base_date = datetime(2026, 10, 1, 0, 0, 0)
    food_indices = list(range(len(food_rows)))

    interactions: List[Dict[str, Any]] = []
    for idx in range(num_interactions):
        user_row = sampled_users[idx]
        user_id = user_row["user_id"]
        taste = user_row["preferred_taste"]
        age_grp = user_row["age_group"]

        hour = sampled_hours[idx]
        slot = get_time_slot(hour)

        weights, affinity_scores = cache_weights[(taste, age_grp, slot)]
        f_idx = rng.choices(food_indices, weights=weights, k=1)[0]

        food_item = food_rows[f_idx]
        food_id = food_item["food_id"]
        affinity = affinity_scores[f_idx]
        item_spicy = food_item["spicy_level"]

        if taste == "cay" and item_spicy >= 2:
            p_order = 0.26
            p_cart = 0.28
        elif affinity >= 1.0:
            p_order = 0.23
            p_cart = 0.27
        elif affinity >= 0.0:
            p_order = 0.14
            p_cart = 0.22
        else:
            p_order = 0.06
            p_cart = 0.14

        p_view = 1.0 - p_order - p_cart
        event_type = rng.choices(
            ["view", "add_to_cart", "order"], weights=[p_view, p_cart, p_order], k=1
        )[0]

        dt = base_date + timedelta(
            days=rng.randint(0, 29),
            hours=hour,
            minutes=rng.randint(0, 59),
            seconds=rng.randint(0, 59),
        )
        timestamp_int = int(dt.timestamp())

        interactions.append(
            {
                "user_id": user_id,
                "food_id": food_id,
                "event_type": event_type,
                "timestamp": timestamp_int,
            }
        )

    interactions.sort(key=lambda x: x["timestamp"])
    return interactions


def write_csv(file_path: Path, fieldnames: List[str], rows: List[Dict[str, Any]]) -> None:
    """Ghi danh sách dict ra file CSV chuẩn UTF-8."""
    with open(file_path, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def print_sanity_check(
    users: List[Dict[str, str]],
    food_rows: List[Dict[str, Any]],
    interactions: List[Dict[str, Any]],
) -> None:
    """In báo cáo kiểm chứng các quy luật thống kê của bộ dữ liệu vừa tạo."""
    user_map = {u["user_id"]: u for u in users}
    food_map = {f["food_id"]: f for f in food_rows}

    print("=" * 74)
    print("BÁO CÁO KIỂM CHỨNG CHẤT LƯỢNG DỮ LIỆU GIẢ LẬP (DATA SANITY CHECK)")
    print("=" * 74)
    print(f"- Tổng số Users        : {len(users):,}")
    print(f"- Tổng số Food Items   : {len(food_rows):,}")
    print(f"- Tổng số Interactions : {len(interactions):,}")

    # 1. Kiểm tra tỷ lệ event_type
    event_counts = Counter(r["event_type"] for r in interactions)
    total = len(interactions)
    print("\n1. Phân bố Event Type (Mục tiêu `order`: 15% - 25%):")
    for ev in ["view", "add_to_cart", "order"]:
        cnt = event_counts[ev]
        print(f"   - {ev:<12}: {cnt:>5,} dòng ({cnt / total * 100:.2f}%)")

    # 2. Kiểm tra quy luật thời gian (Time-of-day vs Category)
    slot_cats: Dict[str, Counter] = {
        "morning": Counter(),
        "lunch": Counter(),
        "evening_late": Counter(),
    }
    for r in interactions:
        hr = datetime.fromtimestamp(r["timestamp"]).hour
        slot = get_time_slot(hr)
        if slot in slot_cats:
            cat = food_map[r["food_id"]]["category"]
            slot_cats[slot][cat] += 1

    print("\n2. Quy luật Thời gian (Top 3 Category theo từng buổi):")
    for slot_name, label in [
        ("morning", "Buổi sáng (05h-10h)"),
        ("lunch", "Buổi trưa (11h-14h)"),
        ("evening_late", "Buổi tối & khuya (18h-04h)"),
    ]:
        c = slot_cats[slot_name]
        s_tot = sum(c.values())
        top3 = c.most_common(3)
        cats_str = ", ".join([f"{cat} ({cnt / s_tot * 100:.1f}%)" for cat, cnt in top3])
        print(f"   - {label:<27}: {cats_str}")

    # 3. Kiểm tra quy luật Khẩu vị Cay vs Spicy Level >= 2
    spicy_user_orders = []
    other_user_orders = []
    for r in interactions:
        if r["event_type"] == "order":
            u = user_map[r["user_id"]]
            f = food_map[r["food_id"]]
            is_spicy_food = 1 if f["spicy_level"] >= 2 else 0
            if u["preferred_taste"] == "cay":
                spicy_user_orders.append(is_spicy_food)
            else:
                other_user_orders.append(is_spicy_food)

    pct_spicy_users = sum(spicy_user_orders) / len(spicy_user_orders) * 100
    pct_other_users = sum(other_user_orders) / len(other_user_orders) * 100

    print("\n3. Quy luật Khẩu vị Cay (`preferred_taste == 'cay'` vs `spicy_level >= 2`):")
    print(
        f"   - Tỷ lệ đặt món cay (spicy_level >= 2) của User thích CAY  : {pct_spicy_users:.2f}%"
    )
    print(
        f"   - Tỷ lệ đặt món cay (spicy_level >= 2) của User nhóm KHÁC : {pct_other_users:.2f}%"
    )
    print("=" * 74)


def main() -> None:
    rng = random.Random(RANDOM_SEED)

    project_root = Path(__file__).resolve().parent.parent
    data_dir = project_root / "data"
    os.makedirs(data_dir, exist_ok=True)

    food_rows = get_food_catalog()
    users = generate_users(rng, NUM_USERS)
    interactions = generate_interactions(rng, users, food_rows, NUM_INTERACTIONS)

    users_path = data_dir / "users.csv"
    food_path = data_dir / "food_items.csv"
    interactions_path = data_dir / "interactions.csv"

    write_csv(users_path, ["user_id", "age_group", "preferred_taste"], users)
    write_csv(
        food_path,
        ["food_id", "name", "category", "price", "spicy_level", "tags"],
        food_rows,
    )
    write_csv(
        interactions_path,
        ["user_id", "food_id", "event_type", "timestamp"],
        interactions,
    )

    print_sanity_check(users, food_rows, interactions)
    print(f"\nĐã xuất thành công 3 file CSV vào thư mục: {data_dir}")
    print(f" - {users_path.name}")
    print(f" - {food_path.name}")
    print(f" - {interactions_path.name}")


if __name__ == "__main__":
    main()
