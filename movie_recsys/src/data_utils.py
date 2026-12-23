# -*- coding: utf-8 -*-
"""
数据加载、清洗与全局时间切分。

清洗规则：
1. 评分必须为 1~5 的整数；
2. 同一 (user_id, item_id) 若重复出现，仅保留时间最早的一条（保证时间序语义）；
3. 时间戳必须落在数据集官方采集窗口 [1997-09-19, 1998-12-31] 内，
   可过滤掉时钟错误产生的未来时间戳（本份 ml-100k 数据实测无此异常）；
4. 电影 ID、用户 ID 必须在 u.item / u.user 中存在（load_ratings 内校验并报告条数）；
5. 片目同名去重（dedupe_items）：u.item 存在同名不同 ID 的重复条目
   （实测 18 对，如 297/303 均为 Ulee's Gold），按全量评分数保留多数的一条为
   “正身”，其余条目的评分记录归并到正身，再按规则 2 清理归并产生的新重复。
   不去重的后果：系统会把用户刚看过的电影换个 ID 再推荐一遍，
   且重复条目间共同评分者天然极多，相似度被系统性抬高，污染邻居结构。

切分规则（教师方案：全局时间先后 70%/10%/20%）：
- 将全部评分按 timestamp 升序排列（同一时刻按 user_id、item_id 稳定排序），
  前 70% 为训练集，中间 10% 为验证集，最后 20% 为测试集。
- 好处：任何一条训练数据的产生时间都早于验证/测试数据，
  模型不可能“看到未来”，从机制上避免时间维度的数据泄漏。
"""
import pandas as pd
import numpy as np

from config import (U_DATA, U_ITEM, U_USER, U_GENRE, OUT_DIR,
                    TRAIN_RATIO, VALID_RATIO)


def load_ratings(clean=True, valid_user_ids=None, valid_item_ids=None):
    """加载 10 万条评分，返回 DataFrame(user_id,item_id,rating,timestamp,datetime)。

    清洗规则 1~3 与 2'（去重）；规则 4（外键存在性）在传入
    valid_user_ids / valid_item_ids 时执行（由 load_all 提供）。
    """
    df = pd.read_csv(U_DATA, sep="\t", header=None,
                     names=["user_id", "item_id", "rating", "timestamp"])
    df["datetime"] = pd.to_datetime(df["timestamp"], unit="s")
    if not clean:
        return df
    n0 = len(df)
    df = df[df["rating"].between(1, 5)]
    n1 = len(df)
    df = df[df["datetime"].between("1997-09-19", "1998-12-31")]
    n2 = len(df)
    if valid_user_ids is not None:
        df = df[df["user_id"].isin(valid_user_ids)]
    if valid_item_ids is not None:
        df = df[df["item_id"].isin(valid_item_ids)]
    n3 = len(df)   # 规则 4：外键越界剔除后
    # 重复 (user,item) 保留最早一条
    df = (df.sort_values(["timestamp", "user_id", "item_id"], kind="mergesort")
            .drop_duplicates(["user_id", "item_id"], keep="first"))
    n4 = len(df)
    print(f"[清洗] 原始 {n0} 条 -> 评分越界剔除 {n0-n1} -> 时间越界剔除 {n1-n2} "
          f"-> 外键越界剔除(ID不在u.user/u.item) {n2-n3} -> 重复剔除 {n3-n4}，"
          f"剩余 {n4} 条")
    return df.sort_values(["timestamp", "user_id", "item_id"],
                          kind="mergesort").reset_index(drop=True)


def load_items():
    """解析 u.item：movie_id, title, release_date + 19 个类别 0/1 标记。"""
    genre_names = [line.split("|")[0].strip()
                   for line in U_GENRE.read_text(encoding="utf-8", errors="ignore").splitlines()
                   if line.strip()]
    cols = (["item_id", "title", "release_date", "video_release", "imdb_url"]
            + genre_names)
    df = pd.read_csv(U_ITEM, sep="|", header=None, usecols=range(24), names=cols,
                     encoding="latin-1")
    df = df[["item_id", "title", "release_date"] + genre_names].copy()
    df["release_date"] = pd.to_datetime(df["release_date"], format="%d-%b-%Y",
                                        errors="coerce")
    df["year"] = df["release_date"].dt.year
    df[genre_names] = df[genre_names].astype(int)
    return df


def load_users():
    cols = ["user_id", "age", "gender", "occupation", "zip"]
    return pd.read_csv(U_USER, sep="|", header=None, names=cols,
                       encoding="latin-1")


def dedupe_items(ratings, items):
    """清洗规则 5：片目同名归并。

    u.item 存在同名不同 ID 的重复条目（实测 18 对）。每组保留全量评分数
    最多的一条为“正身”（并列取较小 ID，保证确定性），其余 ID 归并过去：
    - 评分记录的 item_id 重映射到正身，再按时间保留最早一条（规则 2 复用）；
    - items 表删除被归并的行。
    返回 (ratings, items, n_merged_groups)。
    """
    counts = ratings.groupby("item_id").size()
    dup = items[items.duplicated("title", keep=False)]
    canon = {}
    for _, g in dup.groupby("title"):
        ids = sorted(int(x) for x in g["item_id"])
        keep = max(ids, key=lambda i: (int(counts.get(i, 0)), -i))
        for i in ids:
            if i != keep:
                canon[i] = keep
    if not canon:
        return ratings, items, 0
    n0 = len(ratings)
    r = ratings.copy()
    r["item_id"] = r["item_id"].replace(canon)
    r = (r.sort_values(["timestamp", "user_id", "item_id"], kind="mergesort")
          .drop_duplicates(["user_id", "item_id"], keep="first")
          .sort_values(["timestamp", "user_id", "item_id"], kind="mergesort")
          .reset_index(drop=True))
    items2 = items[~items["item_id"].isin(canon)].copy()
    print(f"[去重] 片目同名归并 {len(canon)} 条 -> 并入正身组数 "
          f"{dup['title'].nunique()}，评分 {n0} -> {len(r)} 条（归并产生新重复 "
          f"{n0 - len(r)} 条按最早保留）")
    return r, items2, int(dup["title"].nunique())


def load_all():
    """统一数据入口：加载 -> 规则1~4 清洗 -> 规则5 片目归并（在切分之前）。

    所有脚本都应走这里，保证训练/评估/演示见到的是同一套规范 ID。
    """
    items_raw = load_items()
    users = load_users()
    ratings = load_ratings(clean=True,
                           valid_user_ids=set(users["user_id"]),
                           valid_item_ids=set(items_raw["item_id"]))
    ratings, items, n_dup = dedupe_items(ratings, items_raw)
    return ratings, items, users


def time_split(ratings, train_ratio=TRAIN_RATIO, valid_ratio=VALID_RATIO):
    """按全局时间先后切分 train/valid/test，返回三个 DataFrame。"""
    n = len(ratings)
    i_tr = int(n * train_ratio)
    i_va = int(n * (train_ratio + valid_ratio))
    train = ratings.iloc[:i_tr].reset_index(drop=True)
    valid = ratings.iloc[i_tr:i_va].reset_index(drop=True)
    test = ratings.iloc[i_va:].reset_index(drop=True)
    for name, part in [("train", train), ("valid", valid), ("test", test)]:
        print(f"[切分] {name:<5} {len(part):>6} 条  "
              f"时间 {part['datetime'].min()} ~ {part['datetime'].max()}  "
              f"用户 {part['user_id'].nunique():>3}  电影 {part['item_id'].nunique():>4}")
    assert train["datetime"].max() <= valid["datetime"].min(), "训练/验证时间重叠！"
    assert valid["datetime"].max() <= test["datetime"].min(), "验证/测试时间重叠！"
    return train, valid, test


def save_splits(train, valid, test):
    for name, part in [("train", train), ("valid", valid), ("test", test)]:
        part.to_csv(OUT_DIR / f"{name}.csv", index=False)
    print(f"[保存] 三个切分文件已写入 {OUT_DIR}")


if __name__ == "__main__":
    ratings, items, users = load_all()
    print(f"[元数据] 去重后电影 {len(items)} 部，用户 {len(users)} 人，"
          f"类别 {len(items.columns) - 3} 个")
    train, valid, test = time_split(ratings)
    save_splits(train, valid, test)
    # 统计切分后各用户的历史规模（冷启动观察）
    tr_users = set(train["user_id"])
    cold = set(ratings["user_id"]) - tr_users
    print(f"[冷启动] 训练集中无任何交互的用户数: {len(cold)}")
    rel_test = test[test["rating"] >= 4]["user_id"].nunique()
    warm_rel = set(test[test["rating"] >= 4]["user_id"]) & tr_users
    print(f"[评估范围] 测试集中至少有 1 条相关(>=4)评分的用户: {rel_test}，"
          f"其中训练期有交互(可评估)的: {len(warm_rel)}")
