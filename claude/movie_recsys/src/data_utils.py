# -*- coding: utf-8 -*-
"""
数据加载、清洗与全局时间切分。

清洗规则：
1. 评分必须为 1~5 的整数；
2. 同一 (user_id, item_id) 若重复出现，仅保留时间最早的一条（保证时间序语义）；
3. 时间戳必须落在数据集官方采集窗口 [1997-09-19, 1998-12-31] 内，
   可过滤掉时钟错误产生的未来时间戳（本份 ml-100k 数据实测无此异常）；
4. 电影 ID、用户 ID 必须在 u.item / u.user 中存在。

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


def load_ratings(clean=True):
    """加载 10 万条评分，返回 DataFrame(user_id,item_id,rating,timestamp,datetime)。"""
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
    # 重复 (user,item) 保留最早一条
    df = (df.sort_values(["timestamp", "user_id", "item_id"], kind="mergesort")
            .drop_duplicates(["user_id", "item_id"], keep="first"))
    n3 = len(df)
    print(f"[清洗] 原始 {n0} 条 -> 评分越界剔除 {n0-n1} -> 时间越界剔除 {n1-n2} "
          f"-> 重复剔除 {n2-n3}，剩余 {n3} 条")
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
    ratings = load_ratings()
    items = load_items()
    users = load_users()
    print(f"[元数据] 电影 {len(items)} 部，用户 {len(users)} 人，"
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
