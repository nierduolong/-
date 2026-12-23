# -*- coding: utf-8 -*-
"""
离线评估：对测试集（或验证集）计算 Precision@5 / Recall@5。

协议（与实验要求一致）：
- 相关电影 = 该用户在测试(验证)集中评分 >= 4 的电影；
- 只评价“至少有 1 个相关测试样本，且训练集中有交互记录”的用户；
- 冷启动用户（训练集中无交互，但测试集有相关样本）单独用热门兜底评价并报告；
- 未出现在测试集中的电影不算“不相关”也不参与统计——离线数据无法获知用户
  是否看过，Recall 因此是“在被记录的相关电影中命中了多少”的下界估计。
"""
import numpy as np
import pandas as pd

from config import REL_THRESHOLD, TOP_N, POP_MIN_RATINGS


def relevant_sets(df_eval, rel=REL_THRESHOLD):
    """用户 -> 该时段内评分>=4 的电影集合。"""
    g = df_eval[df_eval["rating"] >= rel].groupby("user_id")["item_id"]
    return {int(u): set(map(int, v)) for u, v in g}


def evaluate(rec_fn, users, rel_map, top_n=TOP_N):
    """
    rec_fn(user_id) -> 有序电影 id 数组（长度 top_n，已按要求过滤）。
    返回指标字典与逐用户明细。
    """
    rows = []
    for u in users:
        rel = rel_map.get(u, set())
        if not rel:
            continue
        recs = rec_fn(u)
        hits = len(set(int(x) for x in recs[:top_n]) & rel)
        rows.append({"user_id": u, "n_relevant": len(rel), "hits": hits,
                     "precision": hits / top_n, "recall": hits / len(rel)})
    detail = pd.DataFrame(rows)
    if detail.empty:
        return {"users": 0}, detail
    metrics = {
        "users": len(detail),
        "precision@5": detail["precision"].mean(),
        "recall@5": detail["recall"].mean(),
        "avg_hits": detail["hits"].mean(),
        "avg_relevant": detail["n_relevant"].mean(),
    }
    return metrics, detail


def coverage(recs_by_user, n_items, top_n=TOP_N):
    """目录覆盖率：所有用户推荐清单去重后的电影数 / 总电影数。

    n_items 必须由调用方传入去重后的真实目录大小（片目归并后不再是 1682）。
    """
    allrec = set()
    for recs in recs_by_user:
        allrec.update(int(x) for x in recs[:top_n])
    return len(allrec) / n_items, len(allrec)


def popularity_rec_fn(pop, seen_by_user):
    """把热门模型包装成 rec_fn：对已有历史的用户过滤掉已交互电影。"""
    def fn(u):
        return pop.top(TOP_N, exclude=seen_by_user.get(u, set()))
    return fn
