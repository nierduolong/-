# -*- coding: utf-8 -*-
"""
可解释推荐演示。

推荐函数 recommend(user_id, n) 返回电影名称、推荐得分与可解释的历史偏好依据
（“因为你给《A》《B》打过高分，而它们与《C》的用户群高度相似”）。
新用户 / 无候选用户自动走“满足最少评分人数要求的热门电影”兜底。

运行：
  py -3.10 src/demo.py            # 交互模式：输入用户ID，q 退出
  py -3.10 src/demo.py --demo     # 演示模式：已有用户 / 新用户 / 失效案例
"""
import json
import sys
import numpy as np
import pandas as pd

import data_utils as du
from config import OUT_DIR, TOP_N, POP_MIN_RATINGS, REL_THRESHOLD, N_ITEMS
from models import PopularityRecommender, ItemCFRecommender, RecSystem

SOURCE_LABEL = {
    "cf": "Item-CF",
    "pop_fallback": "热门兜底（冷启动/无候选）",
    "cf+pop_fill": "Item-CF + 热门补齐",
}


def build_system():
    """从已保存的训练切分重建推荐系统（参数来自网格搜索）。

    片目归并的“正身”判定与 run_pipeline 相同（基于全量 u.data 评分数），
    保证 demo 展示的标题/邻居与流水线内部用的是同一套规范 ID。
    """
    ratings_full = du.load_ratings(clean=False)
    train = pd.read_csv(OUT_DIR / "train.csv")
    _, items, _ = du.dedupe_items(ratings_full, du.load_items())
    bp = json.loads((OUT_DIR / "best_params.json").read_text())
    pop = PopularityRecommender(min_n=POP_MIN_RATINGS, rel=REL_THRESHOLD).fit(train)
    cf = ItemCFRecommender(**bp).fit(train)
    cf.tie = pop.scores.reindex(range(1, N_ITEMS + 1)).fillna(0).to_numpy()
    sys_ = RecSystem(pop, cf)
    sys_.bind_history(train)
    return sys_, items, train


class Demo:
    def __init__(self):
        self.sys, self.items, self.train = build_system()
        self.titles = self.items.set_index("item_id")["title"]
        self.genres = self.items.set_index("item_id")[[c for c in self.items.columns
                                                       if c not in ("item_id", "title",
                                                                   "release_date", "year")]]
        self.n_hist = self.train.groupby("user_id").size()

    def hist_genres(self, uid):
        g = self.train[self.train["user_id"] == uid]
        liked = g[g["rating"] >= REL_THRESHOLD]["item_id"]
        if liked.empty:
            return None
        return self.genres.loc[liked].mean()

    def top_genre(self, vec):
        if vec is None:
            return "—"
        return vec.idxmax()

    def recommend(self, uid, n=TOP_N):
        res = self.sys.recommend(uid, n)
        rows = []
        hg = self.hist_genres(uid)
        for i, iid in enumerate(res["ids"]):
            title = self.titles.get(int(iid), f"未知电影#{iid}")
            score = res["scores"][i]
            trig = res["triggers"][i]
            reasons = []
            for j, sim, r in trig:
                reasons.append(f"《{self.titles.get(int(j), j)}》(你打{int(r)}分, "
                               f"相似度{sim:.2f})")
            reason = "；".join(reasons) if reasons else \
                ("用户无历史交互，按热门度推荐" if res["source"] == "pop_fallback"
                 else "热门兜底（满足最少评分人数要求）")
            row_genres = [g for g in self.genres.columns[self.genres.loc[int(iid)] == 1]
                          if g not in ("unknown",)]
            rows.append({"电影": title,
                         "得分": round(float(score), 3) if np.isfinite(score) else None,
                         "类别": "/".join(row_genres[:4]),
                         "推荐依据": reason})
        df = pd.DataFrame(rows)
        meta = {"来源": SOURCE_LABEL[res["source"]],
                "历史评分数": int(self.n_hist.get(uid, 0)),
                "偏好类别": self.top_genre(hg)}
        return df, meta


def show(demo, uid):
    print(f"\n{'='*66}\n用户 {uid} 的 Top-5 推荐")
    df, meta = demo.recommend(uid)
    print(f"  生成方式: {meta['来源']}   历史评分数: {meta['历史评分数']}   "
          f"最强偏好类别: {meta['偏好类别']}")
    print(df.to_string(index=False))


def main():
    demo = Demo()
    if "--demo" in sys.argv:
        print("【场景1】已有用户 71（正常 Item-CF 推荐）")
        show(demo, 71)
        print("\n【场景2】已有用户 405（重度影迷，737 条训练历史）")
        show(demo, 405)
        print("\n【场景3】新用户 9999（无任何历史 -> 热门兜底，且满足最低评分人数）")
        show(demo, 9999)
        # 失效案例：训练有历史但 Item-CF 无候选、被迫兜底的用户
        fallback = [u for u in sorted(demo.sys.seen)
                    if demo.sys.recommend(u, TOP_N)["source"] != "cf"][:1]
        if fallback:
            print(f"\n【场景4】失效案例：有历史但 CF 无法产生候选的用户 {fallback[0]}（热门兜底）")
            show(demo, fallback[0])
        else:
            print("\n【场景4】本次数据中未出现“有历史但无候选”的用户（CF 对全部历史用户均可产生候选）")
        return
    print("输入用户ID查询推荐（范围 1~943，或任意新用户ID），q 退出")
    while True:
        s = input("user_id> ").strip()
        if s.lower() in ("q", "quit", "exit"):
            break
        if not s.isdigit():
            print("请输入数字ID或 q")
            continue
        show(demo, int(s))


if __name__ == "__main__":
    main()
