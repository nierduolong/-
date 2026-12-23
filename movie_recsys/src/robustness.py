# -*- coding: utf-8 -*-
"""
稳健性与冷启动增强实验（回应报告 §6 自述的两条局限）：

A. 多时间切点：对 60%/70%/80% 三个切分点重复"基线 vs Item-CF"对比，
   检验"测试集上基线赢 CF"是否为单次切分的样本噪声（87 人太少）。
B. 人群属性冷启动兜底：u.user 的性别/年龄/职业此前加载了但没用。
   对冷启动组用"同性别同职业（不足则退化到同性别）人群的均分榜"替代纯热门榜，
   看人群信号能否跑赢全局热门——诚实报告结果，不预设结论。

运行：py -3.10 src/robustness.py    （依赖 outputs/best_params.json）
产物：outputs/robustness.csv、outputs/coldstart_demo.csv
"""
import json
import numpy as np
import pandas as pd

import data_utils as du
from config import OUT_DIR, TOP_N, REL_THRESHOLD, POP_MIN_RATINGS
from models import PopularityRecommender, ItemCFRecommender, RecSystem
from evaluate import relevant_sets, evaluate, popularity_rec_fn

AGE_BINS = [0, 18, 25, 35, 45, 100]


def demographic_pop(train, users_df):
    """用户 -> 同性别同职业人群均分榜 top_n 的函数（人群内评分>=10 次才入榜）。"""
    tr = train.merge(users_df[["user_id", "gender", "occupation"]], on="user_id")
    tr["item_id"] = tr["item_id"].astype(int)

    def agg(keys):
        g = tr.groupby(keys + ["item_id"])["rating"].agg(["mean", "count"]).reset_index()
        return g[g["count"] >= 10]

    def ranked_map(keys):
        out = {}
        for k, v in agg(keys).groupby(keys):
            out[k] = (v.sort_values(["mean", "item_id"], ascending=[False, True])
                       ["item_id"].to_numpy())
        return out

    by_ga = ranked_map(["gender", "occupation"])
    by_g = ranked_map(["gender"])
    prof = users_df.set_index("user_id")[["gender", "occupation"]]

    def fn(uid):
        if uid not in prof.index:
            return np.array([], dtype=int)
        gender, occ = prof.loc[uid, "gender"], prof.loc[uid, "occupation"]
        ranked = by_ga.get((gender, occ), by_g.get(gender))
        if ranked is None or len(ranked) == 0:
            return np.array([], dtype=int)
        return ranked[:TOP_N]
    return fn


def main():
    ratings, items, users_df = du.load_all()
    train_full, valid_full, test_full = du.time_split(ratings)
    bp = json.loads((OUT_DIR / "best_params.json").read_text())

    # ---------- A. 多切点 ----------
    n = len(ratings)
    rows_a = []
    for r in (0.6, 0.7, 0.8):
        i_tr = int(n * r)
        tr, te = ratings.iloc[:i_tr], ratings.iloc[i_tr:]
        pop = PopularityRecommender(min_n=POP_MIN_RATINGS).fit(tr)
        cf = ItemCFRecommender(**bp).fit(tr)
        # 多切点实验不启用 tie 打散（tie 数组需与矩阵同宽，此处从简，不影响对比公平性）
        sys_ = RecSystem(pop, cf)
        sys_.bind_history(tr)
        seen = sys_.seen
        rel = relevant_sets(te)
        users = [u for u in sorted(seen) if u in rel]
        m_pop, _ = evaluate(popularity_rec_fn(pop, seen), users, rel)
        m_cf, _ = evaluate(lambda u: sys_.recommend(u, TOP_N)["ids"], users, rel)
        rows_a.append({"train_ratio": r, "暖用户数": m_pop["users"],
                       "pop_P@5": round(m_pop["precision@5"], 4),
                       "cf_P@5": round(m_cf["precision@5"], 4),
                       "pop_R@5": round(m_pop["recall@5"], 4),
                       "cf_R@5": round(m_cf["recall@5"], 4),
                       "CF胜?": m_cf["precision@5"] > m_pop["precision@5"]})
        print(f"[切点{r:.0%}] 用户 {m_pop['users']:>3}  "
              f"pop P@5={m_pop['precision@5']:.4f}  cf P@5={m_cf['precision@5']:.4f}  "
              f"{'CF胜' if rows_a[-1]['CF胜?'] else '基线胜'}")
    pd.DataFrame(rows_a).to_csv(OUT_DIR / "robustness.csv", index=False)

    # ---------- B. 冷启动人群兜底 vs 热门兜底 ----------
    rel_test = relevant_sets(test_full)
    seen_train = {int(u) for u in set(train_full["user_id"])}
    cold = sorted(u for u in rel_test if u not in seen_train)
    pop = PopularityRecommender(min_n=POP_MIN_RATINGS).fit(train_full)
    fn_pop = popularity_rec_fn(pop, {})
    fn_demo = demographic_pop(train_full, users_df)
    m_pop, _ = evaluate(fn_pop, cold, rel_test)
    m_dem, _ = evaluate(fn_demo, cold, rel_test)
    print(f"\n[冷启动 n={m_pop['users']}] 热门兜底 P@5={m_pop['precision@5']:.4f} "
          f"R@5={m_pop['recall@5']:.4f}")
    print(f"[人群兜底 n={m_dem['users']}] P@5={m_dem['precision@5']:.4f} "
          f"R@5={m_dem['recall@5']:.4f}")
    pd.DataFrame([{"方法": "全局热门兜底", "用户数": m_pop["users"],
                   "P@5": round(m_pop["precision@5"], 4), "R@5": round(m_pop["recall@5"], 4)},
                  {"方法": "人群(性别x职业)均分兜底", "用户数": m_dem["users"],
                   "P@5": round(m_dem["precision@5"], 4), "R@5": round(m_dem["recall@5"], 4)}]
                 ).to_csv(OUT_DIR / "coldstart_demo.csv", index=False)


if __name__ == "__main__":
    main()
