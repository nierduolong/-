# -*- coding: utf-8 -*-
"""
实验主流程：
1. 加载清洗数据 -> 全局时间切分并保存；
2. 训练集上拟合热门基线；
3. 验证集上网格搜索 ItemCF 超参数（top_k × min_overlap），目标 F1@5；
4. 最优参数下在测试集对比 热门基线 vs ItemCF（Precision@5 / Recall@5），
   冷启动用户单独报告；输出目录覆盖率、失效案例统计。

运行：py -3.10 src/run_pipeline.py
"""
import json
import numpy as np
import pandas as pd

import data_utils as du
from config import (OUT_DIR, TOP_N, REL_THRESHOLD, POP_MIN_RATINGS, N_ITEMS)
from models import PopularityRecommender, ItemCFRecommender, RecSystem
from evaluate import relevant_sets, evaluate, coverage, popularity_rec_fn

GRID = {"top_k": [5, 10, 20, 40, 100], "min_overlap": [5, 10, 20, 50],
        "rank_mode": ["pos_sum", "predict"]}


def f1_at_k(m):
    p, r = m["precision@5"], m["recall@5"]
    return 0.0 if p + r == 0 else 2 * p * r / (p + r)


def main():
    # ---------- 1. 数据 ----------
    ratings, items, _users = du.load_all()    # 含规则1~5清洗与同名片目归并
    train, valid, test = du.time_split(ratings)
    du.save_splits(train, valid, test)

    # ---------- 2. 热门基线（仅训练集统计） ----------
    pop = PopularityRecommender(min_n=POP_MIN_RATINGS, rel=REL_THRESHOLD).fit(train)
    seen_train = {int(u): set(map(int, g)) for u, g in train.groupby("user_id")["item_id"]}
    warm_users = sorted(seen_train)
    print(f"\n[基线] 热门候选电影数(评分>= {POP_MIN_RATINGS} 次): {len(pop.ranked)}")

    # ---------- 3. 验证集网格搜索 ----------
    rel_valid = relevant_sets(valid)
    eval_users_v = [u for u in warm_users if u in rel_valid]
    print(f"[验证] 参与调参用户数: {len(eval_users_v)}")

    rec_fn_pop = popularity_rec_fn(pop, seen_train)
    m_pop_v, _ = evaluate(rec_fn_pop, eval_users_v, rel_valid)
    print(f"[验证] 热门基线 P@5={m_pop_v['precision@5']:.4f} R@5={m_pop_v['recall@5']:.4f}")

    grid_rows = []
    best = None
    tie_arr = pop.scores.reindex(range(1, N_ITEMS + 1)).fillna(0).to_numpy()
    for mode in GRID["rank_mode"]:
        for ov in GRID["min_overlap"]:
            cf = ItemCFRecommender(top_k=None, min_overlap=ov, rank_mode=mode).fit(train)
            cf.tie = tie_arr                       # 并列分数按热门度降序打散，保证可复现
            sys_ = RecSystem(pop, cf)
            sys_.bind_history(train)               # 提到 k 循环外：每个 (mode,ov) 只绑一次
            for k in GRID["top_k"]:
                cf.set_top_k(k)                    # cf 原地更新，sys_ 引用同一对象
                fn = lambda u, s=sys_: s.recommend(u, TOP_N)["ids"]
                m, _ = evaluate(fn, eval_users_v, rel_valid)
                m["f1@5"] = f1_at_k(m)
                m.update({"top_k": k, "min_overlap": ov, "rank_mode": mode})
                grid_rows.append(m)
                print(f"[网格] mode={mode:<7} top_k={k:>3} overlap={ov:>3}  "
                      f"P@5={m['precision@5']:.4f}  R@5={m['recall@5']:.4f}  F1@5={m['f1@5']:.4f}")
                if best is None or m["f1@5"] > best["f1@5"]:
                    best = m
    grid = pd.DataFrame(grid_rows)
    grid.to_csv(OUT_DIR / "grid_valid.csv", index=False)
    bp = {"top_k": int(best["top_k"]), "min_overlap": int(best["min_overlap"]),
          "rank_mode": best["rank_mode"]}
    print(f"\n[选参] 最优验证参数 {bp}  F1@5={best['f1@5']:.4f}  "
          f"(验证集热门基线 F1@5={f1_at_k(m_pop_v):.4f})")
    (OUT_DIR / "best_params.json").write_text(json.dumps(bp, indent=2))

    # ---------- 4. 测试集评估（模型只用训练集，测试集仅用于打分） ----------
    cf_final = ItemCFRecommender(**bp).fit(train)
    cf_final.tie = tie_arr
    sys_final = RecSystem(pop, cf_final)
    sys_final.bind_history(train)

    rel_test = relevant_sets(test)
    eval_users = [u for u in warm_users if u in rel_test]
    cold_users = [u for u in rel_test if u not in seen_train]

    fn_cf = lambda u: sys_final.recommend(u, TOP_N)["ids"]
    m_cf, detail_cf = evaluate(fn_cf, eval_users, rel_test)
    fn_pop = popularity_rec_fn(pop, seen_train)
    m_pop, detail_pop = evaluate(fn_pop, eval_users, rel_test)
    m_cold, detail_cold = evaluate(rec_fn_pop, cold_users, rel_test)  # 冷启动=热门兜底

    print(f"\n{'='*62}\n测试集评估（相关=测试集中评分>= {REL_THRESHOLD}；Top-{TOP_N}）\n{'='*62}")
    print(f"可评估暖用户数: {len(eval_users)}  "
          f"人均相关电影: {m_cf['avg_relevant']:.2f}  人均命中: {m_cf['avg_hits']:.2f}")
    rows = []
    for name, m in [("热门推荐(基线)", m_pop), ("Item-CF", m_cf)]:
        rows.append({"方法": name, "用户数": m["users"],
                     "Precision@5": round(m["precision@5"], 4),
                     "Recall@5": round(m["recall@5"], 4),
                     "平均命中数": round(m["avg_hits"], 3)})
    rows.append({"方法": "冷启动用户(热门兜底)", "用户数": m_cold.get("users", 0),
                 "Precision@5": round(m_cold.get("precision@5", float("nan")), 4),
                 "Recall@5": round(m_cold.get("recall@5", float("nan")), 4),
                 "平均命中数": round(m_cold.get("avg_hits", float("nan")), 3)})
    res = pd.DataFrame(rows)
    print(res.to_string(index=False))
    res.to_csv(OUT_DIR / "test_results.csv", index=False)
    detail_cf.to_csv(OUT_DIR / "test_detail_cf.csv", index=False)

    # 覆盖率与来源统计
    recs_cf = [sys_final.recommend(u, TOP_N) for u in eval_users]
    cov_cf, n_cf = coverage([r["ids"] for r in recs_cf], n_items=len(items))
    cov_pop, n_pop = coverage([pop.top(TOP_N, exclude=seen_train[u]) for u in eval_users],
                              n_items=len(items))
    src = pd.Series([r["source"] for r in recs_cf]).value_counts()
    print(f"\n[覆盖率] ItemCF 推荐片目 {n_cf} 部 ({cov_cf:.1%})   "
          f"热门基线 {n_pop} 部 ({cov_pop:.1%})   去重后目录共 {len(items)} 部")
    print(f"[推荐来源] {dict(src)}   无候选兜底用户: {int(src.get('pop_fallback', 0))}, "
          f"候选不足补齐: {int(src.get('cf+pop_fill', 0))}")
    (OUT_DIR / "coverage.json").write_text(json.dumps(
        {"coverage_cf": cov_cf, "coverage_pop": cov_pop,
         "sources": {k: int(v) for k, v in dict(src).items()}},
        ensure_ascii=False, indent=2, default=float))

    # ---------- 5. 示例推荐 ----------
    print("\n[示例] 用户 71 的 Top-5（ItemCF）：")
    show_user(sys_final, items, 71)
    return sys_final


def show_user(sys_, items, uid):
    r = sys_.recommend(uid, TOP_N)
    titles = items.set_index("item_id")["title"]
    for i, iid in enumerate(r["ids"]):
        sc = r["scores"][i]
        sc = f"{sc:.2f}" if np.isfinite(sc) else "—"
        print(f"  {i+1}. [{titles.get(iid, iid)}]  得分 {sc}")


if __name__ == "__main__":
    main()
