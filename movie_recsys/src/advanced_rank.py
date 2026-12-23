# -*- coding: utf-8 -*-
"""
进阶任务：召回—排序两阶段架构。

阶段1 召回（候选生成）：Item-CF 前 40 名 + 热门榜前 40 名（均过滤训练已交互）。
阶段2 排序（重排）：逻辑回归对候选打分，特征全部来自“训练集统计量 + 用户画像”：
  - CF 召回分（log1p）、候选是否来自热门、电影流行度（评分数/好评数/均分）
  - 用户偏好类别与电影类别的余弦相似度、是否命中用户第一偏好类别
  - 电影年代与用户常看年代的差距
标签与负样本假设（重要，必须写进报告）：
  MovieLens 是“评分日志”而非“曝光—点击日志”：只有用户主动评过分的行为可见。
  因此逻辑回归仅在【验证集中用户实际评过分】的候选上训练：
  正样本 = 评分>=4；负样本 = 评分<=3（用户看过且未给高分，属于“观测到的不满意”，
  而非“未曝光”）。未评分的候选一律不参与训练，绝不把“未评分”当负样本。
  LR 输出 = “该用户若观看此电影会给高分的估计概率”，不是真实点击率。

运行：py -3.10 src/advanced_rank.py
"""
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, StratifiedKFold

import data_utils as du
from config import (OUT_DIR, TOP_N, REL_THRESHOLD, POP_MIN_RATINGS, N_ITEMS)
from models import PopularityRecommender, ItemCFRecommender, RecSystem
from evaluate import relevant_sets, evaluate

RECALL_N = {"cf": 40, "pop": 40}
FEATURES = ["log_cf", "from_pop", "log_n_rated", "log_n_good", "item_mean",
            "genre_cos", "genre_top_match", "year_gap"]


def build_context(train, items):
    """所有只依赖训练集的统计量。"""
    g = train.groupby("item_id")["rating"]
    stats = pd.DataFrame({"n": g.count(), "mean": g.mean(),
                          "n_good": g.apply(lambda s: (s >= REL_THRESHOLD).sum())})
    stats = stats.reindex(range(1, N_ITEMS + 1)).fillna({"n": 0, "n_good": 0, "mean": 3.0})
    genre_cols = [c for c in items.columns if c not in
                  ("item_id", "title", "release_date", "year", "unknown")]
    G = items.set_index("item_id")[genre_cols].reindex(range(1, N_ITEMS + 1)).fillna(0)
    years = items.set_index("item_id")["year"].reindex(range(1, N_ITEMS + 1))
    med_year = float(years.median())
    # 用户画像：喜欢(>=4)的类别均值向量 / 中位年代
    liked = train[train["rating"] >= REL_THRESHOLD]
    prof_g, prof_y, n_h = {}, {}, {}
    for u, gg in liked.groupby("user_id"):
        idx = gg["item_id"].to_numpy()
        prof_g[int(u)] = G.loc[idx].mean(axis=0).to_numpy()
        yrs = years.loc[idx].dropna()
        prof_y[int(u)] = float(np.median(yrs)) if len(yrs) else med_year
        n_h[int(u)] = len(gg)
    return {"stats": stats, "G": G.to_numpy(), "gnorm": np.linalg.norm(G.to_numpy(), axis=1),
            "years": years.to_numpy(), "med_year": med_year,
            "prof_g": prof_g, "prof_y": prof_y, "n_hist": n_h}


def featurize(uid, cands, ctx):
    """候选电影数组 -> 特征矩阵（8 列）。cands 为 item_id（1-based）。"""
    st = ctx["stats"]
    idx = cands - 1
    feats = np.zeros((len(cands), len(FEATURES)))
    n = st["n"].to_numpy()[idx]
    feats[:, FEATURES.index("log_n_rated")] = np.log1p(n)
    feats[:, FEATURES.index("log_n_good")] = np.log1p(st["n_good"].to_numpy()[idx])
    feats[:, FEATURES.index("item_mean")] = st["mean"].to_numpy()[idx]
    yv = np.where(np.isnan(ctx["years"][idx]), ctx["med_year"], ctx["years"][idx])
    feats[:, FEATURES.index("year_gap")] = np.abs(yv - ctx["prof_y"].get(uid, ctx["med_year"])) / 50.0
    gp = ctx["prof_g"].get(uid)
    if gp is not None:
        gv = ctx["G"][idx]
        num = gv @ gp
        den = np.linalg.norm(gv, axis=1) * np.linalg.norm(gp) + 1e-9
        feats[:, FEATURES.index("genre_cos")] = num / den
        feats[:, FEATURES.index("genre_top_match")] = (np.argmax(gv, axis=1) == int(np.argmax(gp)))
    return feats, idx


def recall_pool(uid, cf, pop, seen, pred=None):
    if pred is None:
        pred = cf.score_user(uid)
    cf_ids = np.array([], dtype=int)
    if pred is not None:
        finite = np.where(np.isfinite(pred))[0]
        order = finite[np.argsort(-pred[finite], kind="stable")][: RECALL_N["cf"]]
        cf_ids = order + 1
    pop_ids = pop.top(RECALL_N["pop"], exclude=seen)
    both = np.unique(np.concatenate([cf_ids, pop_ids]))
    in_pop = np.isin(both, pop_ids)
    return both, cf_ids, in_pop


def main():
    ratings, items, _users = du.load_all()   # 含规则1~5清洗与片目归并
    train, valid, test = du.time_split(ratings)
    bp = json.loads((OUT_DIR / "best_params.json").read_text())
    pop = PopularityRecommender(min_n=POP_MIN_RATINGS).fit(train)
    cf = ItemCFRecommender(**bp).fit(train)
    sys_ = RecSystem(pop, cf)
    sys_.bind_history(train)
    ctx = build_context(train, items)

    seen = sys_.seen
    warm = sorted(seen)
    log_cf_idx = FEATURES.index("log_cf")
    from_pop_idx = FEATURES.index("from_pop")

    # 预计算每个暖用户的 CF 全量分数（复用，避免重复计算 1682 维点积）
    def add_cf_score(uid, feats, pool, cf_ids, pred):
        pos = {int(i) for i in cf_ids}
        for r, iid in enumerate(pool):
            if int(iid) in pos and pred is not None and np.isfinite(pred[iid - 1]):
                feats[r, log_cf_idx] = np.log1p(max(pred[iid - 1], 0.0))
        return feats

    # ---------- 用验证集构造排序模型训练样本 ----------
    X, Y = [], []
    for u in warm:
        pred = cf.score_user(u)
        pool, cf_ids, in_pop = recall_pool(u, cf, pop, seen.get(u, set()), pred)
        if len(pool) == 0:
            continue
        vr = valid[valid["user_id"] == u].set_index("item_id")["rating"]
        mask = np.isin(pool, vr.index.to_numpy())
        obs = pool[mask]
        if len(obs) == 0:
            continue
        feats, _ = featurize(u, obs, ctx)
        feats = add_cf_score(u, feats, obs, cf_ids, pred)
        feats[:, from_pop_idx] = in_pop[mask].astype(float)
        X.append(feats)
        Y.append((vr.loc[obs].to_numpy() >= REL_THRESHOLD).astype(int))
    X = np.vstack(X)
    Y = np.concatenate(Y)
    print(f"[排序训练] 样本 {len(Y)} 条（正 {int(Y.sum())} / 负 {int((1-Y).sum())}），"
          f"负样本=验证期用户实际评分且<={REL_THRESHOLD-1}（观测到的不满意，非未曝光）")
    lr = LogisticRegression(class_weight="balanced", max_iter=2000)
    lr.fit(X, Y)
    print("[排序系数] " + "  ".join(f"{f}={c:+.3f}" for f, c in zip(FEATURES, lr.coef_[0]))
          + "  （系数为标准化前量纲，仅作方向参考）")
    cv = cross_val_score(lr, X, Y, scoring="roc_auc",
                         cv=StratifiedKFold(5, shuffle=True, random_state=42))
    print(f"[稳健性] LR 5折CV ROC-AUC = {cv.mean():.3f}±{cv.std():.3f}"
          f"（379 样本上系数解读证据有限，以 CV 区间为准）")

    # ---------- 测试集：纯 CF Top-5 vs 召回+LR 重排 Top-5 ----------
    rel_test = relevant_sets(test)
    eval_users = [u for u in warm if u in rel_test]

    def lr_rank(uid):
        pred = cf.score_user(uid)
        pool, cf_ids, in_pop = recall_pool(uid, cf, pop, seen.get(uid, set()), pred)
        if len(pool) == 0:
            return pop.top(TOP_N, exclude=seen.get(uid, set()))
        feats, _ = featurize(uid, pool, ctx)
        feats = add_cf_score(uid, feats, pool, cf_ids, pred)
        feats[:, from_pop_idx] = in_pop.astype(float)
        p = lr.predict_proba(feats)[:, 1]
        return pool[np.argsort(-p, kind="stable")][:TOP_N]

    m_cf, _ = evaluate(lambda u: sys_.recommend(u, TOP_N)["ids"], eval_users, rel_test)
    m_lr, _ = evaluate(lr_rank, eval_users, rel_test)
    rows = []
    for name, m in [("纯 Item-CF Top-5", m_cf), ("召回40+40 → LR 重排 Top-5", m_lr)]:
        rows.append({"方法": name, "用户数": m["users"],
                     "Precision@5": round(m["precision@5"], 4),
                     "Recall@5": round(m["recall@5"], 4)})
    res = pd.DataFrame(rows)
    print("\n" + res.to_string(index=False))
    res.to_csv(OUT_DIR / "advanced_results.csv", index=False)

    # 展示一个重排前后对比
    show_u = eval_users[0]
    a = sys_.recommend(show_u, TOP_N)["ids"]
    b = lr_rank(show_u)
    titles = items.set_index("item_id")["title"]
    print(f"\n[对比] 用户 {show_u}  纯CF: {[titles[i] for i in a]}")
    print(f"        重排后: {[titles[i] for i in b]}")
    print("\n[声明] 评分数据非曝光点击日志，LR 得分仅表示“观看后会给高分的估计概率”，不得称为点击率。")


if __name__ == "__main__":
    main()
