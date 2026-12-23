# -*- coding: utf-8 -*-
"""
推荐模型：
- PopularityRecommender：热门基线（仅用训练集统计）；
- ItemCFRecommender：基于物品的协同过滤（调整余弦相似度 + 加权平均预测）。

防泄漏约定：两个模型都只允许 fit(train_data)，任何统计量（流行度、
用户画像/均值、相似度矩阵）都不得混入验证集或测试集的评分。
"""
import numpy as np
import pandas as pd

from config import POP_MIN_RATINGS, REL_THRESHOLD


def _to_matrix(ratings):
    """评分 DataFrame -> 稠密矩阵 R（未评分为 NaN），行/列下标 = id-1。

    矩阵规模从数据推断（max(id)），不再硬编码 943/1682，
    换数据集或片目目录变化（如同名去重）时无需改代码。
    """
    n_users = int(ratings["user_id"].max())
    n_items = int(ratings["item_id"].max())
    R = np.full((n_users, n_items), np.nan)
    R[ratings["user_id"].values - 1, ratings["item_id"].values - 1] = ratings["rating"].values
    return R


class PopularityRecommender:
    """热门基线：得分 = 训练集中评分>=4 的次数（好评热度），要求至少被评分 min_n 次。"""

    def __init__(self, min_n=POP_MIN_RATINGS, rel=REL_THRESHOLD):
        self.min_n, self.rel = min_n, rel

    def fit(self, ratings):
        g = ratings.groupby("item_id")["rating"]
        stats = pd.DataFrame({"n": g.count(), "n_good": g.apply(lambda s: (s >= self.rel).sum()),
                              "mean": g.mean()})
        ok = stats[stats["n"] >= self.min_n]
        # 并列时依次按好评数、总评分数、平均分降序，保证结果可复现
        self.ranked = (ok.sort_values(["n_good", "n", "mean"], ascending=False)
                         .index.to_numpy())
        self.scores = ok["n_good"]
        return self

    def top(self, n=5, exclude=()):
        exclude = set(exclude)
        out = []
        for iid in self.ranked:
            if iid in exclude:
                continue
            out.append(iid)
            if len(out) >= n:
                break
        return np.array(out, dtype=int)

    def score(self, item_id):
        return float(self.scores.get(item_id, 0.0))


class ItemCFRecommender:
    """
    Item-based CF：
    1. 仅用训练集构建用户-电影交互矩阵；
    2. 调整余弦相似度：先按“用户均值”对评分中心化（消除用户打分宽严差异），
       只统计共同评分过的用户；共同评分人数 < min_overlap 的电影对相似度置 0，
       避免偶然的小样本高相似；
    3. 每部电影只保留相似度最高的 top_k 个“邻居”（稀疏化，去噪）；
    4. 预测分 = 用户均值 + Σ sim*(r_uj - 用户均值) / Σ|sim|（只对该用户评过分的邻居求和）。
    """

    def __init__(self, top_k=20, min_overlap=20, rank_mode="pos_sum"):
        self.top_k, self.min_overlap = top_k, min_overlap
        self.rank_mode = rank_mode     # 'predict' 加权平均预测分 | 'pos_sum' 正反馈加权和
        self.tie = None                # 可选并列打散依据（如热门度数组）

    def fit(self, ratings):
        R = _to_matrix(ratings)
        rated = ~np.isnan(R)                       # (u, i) 是否有交互
        # 用户均值（仅训练集），无历史用户均值为 NaN
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            mu = np.nanmean(np.where(rated, R, np.nan), axis=1)
        mu = np.where(np.isnan(mu), 0.0, mu)       # 无历史用户占位（推荐时走冷启动）
        C = R - mu[:, None]                        # 中心化
        C = np.where(rated, C, 0.0)                # 未评分处置 0，点积自然只统计共同评分者
        num = C.T @ C                              # (n_items,n_items) 调整点积
        co = rated.astype(np.float64).T @ rated.astype(np.float64)  # 共同评分人数
        norms = np.sqrt((C * C).sum(axis=0))
        den = np.outer(norms, norms) + 1e-9
        S = np.where(co >= self.min_overlap, num / den, 0.0)  # 调整余弦相似度
        np.fill_diagonal(S, 0.0)
        self.S_full = S
        self.set_top_k(self.top_k)
        self.R, self.rated, self.mu, self.C = R, rated, mu, C   # C 缓存，C_row 直接取行
        self.liked = np.where(rated, R >= REL_THRESHOLD, False)  # 正反馈掩码
        return self

    def set_top_k(self, k):
        """稀疏化：每个物品只保留相似度最高的 k 个邻居（网格搜索时可廉价切换）。"""
        self.top_k = k
        S = self.S_full
        if k is not None and k < S.shape[0]:
            kth = np.partition(S, -k, axis=0)[-k, :]           # 每列第 k 大
            S = np.where(S >= kth[None, :], S, 0.0)
        self.S = S
        self.abs_S = np.abs(S)
        self.pos_S = np.where(S > 0, S, 0.0)   # 缓存正相似度（pos_sum 打分复用）
        return self

    def score_user(self, user_id):
        """返回该用户对所有未交互电影的排序分数数组（无法打分的位置为 -inf）。"""
        u = user_id - 1
        if u < 0 or u >= self.rated.shape[0] or not self.rated[u].any():
            return None                            # 新用户/越界ID/无训练历史 -> 冷启动
        if self.rank_mode == "predict":
            num = self.C_row(u) @ self.S
            den = self.rated[u].astype(np.float64) @ self.abs_S
            with np.errstate(divide="ignore", invalid="ignore"):   # den=0 处结果由 where 兜为 -inf
                pred = np.where(den > 0, self.mu[u] + num / den, -np.inf)
        else:  # pos_sum：只累加用户"喜欢(评分>=4)"且相似度为正的邻居（pos_S 已在 set_top_k 缓存）
            pred = self.liked[u].astype(np.float64) @ self.pos_S
            pred = np.where(pred > 0, pred, -np.inf)
        pred = np.where(self.rated[u], -np.inf, pred)   # 过滤已交互电影
        return pred

    def C_row(self, u):
        return self.C[u]                           # fit 时已缓存中心化评分矩阵

    def top(self, user_id, n=5):
        """返回 (item_ids, scores, triggers)：triggers[i] 为推荐第 i 部时的依据电影对。"""
        pred = self.score_user(user_id)
        if pred is None:
            return None
        finite = np.where(np.isfinite(pred))[0]     # 有邻居可推的候选
        if len(finite) == 0:
            return None
        if self.tie is not None:                    # 并列时按热门度降序打散
            keys = np.lexsort((-self.tie[finite], -pred[finite]))
        else:
            keys = np.argsort(-pred[finite], kind="stable")
        order = finite[keys][:n]
        items, scores = order + 1, pred[order]
        return items, scores, self._triggers(user_id, items)

    def _triggers(self, user_id, items):
        """每条推荐的可解释依据：贡献最大的历史电影（相似度 × 用户对它的偏离）。"""
        u = user_id - 1
        triggers = []
        for iid in items:
            col = self.S[:, iid - 1]
            contrib = self.C_row(u) * col
            contrib = np.where(self.rated[u], contrib, -np.inf)
            k = np.argsort(-contrib, kind="stable")[:3]
            triggers.append([(int(j) + 1, float(col[j]), float(self.R[u, j]))
                             for j in k if self.rated[u, j] and col[j] > 0])
        return triggers


class RecSystem:
    """统一推荐入口：ItemCF 优先，冷启动 / 无候选 / 候选不足时用热门兜底。"""

    def __init__(self, pop: PopularityRecommender, cf: ItemCFRecommender):
        self.pop, self.cf = pop, cf
        self.seen = {}   # user_id -> 训练集已交互电影集合

    def bind_history(self, ratings):
        for u, g in ratings.groupby("user_id"):
            self.seen[int(u)] = set(int(x) for x in g["item_id"])

    def recommend(self, user_id, n=5):
        """返回 dict: ids, scores(可含 NaN), triggers, source ∈ {cf, cf+pop_fill, pop_fallback}"""
        seen = self.seen.get(int(user_id), set())
        res = self.cf.top(user_id, n) if self.cf is not None else None
        if res is None:
            ids = self.pop.top(n, exclude=seen)
            return {"ids": ids, "scores": np.array([self.pop.score(i) for i in ids]),
                    "triggers": [[] for _ in ids], "source": "pop_fallback"}
        ids, scores, triggers = res
        ids, scores = list(ids), list(scores)
        triggers = list(triggers)
        source = "cf"
        if len(ids) < n:   # 候选不足（极少见）：用热门补齐，跳过已交互
            extra = self.pop.top(n - len(ids), exclude=seen | set(ids))
            if len(extra):
                source = "cf+pop_fill"
            ids += list(extra)
            scores += [self.pop.score(i) for i in extra]
            triggers += [[] for _ in extra]
        return {"ids": np.array(ids, dtype=int), "scores": np.array(scores, dtype=float),
                "triggers": triggers, "source": source}
