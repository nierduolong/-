# -*- coding: utf-8 -*-
"""全局路径与实验参数配置。"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]          # movie_recsys/
DATA_DIR = ROOT.parent / "ml-100k" / "ml-100k"      # 数据集目录
OUT_DIR = ROOT / "outputs"
OUT_DIR.mkdir(exist_ok=True)

U_DATA = DATA_DIR / "u.data"
U_ITEM = DATA_DIR / "u.item"
U_USER = DATA_DIR / "u.user"
U_GENRE = DATA_DIR / "u.genre"

# u.item / u.user 的目录总条数：仅用于把“ID 当数组下标”的统计表补位到全长
# （如热门度向量 tie_arr、类别矩阵）。注意 u.item 含 18 对同名重复条目，
# 经 data_utils.dedupe_items 归并后真实可推荐目录为 1664 部。
# 模型矩阵（用户-评分/相似度）的形状已改为从数据推断，不依赖这两个常量。
N_USERS = 943
N_ITEMS = 1682

# 时间切分比例（按全局时间先后，而非随机切分，避免数据泄漏）
TRAIN_RATIO, VALID_RATIO, TEST_RATIO = 0.70, 0.10, 0.20

# 相关性定义：测试集中评分 >= 4 视为相关
REL_THRESHOLD = 4

# 冷启动兜底：热门电影至少要被评分这么多次才有资格进入兜底列表
POP_MIN_RATINGS = 20

TOP_N = 5
