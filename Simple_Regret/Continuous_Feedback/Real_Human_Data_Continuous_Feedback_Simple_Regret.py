import os
import time
import warnings
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
warnings.filterwarnings('ignore')
CLASS_COLS = ['knife', 'keyboard', 'elephant', 'bicycle', 'airplane', 'clock', 'oven', 'chair', 'bear', 'boat', 'cat', 'bottle', 'truck', 'car', 'bird', 'dog']
DEFAULT_DATA_PATH = 'human_data_pool_processed_continuous.csv'
DEFAULT_FEATURES_PATH = 'vgg19_epoch10_preds.xlsx'
DEFAULT_REWARD_COL = 'reward_continuous'
FEEDBACK_MODE = 'continuous'
REGRET_MODE = 'simple'
NUM_RUNS = 30
NUM_ARMS = 100
HORIZON = 1000
EVAL_SIZE = 1000

def sanitize_array(values: Any, fill: float = 0.0) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    return np.nan_to_num(arr, nan=fill, posinf=fill, neginf=fill)

def load_feature_dataframe(path: str = DEFAULT_FEATURES_PATH) -> Optional[pd.DataFrame]:
    if not os.path.exists(path):
        return None
    if path.endswith('.xlsx') or path.endswith('.xls'):
        return pd.read_excel(path, sheet_name='vgg19_epoch10_preds')
    return pd.read_csv(path)

def build_feature_maps(feature_df: Optional[pd.DataFrame]) -> Tuple[Dict[str, List[str]], Dict[str, str], Dict[str, np.ndarray]]:
    sorted_labels = {}
    category_map = {}
    probability_map = {}
    if feature_df is None or feature_df.empty:
        return sorted_labels, category_map, probability_map
    for _, row in feature_df.iterrows():
        img = str(row['image_name'])
        probs = sanitize_array(row[[c for c in CLASS_COLS if c in feature_df.columns]].values, fill=0.0)
        if probs.size != len(CLASS_COLS):
            probs = np.zeros(len(CLASS_COLS), dtype=float)
        order = np.argsort(probs)[::-1]
        sorted_labels[img] = [CLASS_COLS[i] for i in order]
        probability_map[img] = probs
        if 'category' in feature_df.columns:
            category_map[img] = str(row['category'])
    return sorted_labels, category_map, probability_map

def compute_calibration_thresholds(feature_df: Optional[pd.DataFrame], alpha_values: np.ndarray, calibration_image_names: Optional[np.ndarray] = None) -> Optional[np.ndarray]:
    if feature_df is None or feature_df.empty:
        return None
    df = feature_df.copy()
    if calibration_image_names is not None and 'image_name' in df.columns:
        keep = set(str(x) for x in calibration_image_names)
        part = df[df['image_name'].astype(str).isin(keep)].copy()
        if not part.empty:
            df = part
    scores = []
    for _, row in df.iterrows():
        if 'category' in row.index and str(row['category']) in CLASS_COLS:
            v = row[str(row['category'])]
            p = float(v) if np.isfinite(float(v)) else 0.0
        else:
            p = float(np.max(sanitize_array(row[[c for c in CLASS_COLS if c in df.columns]].values, fill=0.0)))
        scores.append(1.0 - p)
    scores = np.clip(sanitize_array(scores, fill=0.0), 0.0, 1.0)
    q = 1.0 - np.asarray(alpha_values, dtype=float)
    try:
        thresholds = np.quantile(scores, q, method='higher')
    except TypeError:
        thresholds = np.quantile(scores, q, interpolation='higher')
    return np.minimum.accumulate(thresholds)

def split_train_test_by_image(data: pd.DataFrame, seed: int, train_image_fraction: float = 0.8) -> Tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    if 'image_name' not in data.columns:
        shuffled = data.sample(frac=1.0, random_state=seed).reset_index(drop=True)
        split = max(1, int(np.ceil(len(shuffled) * train_image_fraction)))
        train_data = shuffled.iloc[:split].copy().reset_index(drop=True)
        test_data = shuffled.iloc[split:].copy().reset_index(drop=True)
        if test_data.empty:
            test_data = shuffled.copy().reset_index(drop=True)
        return train_data, test_data
    images = np.asarray(sorted(data['image_name'].dropna().astype(str).unique()))
    if images.size <= 1:
        shuffled = data.sample(frac=1.0, random_state=seed).reset_index(drop=True)
        return shuffled.copy(), shuffled.copy()
    n_train = max(1, min(images.size - 1, int(np.ceil(images.size * train_image_fraction))))
    train_images = set(rng.choice(images, size=n_train, replace=False))
    train_data = data[data['image_name'].astype(str).isin(train_images)].copy()
    test_data = data[~data['image_name'].astype(str).isin(train_images)].copy()
    if test_data.empty:
        test_data = data.sample(frac=1.0, random_state=seed + 1).reset_index(drop=True)
    train_data = train_data.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    test_data = test_data.sample(frac=1.0, random_state=seed + 1).reset_index(drop=True)
    return train_data, test_data

def fit_scaler(data: pd.DataFrame, feature_cols: List[str]) -> Tuple[np.ndarray, np.ndarray]:
    vals = data[feature_cols].apply(pd.to_numeric, errors='coerce').fillna(0.0).to_numpy(dtype=float)
    lo = np.nanmin(vals, axis=0)
    hi = np.nanmax(vals, axis=0)
    hi = np.where(np.abs(hi - lo) < 1e-12, lo + 1.0, hi)
    return lo, hi

def scale_context(x: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    z = (sanitize_array(x, fill=0.0) - lo) / (hi - lo)
    return np.clip(z, 0.0, 1.0)

class RealHumanEnvironment:
    def __init__(self, data: pd.DataFrame, feature_df: Optional[pd.DataFrame], m: int = NUM_ARMS, reward_col: str = DEFAULT_REWARD_COL, seed: int = 0, scaler: Optional[Tuple[np.ndarray, np.ndarray]] = None, shuffle: bool = True, calibration_image_names: Optional[np.ndarray] = None):
        self.data = data.copy()
        self.m = int(m)
        self.rng = np.random.default_rng(seed)
        self.alpha_values = np.linspace(0.01, 1.0, self.m)
        self.feature_cols = CLASS_COLS + ['worker_encoding', 'hour_of_day', 'day_of_week', 'month', 'relative_time']
        for col in self.feature_cols:
            if col not in self.data.columns:
                self.data[col] = 0.0
        if 'image_name' in self.data.columns:
            self.data['image_name'] = self.data['image_name'].astype(str)
        if shuffle:
            self.data = self.data.sample(frac=1.0, random_state=seed).reset_index(drop=True)
        else:
            self.data = self.data.reset_index(drop=True)
        self.reward_col = reward_col if reward_col in self.data.columns else ('reward' if 'reward' in self.data.columns else reward_col)
        self.lo, self.hi = scaler if scaler is not None else fit_scaler(self.data, self.feature_cols)
        self.feature_dim = len(self.feature_cols)
        self.n = len(self.data)
        self.idx = 0
        self.sorted_labels, self.category_map, self.probability_map = build_feature_maps(feature_df)
        if 'image_name' in self.data.columns:
            for img, part in self.data.groupby('image_name'):
                if img not in self.sorted_labels:
                    if all(c in part.columns for c in CLASS_COLS):
                        probs = sanitize_array(part.iloc[0][CLASS_COLS].values, fill=0.0)
                        order = np.argsort(probs)[::-1]
                        self.sorted_labels[str(img)] = [CLASS_COLS[i] for i in order]
                        self.probability_map[str(img)] = probs
                    else:
                        self.sorted_labels[str(img)] = CLASS_COLS.copy()
                if img not in self.category_map and 'category' in part.columns:
                    self.category_map[str(img)] = str(part.iloc[0]['category'])
        self.calibration_thresholds = compute_calibration_thresholds(feature_df, self.alpha_values, calibration_image_names)
        self.max_set_size = int(self.data['set'].max()) if 'set' in self.data.columns and len(self.data) else len(CLASS_COLS)
        self.max_set_size = max(1, min(self.max_set_size, len(CLASS_COLS)))
        if 'set' not in self.data.columns:
            self.data['set'] = self.max_set_size
        if self.reward_col not in self.data.columns:
            self.data[self.reward_col] = 0.0
        self.reward_means = self.data.groupby(['image_name', 'set'])[self.reward_col].mean().to_dict() if 'image_name' in self.data.columns else {}
        self.reward_values = self.data.groupby(['image_name', 'set'])[self.reward_col].apply(lambda s: s.astype(float).to_numpy()).to_dict() if 'image_name' in self.data.columns else {}
        self.available_sets = self.data.groupby('image_name')['set'].apply(lambda s: np.asarray(sorted(s.unique()), dtype=int)).to_dict() if 'image_name' in self.data.columns else {}
    def context_from_row(self, row: pd.Series) -> np.ndarray:
        return scale_context(row[self.feature_cols].values.astype(float), self.lo, self.hi)
    def next_sample(self) -> Tuple[np.ndarray, str, str]:
        if self.n == 0:
            return np.zeros(self.feature_dim), '', ''
        if self.idx >= self.n:
            self.idx = 0
        row = self.data.iloc[self.idx]
        self.idx += 1
        img = str(row['image_name']) if 'image_name' in row.index else str(self.idx - 1)
        label = str(row['category']) if 'category' in row.index else self.category_map.get(img, '')
        return self.context_from_row(row), img, label
    def sample_contexts(self, n: int) -> List[Tuple[np.ndarray, str, str]]:
        out = []
        for _ in range(n):
            out.append(self.next_sample())
        return out
    def prediction_set(self, image_name: str, arm_idx: int) -> set:
        arm_idx = int(np.clip(arm_idx, 0, self.m - 1))
        image_name = str(image_name)
        if self.calibration_thresholds is not None and image_name in self.probability_map:
            threshold = float(self.calibration_thresholds[arm_idx])
            probs = sanitize_array(self.probability_map[image_name], fill=0.0)
            labels = [label for label, prob in zip(CLASS_COLS, probs) if 1.0 - prob <= threshold + 1e-12]
            if not labels:
                labels = self.sorted_labels.get(image_name, CLASS_COLS)[:1]
            order = self.sorted_labels.get(image_name, CLASS_COLS)
            labels = sorted(labels, key=lambda z: order.index(z) if z in order else len(order))
            return set(labels)
        set_size = int(np.ceil((self.m - arm_idx) * self.max_set_size / self.m))
        set_size = max(1, min(set_size, self.max_set_size))
        return set(self.sorted_labels.get(image_name, CLASS_COLS)[:set_size])
    def set_size(self, image_name: str, arm_idx: int) -> int:
        return max(1, min(len(self.prediction_set(image_name, arm_idx)), self.max_set_size))
    def nearest_set(self, image_name: str, set_size: int) -> int:
        arr = self.available_sets.get(str(image_name))
        if arr is None or len(arr) == 0:
            return int(set_size)
        return int(arr[np.argmin(np.abs(arr - int(set_size)))])
    def mean_reward(self, image_name: str, arm_idx: int) -> float:
        s = self.set_size(image_name, arm_idx)
        key = (str(image_name), s)
        if key not in self.reward_means:
            key = (str(image_name), self.nearest_set(image_name, s))
        val = float(self.reward_means.get(key, 0.0))
        return float(np.clip(val, 0.0, 1.0))
    def sample_reward(self, image_name: str, arm_idx: int) -> float:
        s = self.set_size(image_name, arm_idx)
        key = (str(image_name), s)
        if key not in self.reward_values:
            key = (str(image_name), self.nearest_set(image_name, s))
        values = self.reward_values.get(key)
        if values is None or len(values) == 0:
            val = self.mean_reward(image_name, arm_idx)
        else:
            val = float(values[int(self.rng.integers(0, len(values)))])
        val = float(np.clip(val, 0.0, 1.0))
        if FEEDBACK_MODE == 'binary':
            return float(int(round(val)))
        return val
    def coverage(self, image_name: str, true_label: str, arm_idx: int) -> bool:
        if not true_label:
            true_label = self.category_map.get(str(image_name), '')
        if not true_label:
            return True
        return str(true_label) in self.prediction_set(image_name, arm_idx)
    def alpha_dagger(self, image_name: str, true_label: str) -> int:
        ok = [i for i in range(self.m) if self.coverage(image_name, true_label, i)]
        return max(ok) if ok else -1
    def oracle_reward(self, image_name: str) -> float:
        return float(max(self.mean_reward(image_name, i) for i in range(self.m)))

class ArmStats:
    def __init__(self, m: int, prior: float = 0.5, prior_count: float = 1.0):
        self.m = int(m)
        self.sums = np.zeros(self.m, dtype=float)
        self.counts = np.zeros(self.m, dtype=float)
        self.prior = float(prior)
        self.prior_count = float(prior_count)
    def copy_scaled(self, scale: float) -> 'ArmStats':
        out = ArmStats(self.m, self.prior, self.prior_count)
        out.sums = self.sums * scale
        out.counts = self.counts * scale
        return out
    def update(self, arm: int, reward: float, weight: float = 1.0) -> None:
        if weight <= 0:
            return
        a = int(np.clip(arm, 0, self.m - 1))
        self.sums[a] += float(weight) * float(reward)
        self.counts[a] += float(weight)
    def mean(self) -> np.ndarray:
        return (self.sums + self.prior * self.prior_count) / np.maximum(self.counts + self.prior_count, 1e-12)
    def total(self) -> float:
        return float(np.sum(self.counts))

class Group:
    def __init__(self, group_id: int, low: np.ndarray, high: np.ndarray, m: int, depth: int = 0):
        self.group_id = int(group_id)
        self.low = np.asarray(low, dtype=float)
        self.high = np.asarray(high, dtype=float)
        self.depth = int(depth)
        self.m = int(m)
        self.stats = ArmStats(m)
        self.visits = 0
        self.contexts = []
        self.rewards = []
        self.images = []
        self.arms = []
        self.left = None
        self.right = None
        self.L = 0
        self.U = m - 1
        self.active = np.ones(m, dtype=bool)
    def is_leaf(self) -> bool:
        return self.left is None and self.right is None
    def contains(self, x: np.ndarray) -> bool:
        return bool(np.all(x >= self.low - 1e-12) and np.all(x <= self.high + 1e-12))
    def center(self) -> np.ndarray:
        return (self.low + self.high) / 2.0
    def side_lengths(self) -> np.ndarray:
        return np.maximum(self.high - self.low, 0.0)
    def diameter(self) -> float:
        d = max(1, len(self.low))
        return float(np.linalg.norm(self.side_lengths()) / np.sqrt(d))

class AdaptivePartition:
    def __init__(self, m: int, feature_dim: int, horizon: int, c_sigma: float = 1.0, eta: float = 0.18, holder_l: float = 1.0, beta: float = 1.0, min_split_samples: int = 25, max_depth: int = 8, c_ar: float = 0.5):
        self.m = int(m)
        self.feature_dim = int(feature_dim)
        self.horizon = int(horizon)
        self.c_sigma = float(c_sigma)
        self.eta = float(eta)
        self.holder_l = float(holder_l)
        self.beta = float(beta)
        self.min_split_samples = int(min_split_samples)
        self.max_depth = int(max_depth)
        self.c_ar = float(c_ar)
        self.next_group_id = 1
        self.root = Group(0, np.zeros(self.feature_dim), np.ones(self.feature_dim), self.m, 0)
        self.leaves = [self.root]
    def assign(self, x: np.ndarray) -> Group:
        g = self.root
        while not g.is_leaf():
            if g.left is not None and g.left.contains(x):
                g = g.left
            elif g.right is not None and g.right.contains(x):
                g = g.right
            else:
                dl = np.linalg.norm(x - g.left.center()) if g.left is not None else np.inf
                dr = np.linalg.norm(x - g.right.center()) if g.right is not None else np.inf
                g = g.left if dl <= dr else g.right
        return g
    def kernel_weight(self, source: Group, target: Group) -> float:
        h = max(source.diameter(), 1e-6)
        dist = float(np.linalg.norm(source.center() - target.center()))
        return float(np.exp(-(dist ** 2) / (2.0 * h ** 2)))
    def effective_n(self, group: Group) -> float:
        ns = []
        ws = []
        for h in self.leaves:
            n = max(float(h.visits), float(np.sum(h.stats.counts)), 1e-12)
            w = self.kernel_weight(group, h)
            ns.append(n)
            ws.append(w)
        ns = np.asarray(ns, dtype=float)
        ws = np.asarray(ws, dtype=float)
        num = float(np.sum(ws * ns) ** 2)
        den = float(np.sum((ws ** 2) * ns))
        return max(float(group.visits), num / max(den, 1e-12), 1.0)
    def pooled_mean(self, group: Group) -> np.ndarray:
        sums = np.zeros(self.m, dtype=float)
        counts = np.zeros(self.m, dtype=float)
        for h in self.leaves:
            w = self.kernel_weight(group, h)
            sums += w * h.stats.sums
            counts += w * h.stats.counts
        return (sums + 0.5) / np.maximum(counts + 1.0, 1e-12)
    def update(self, group: Group, x: np.ndarray, image_name: str, arm: int, reward: float, weight: float = 1.0) -> None:
        group.stats.update(arm, reward, weight)
        if weight >= 1.0:
            group.visits += 1
            group.contexts.append(np.asarray(x, dtype=float).copy())
            group.rewards.append(float(reward))
            group.images.append(str(image_name))
            group.arms.append(int(arm))
    def share(self, source: Group, arm: int, reward: float) -> None:
        for h in self.leaves:
            if h.group_id == source.group_id:
                continue
            w = self.kernel_weight(source, h)
            if w > 1e-4:
                h.stats.update(arm, reward, 0.2 * w)
    def counterfactual_update(self, env: RealHumanEnvironment, group: Group, image_name: str, true_label: str, arm: int, reward: float, active: Optional[np.ndarray] = None) -> None:
        chosen_alpha = env.alpha_values[int(arm)]
        dagger = env.alpha_dagger(image_name, true_label)
        covered = env.coverage(image_name, true_label, int(arm))
        if active is None:
            active = np.ones(self.m, dtype=bool)
        bandwidth = max(0.05, 0.15 * group.diameter() + 0.03)
        base_mean = self.pooled_mean(group)[int(arm)]
        for j in np.where(active)[0]:
            if j == int(arm):
                continue
            alpha = env.alpha_values[int(j)]
            w = float(np.exp(-((alpha - chosen_alpha) ** 2) / (2.0 * bandwidth ** 2)))
            if w <= 1e-5:
                continue
            val = None
            if covered:
                if dagger >= 0 and int(arm) <= j <= dagger:
                    val = max(float(reward), float(base_mean))
                elif j <= int(arm):
                    val = min(float(reward), float(base_mean))
            else:
                if dagger < 0 or j > dagger:
                    val = 0.0
            if val is not None:
                group.stats.update(int(j), float(np.clip(val, 0.0, 1.0)), 0.5 * w)
    def vms_dimension(self, group: Group) -> int:
        side = group.side_lengths()
        max_side = float(np.max(side)) if side.size else 0.0
        eligible = np.where(side >= self.c_ar * max_side - 1e-12)[0]
        if eligible.size == 0:
            return int(np.argmax(side))
        if len(group.contexts) < 4:
            return int(eligible[np.argmax(side[eligible])])
        x = np.vstack(group.contexts)
        r = np.asarray(group.rewards, dtype=float)
        best_dim = int(eligible[0])
        best_score = -np.inf
        for dim in eligible:
            mid = (group.low[dim] + group.high[dim]) / 2.0
            left = x[:, dim] <= mid
            right = ~left
            if left.sum() < 2 or right.sum() < 2:
                score = -np.inf
            else:
                ml = float(np.mean(r[left]))
                mr = float(np.mean(r[right]))
                score = float(left.sum() * right.sum()) / max(1.0, float(len(r) ** 2)) * (ml - mr) ** 2
                score += 1e-9 * float(side[dim])
            if score > best_score:
                best_score = score
                best_dim = int(dim)
        if not np.isfinite(best_score):
            best_dim = int(eligible[np.argmax(side[eligible])])
        return best_dim
    def maybe_split(self, group: Group, t: int) -> None:
        if not group.is_leaf() or group.visits < self.min_split_samples or group.depth >= self.max_depth:
            return
        dg = max(group.diameter(), 1e-12)
        neff = self.effective_n(group)
        uncertainty = self.c_sigma * np.sqrt(np.log(max(self.m * max(t, 2), 3.0)) / max(neff, 1.0))
        bias = self.eta * self.holder_l * (dg ** self.beta)
        if uncertainty > bias:
            return
        side = group.side_lengths()
        if float(np.max(side)) < 1e-4:
            return
        dim = self.vms_dimension(group)
        mid = (group.low[dim] + group.high[dim]) / 2.0
        low_l = group.low.copy()
        high_l = group.high.copy()
        high_l[dim] = mid
        low_r = group.low.copy()
        high_r = group.high.copy()
        low_r[dim] = mid
        left = Group(self.next_group_id, low_l, high_l, self.m, group.depth + 1)
        self.next_group_id += 1
        right = Group(self.next_group_id, low_r, high_r, self.m, group.depth + 1)
        self.next_group_id += 1
        if group.contexts:
            x = np.vstack(group.contexts)
            mask = x[:, dim] <= mid
            frac_l = float(mask.mean())
        else:
            mask = np.array([], dtype=bool)
            frac_l = 0.5
        frac_l = float(np.clip(frac_l, 0.05, 0.95))
        frac_r = 1.0 - frac_l
        left.stats = group.stats.copy_scaled(frac_l)
        right.stats = group.stats.copy_scaled(frac_r)
        left.L, left.U, left.active = group.L, group.U, group.active.copy()
        right.L, right.U, right.active = group.L, group.U, group.active.copy()
        for i, ctx in enumerate(group.contexts):
            target = left if mask[i] else right
            target.contexts.append(ctx)
            target.rewards.append(group.rewards[i])
            target.images.append(group.images[i])
            target.arms.append(group.arms[i])
            target.visits += 1
        group.left = left
        group.right = right
        self.leaves = [g for g in self.leaves if g.group_id != group.group_id] + [left, right]

class AGCBSequentialHalving:
    def __init__(self, env: RealHumanEnvironment, budget: int = HORIZON):
        self.env = env
        self.m = env.m
        self.partition = AdaptivePartition(self.m, env.feature_dim, budget, min_split_samples=25)
        self.budget = int(budget)
    def select_arm_group(self, group: Group) -> int:
        if group.U <= group.L:
            return int(group.L)
        return int((group.L + group.U) // 2)
    def run(self) -> None:
        for t in range(1, self.budget + 1):
            x, img, label = self.env.next_sample()
            g = self.partition.assign(x)
            arm = self.select_arm_group(g)
            reward = self.env.sample_reward(img, arm)
            self.partition.update(g, x, img, arm, reward, 1.0)
            self.partition.counterfactual_update(self.env, g, img, label, arm, reward)
            self.partition.share(g, arm, reward)
            if g.U > g.L:
                means = self.partition.pooled_mean(g)
                if means[arm] >= means[g.L]:
                    g.L = max(g.L, arm)
                else:
                    g.U = min(g.U, max(g.L, arm - 1))
            self.partition.maybe_split(g, t)
    def select_arm(self, x: np.ndarray) -> int:
        g = self.partition.assign(x)
        means = self.partition.pooled_mean(g)
        L = max(0, min(g.L, self.m - 1))
        U = max(L, min(g.U, self.m - 1))
        idx = np.arange(L, U + 1)
        if idx.size == 0:
            idx = np.arange(self.m)
        return int(idx[np.argmax(means[idx])])

class AGCBUCB:
    def __init__(self, env: RealHumanEnvironment, horizon: int = HORIZON):
        self.env = env
        self.m = env.m
        self.horizon = int(horizon)
        self.partition = AdaptivePartition(self.m, env.feature_dim, horizon, min_split_samples=25)
        self.regret_history = []
    def run(self) -> float:
        total = 0.0
        for t in range(1, self.horizon + 1):
            x, img, label = self.env.next_sample()
            g = self.partition.assign(x)
            mean = self.partition.pooled_mean(g)
            counts = np.maximum(g.stats.counts, 0.0)
            bonus = np.sqrt(2.0 * np.log(t + 1.0) / np.maximum(counts + 1.0, 1.0))
            arm = int(np.argmax(mean + bonus))
            reward = self.env.sample_reward(img, arm)
            chosen_mean = self.env.mean_reward(img, arm)
            total += max(0.0, self.env.oracle_reward(img) - chosen_mean)
            self.regret_history.append(total)
            self.partition.update(g, x, img, arm, reward, 1.0)
            self.partition.counterfactual_update(self.env, g, img, label, arm, reward)
            self.partition.share(g, arm, reward)
            self.partition.maybe_split(g, t)
        return float(total)

class AGCBSuccessiveElimination:
    def __init__(self, env: RealHumanEnvironment, horizon: int = HORIZON):
        self.env = env
        self.m = env.m
        self.horizon = int(horizon)
        self.partition = AdaptivePartition(self.m, env.feature_dim, horizon, min_split_samples=25)
        self.regret_history = []
    def active_indices(self, group: Group) -> np.ndarray:
        idx = np.where(group.active)[0]
        if idx.size == 0:
            group.active[:] = True
            idx = np.arange(self.m)
        return idx
    def run(self) -> float:
        total = 0.0
        for t in range(1, self.horizon + 1):
            x, img, label = self.env.next_sample()
            g = self.partition.assign(x)
            active = self.active_indices(g)
            arm = int(active[len(active) // 2])
            reward = self.env.sample_reward(img, arm)
            chosen_mean = self.env.mean_reward(img, arm)
            total += max(0.0, self.env.oracle_reward(img) - chosen_mean)
            self.regret_history.append(total)
            self.partition.update(g, x, img, arm, reward, 1.0)
            self.partition.counterfactual_update(self.env, g, img, label, arm, reward, g.active)
            self.partition.share(g, arm, reward)
            means = self.partition.pooled_mean(g)
            counts = np.maximum(g.stats.counts, 1.0)
            rad = np.sqrt(2.0 * np.log(t + 2.0) / counts)
            best_lcb = float(np.max(means[active] - rad[active]))
            keep = (means + rad) >= best_lcb
            if keep.any():
                g.active &= keep
            self.partition.maybe_split(g, t)
        return float(total)

class GlobalBandit:
    def __init__(self, env: RealHumanEnvironment, horizon: int = HORIZON, use_cf: bool = False, mode: str = 'ucb'):
        self.env = env
        self.m = env.m
        self.horizon = int(horizon)
        self.use_cf = bool(use_cf)
        self.mode = mode
        self.stats = ArmStats(self.m)
        self.active = np.ones(self.m, dtype=bool)
        self.rng = np.random.default_rng(1000 + horizon + len(mode))
    def cf(self, img: str, label: str, arm: int, reward: float) -> None:
        if not self.use_cf:
            return
        dagger = self.env.alpha_dagger(img, label)
        covered = self.env.coverage(img, label, arm)
        chosen_alpha = self.env.alpha_values[arm]
        for j in np.where(self.active)[0]:
            if j == arm:
                continue
            w = float(np.exp(-((self.env.alpha_values[j] - chosen_alpha) ** 2) / (2.0 * 0.12 ** 2)))
            val = None
            if covered:
                if dagger >= 0 and arm <= j <= dagger:
                    val = reward
                elif j <= arm:
                    val = reward
            else:
                if dagger < 0 or j > dagger:
                    val = 0.0
            if val is not None:
                self.stats.update(int(j), float(val), 0.5 * w)
    def select(self, t: int) -> int:
        means = self.stats.mean()
        counts = np.maximum(self.stats.counts, 0.0)
        active = np.where(self.active)[0]
        if active.size == 0:
            self.active[:] = True
            active = np.arange(self.m)
        if self.mode == 'egreedy':
            if self.rng.random() < max(0.02, 0.2 / np.sqrt(t + 1.0)):
                return int(self.rng.choice(active))
            return int(active[np.argmax(means[active])])
        if self.mode == 'ts':
            samples = self.rng.normal(means, 1.0 / np.sqrt(np.maximum(counts + 1.0, 1.0)))
            return int(active[np.argmax(samples[active])])
        if self.mode == 'se':
            if self.use_cf:
                return int(active[len(active) // 2])
            return int(active[(t - 1) % len(active)])
        bonus = np.sqrt(2.0 * np.log(t + 1.0) / np.maximum(counts + 1.0, 1.0))
        return int(active[np.argmax(means[active] + bonus[active])])
    def step_eliminate(self, t: int) -> None:
        if self.mode != 'se':
            return
        active = np.where(self.active)[0]
        if active.size <= 1:
            return
        means = self.stats.mean()
        counts = np.maximum(self.stats.counts, 1.0)
        rad = np.sqrt(2.0 * np.log(t + 2.0) / counts)
        best_lcb = float(np.max(means[active] - rad[active]))
        keep = (means + rad) >= best_lcb
        if keep.any():
            self.active &= keep
    def run(self) -> float:
        total = 0.0
        for t in range(1, self.horizon + 1):
            x, img, label = self.env.next_sample()
            arm = self.select(t)
            reward = self.env.sample_reward(img, arm)
            total += max(0.0, self.env.oracle_reward(img) - self.env.mean_reward(img, arm))
            self.stats.update(arm, reward, 1.0)
            self.cf(img, label, arm, reward)
            self.step_eliminate(t)
        return float(total)
    def best_arm(self) -> int:
        return int(np.argmax(self.stats.mean()))
    def select_arm(self, x: np.ndarray) -> int:
        return self.best_arm()

class DiagonalLinearBandit:
    def __init__(self, env: RealHumanEnvironment, horizon: int = HORIZON, alpha: float = 1.0, mode: str = 'linucb', feature_dim: Optional[int] = None, seed: int = 0):
        self.env = env
        self.m = env.m
        self.horizon = int(horizon)
        self.alpha = float(alpha)
        self.mode = mode
        self.rng = np.random.default_rng(seed)
        self.random_w = None
        self.random_b = None
        base_dim = env.feature_dim
        if feature_dim is not None and feature_dim != base_dim:
            self.random_w = self.rng.normal(0.0, 1.0, size=(base_dim, feature_dim)) / np.sqrt(max(1, base_dim))
            self.random_b = self.rng.uniform(0.0, 2.0 * np.pi, size=feature_dim)
            self.d = feature_dim
        else:
            self.d = base_dim
        self.a = np.ones((self.m, self.d), dtype=float)
        self.b = np.zeros((self.m, self.d), dtype=float)
        self.counts = np.zeros(self.m, dtype=float)
        self.active = np.ones(self.m, dtype=bool)
    def phi(self, x: np.ndarray) -> np.ndarray:
        z = sanitize_array(x, fill=0.0).reshape(-1)
        if self.random_w is not None:
            z = np.sqrt(2.0 / self.d) * np.cos(z @ self.random_w + self.random_b)
        return z.astype(float)
    def score(self, x: np.ndarray, t: int) -> Tuple[np.ndarray, np.ndarray]:
        z = self.phi(x)
        theta = self.b / np.maximum(self.a, 1e-12)
        pred = theta @ z
        bonus = self.alpha * np.sqrt(np.sum((z ** 2) / np.maximum(self.a, 1e-12), axis=1) * np.log(t + 2.0))
        return pred, bonus
    def select(self, x: np.ndarray, t: int) -> int:
        pred, bonus = self.score(x, t)
        active = np.where(self.active)[0]
        if active.size == 0:
            self.active[:] = True
            active = np.arange(self.m)
        if self.mode in ('lints', 'neurallinear'):
            sample = self.rng.normal(pred, bonus + 1e-6)
            return int(active[np.argmax(sample[active])])
        if self.mode == 'linse':
            return int(active[(t - 1) % len(active)])
        return int(active[np.argmax((pred + bonus)[active])])
    def update(self, x: np.ndarray, arm: int, reward: float) -> None:
        z = self.phi(x)
        self.a[arm] += z ** 2
        self.b[arm] += reward * z
        self.counts[arm] += 1.0
    def eliminate(self, x: np.ndarray, t: int) -> None:
        if self.mode != 'linse':
            return
        pred, bonus = self.score(x, t)
        active = np.where(self.active)[0]
        if active.size <= 1:
            return
        best_lcb = float(np.max(pred[active] - bonus[active]))
        keep = (pred + bonus) >= best_lcb
        if keep.any():
            self.active &= keep
    def run(self) -> float:
        total = 0.0
        for t in range(1, self.horizon + 1):
            x, img, label = self.env.next_sample()
            arm = self.select(x, t)
            reward = self.env.sample_reward(img, arm)
            total += max(0.0, self.env.oracle_reward(img) - self.env.mean_reward(img, arm))
            self.update(x, arm, reward)
            self.eliminate(x, t)
        return float(total)
    def select_arm(self, x: np.ndarray) -> int:
        pred, _ = self.score(x, self.horizon + 1)
        return int(np.argmax(pred))

class PureExplorationLinear:
    def __init__(self, env: RealHumanEnvironment, budget: int = HORIZON, mode: str = 'linucbpe', alpha: float = 1.0, seed: int = 0):
        self.env = env
        self.m = env.m
        self.budget = int(budget)
        self.model = DiagonalLinearBandit(env, budget, alpha=alpha, mode='linucb', seed=seed)
        self.mode = mode
        self.rng = np.random.default_rng(seed)
    def run(self) -> None:
        for t in range(1, self.budget + 1):
            x, img, label = self.env.next_sample()
            pred, bonus = self.model.score(x, t)
            if self.mode == 'boed':
                arm = int(np.argmax(bonus))
            elif self.mode == 'ttts':
                samples = self.rng.normal(pred, bonus + 1e-6)
                top = np.argsort(samples)[-2:]
                arm = int(top[0] if self.rng.random() < 0.5 else top[1])
            elif self.mode == 'gap':
                arm = int(np.argmax(pred + 0.7 * bonus))
            else:
                arm = int(np.argmax(pred + bonus))
            reward = self.env.sample_reward(img, arm)
            self.model.update(x, arm, reward)
    def select_arm(self, x: np.ndarray) -> int:
        return self.model.select_arm(x)

class VanillaSequentialHalving:
    def __init__(self, env: RealHumanEnvironment, budget: int = HORIZON):
        self.env = env
        self.m = env.m
        self.budget = int(budget)
        self.stats = ArmStats(self.m)
    def run(self) -> None:
        active = list(range(self.m))
        phases = max(1, int(np.ceil(np.log2(max(2, self.m)))))
        remaining = self.budget
        for phase in range(phases):
            if len(active) <= 1 or remaining <= 0:
                break
            pulls = max(1, remaining // max(1, len(active) * (phases - phase)))
            for arm in list(active):
                for _ in range(pulls):
                    if remaining <= 0:
                        break
                    x, img, label = self.env.next_sample()
                    reward = self.env.sample_reward(img, arm)
                    self.stats.update(arm, reward, 1.0)
                    remaining -= 1
            means = self.stats.mean()[active]
            keep_n = max(1, int(np.ceil(len(active) / 2.0)))
            active = [active[i] for i in np.argsort(means)[-keep_n:]]
        while remaining > 0:
            arm = int(active[remaining % len(active)])
            x, img, label = self.env.next_sample()
            self.stats.update(arm, self.env.sample_reward(img, arm), 1.0)
            remaining -= 1
    def select_arm(self, x: np.ndarray) -> int:
        return int(np.argmax(self.stats.mean()))

def evaluate_simple(env: RealHumanEnvironment, algorithm: Any, n_eval: int = EVAL_SIZE) -> Tuple[float, float]:
    rewards = []
    regrets = []
    for x, img, label in env.sample_contexts(n_eval):
        arm = int(algorithm.select_arm(x))
        reward = env.mean_reward(img, arm)
        oracle = env.oracle_reward(img)
        rewards.append(reward)
        regrets.append(max(0.0, oracle - reward))
    return float(np.mean(rewards)), float(np.mean(regrets))

def make_envs(seed: int, data: pd.DataFrame, feature_df: Optional[pd.DataFrame], offset: int = 0) -> Tuple[RealHumanEnvironment, RealHumanEnvironment, Tuple[np.ndarray, np.ndarray], pd.DataFrame, pd.DataFrame]:
    train_data, test_data = split_train_test_by_image(data, seed)
    feature_cols = CLASS_COLS + ['worker_encoding', 'hour_of_day', 'day_of_week', 'month', 'relative_time']
    for col in feature_cols:
        if col not in train_data.columns:
            train_data[col] = 0.0
        if col not in test_data.columns:
            test_data[col] = 0.0
    scaler = fit_scaler(train_data, feature_cols)
    cal_images = train_data['image_name'].astype(str).unique() if 'image_name' in train_data.columns else None
    train_env = RealHumanEnvironment(train_data, feature_df, NUM_ARMS, DEFAULT_REWARD_COL, seed + offset, scaler, True, cal_images)
    eval_env = RealHumanEnvironment(test_data, feature_df, NUM_ARMS, DEFAULT_REWARD_COL, seed + 999 + offset, scaler, True, cal_images)
    return train_env, eval_env, scaler, train_data, test_data

def run_simple_once(seed: int, data: pd.DataFrame, feature_df: Optional[pd.DataFrame]) -> Tuple[Dict[str, Tuple[float, float]], Dict[str, float]]:
    train_env, eval_env, scaler, train_data, test_data = make_envs(seed, data, feature_df)
    results = {}
    times = {}
    def env_train(offset: int) -> RealHumanEnvironment:
        cal_images = train_data['image_name'].astype(str).unique() if 'image_name' in train_data.columns else None
        return RealHumanEnvironment(train_data, feature_df, NUM_ARMS, DEFAULT_REWARD_COL, seed + offset, scaler, True, cal_images)
    def env_eval(offset: int) -> RealHumanEnvironment:
        cal_images = train_data['image_name'].astype(str).unique() if 'image_name' in train_data.columns else None
        return RealHumanEnvironment(test_data, feature_df, NUM_ARMS, DEFAULT_REWARD_COL, seed + 1000 + offset, scaler, True, cal_images)
    specs = [
        ('Contextual-Gap Contextual', 'Contextual-Gap', lambda: PureExplorationLinear(env_train(10), HORIZON, 'gap', 0.9, seed + 10)),
        ('AGCB-SH', 'AGCB-SH', lambda: AGCBSequentialHalving(env_train(20), HORIZON)),
        ('Sequential Halving', 'Sequential Halving', lambda: VanillaSequentialHalving(env_train(30), HORIZON)),
        ('BOED', 'BOED', lambda: PureExplorationLinear(env_train(40), HORIZON, 'boed', 1.2, seed + 40)),
        ('TTTS-C', 'TTTS-C', lambda: PureExplorationLinear(env_train(50), HORIZON, 'ttts', 1.0, seed + 50)),
        ('LinUCB-PE', 'LinUCB-PE', lambda: PureExplorationLinear(env_train(60), HORIZON, 'linucbpe', 1.0, seed + 60)),
    ]
    for result_name, time_name, maker in specs:
        start = time.time()
        alg = maker()
        alg.run()
        times[time_name] = time.time() - start
        results[result_name] = evaluate_simple(env_eval(100 + len(results)), alg, EVAL_SIZE)
    return results, times

def run_cumulative_once(seed: int, data: pd.DataFrame, feature_df: Optional[pd.DataFrame]) -> Tuple[Dict[str, float], Dict[str, float]]:
    train_env, eval_env, scaler, train_data, test_data = make_envs(seed, data, feature_df)
    regrets = {}
    times = {}
    def env_train(offset: int) -> RealHumanEnvironment:
        cal_images = train_data['image_name'].astype(str).unique() if 'image_name' in train_data.columns else None
        return RealHumanEnvironment(train_data, feature_df, NUM_ARMS, DEFAULT_REWARD_COL, seed + offset, scaler, True, cal_images)
    specs = [
        ('AdaptiveGroupingUCB', lambda: AGCBUCB(env_train(10), HORIZON)),
        ('Adaptive Successive Elimination', lambda: AGCBSuccessiveElimination(env_train(20), HORIZON)),
        ('UCB (CF)', lambda: GlobalBandit(env_train(30), HORIZON, True, 'ucb')),
        ('UCB (Vanilla)', lambda: GlobalBandit(env_train(40), HORIZON, False, 'ucb')),
        ('Successive Elimination (CF)', lambda: GlobalBandit(env_train(50), HORIZON, True, 'se')),
        ('Successive Elimination (Vanilla)', lambda: GlobalBandit(env_train(60), HORIZON, False, 'se')),
        ('GPUCB', lambda: DiagonalLinearBandit(env_train(70), HORIZON, 1.2, 'gpucb', 32, seed + 70)),
        ('LinUCB', lambda: DiagonalLinearBandit(env_train(80), HORIZON, 1.0, 'linucb', None, seed + 80)),
        ('NeuralLinear', lambda: DiagonalLinearBandit(env_train(90), HORIZON, 0.8, 'neurallinear', 48, seed + 90)),
        ('epsilon-greedy', lambda: GlobalBandit(env_train(100), HORIZON, False, 'egreedy')),
        ('Thompson Sampling', lambda: GlobalBandit(env_train(110), HORIZON, False, 'ts')),
        ('Linear Thompson Sampling', lambda: DiagonalLinearBandit(env_train(120), HORIZON, 0.8, 'lints', None, seed + 120)),
        ('NeuralUCB', lambda: DiagonalLinearBandit(env_train(130), HORIZON, 1.1, 'neuralucb', 48, seed + 130)),
        ('Linear Successive Elimination', lambda: DiagonalLinearBandit(env_train(140), HORIZON, 1.0, 'linse', None, seed + 140)),
    ]
    for name, maker in specs:
        start = time.time()
        alg = maker()
        regrets[name] = alg.run()
        times[name] = time.time() - start
    return regrets, times

def write_simple_results(all_results: List[Dict[str, Tuple[float, float]]], all_times: List[Dict[str, float]], output_path: str = 'experiment_results.txt') -> None:
    names = ['AGCB-SH', 'Contextual-Gap Contextual', 'Sequential Halving', 'BOED', 'TTTS-C', 'LinUCB-PE']
    avg = {}
    for name in names:
        rewards = [r[name][0] for r in all_results if name in r]
        regrets = [r[name][1] for r in all_results if name in r]
        avg[name] = (float(np.mean(rewards)), float(np.mean(regrets)))
    time_names = ['Contextual-Gap', 'BOED', 'TTTS-C', 'LinUCB-PE', 'AGCB-SH', 'Sequential Halving']
    avg_times = {name: float(np.mean([t[name] for t in all_times if name in t])) for name in time_names}
    sorted_perf = sorted(names, key=lambda z: avg[z][1])
    sorted_times = sorted(time_names, key=lambda z: avg_times[z], reverse=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write('=' * 100 + '\n')
        f.write('Pure Exploration Contextual Bandit Experiment Detailed Results (Real Data)\n')
        f.write(f'Number of Experiments: {len(all_results)}\n')
        f.write('=' * 100 + '\n\n')
        f.write('1. Strategy Average Performance Comparison\n')
        f.write('=' * 80 + '\n')
        f.write(f'{"Strategy Name":<36}{"Average Reward"} {"Average Simple Regret"}\n')
        f.write('-' * 80 + '\n')
        for name in sorted_perf:
            f.write(f'{name:<36}{avg[name][0]:.4f} {avg[name][1]:.4f}\n')
        f.write('=' * 80 + '\n\n')
        f.write('2. Algorithm Runtime Statistics\n')
        f.write('=' * 80 + '\n')
        f.write(f'{"Algorithm Name":<31}{"Average Time(seconds)"}\n')
        f.write('-' * 60 + '\n')
        for name in sorted_times:
            f.write(f'{name:<31}{avg_times[name]:.2f}\n')

def write_cumulative_results(all_regrets: List[Dict[str, float]], all_times: List[Dict[str, float]], output_path: str = 'experiment_results.txt') -> None:
    names = ['AdaptiveGroupingUCB', 'Adaptive Successive Elimination', 'UCB (CF)', 'UCB (Vanilla)', 'Successive Elimination (CF)', 'Successive Elimination (Vanilla)', 'GPUCB', 'LinUCB', 'NeuralLinear', 'epsilon-greedy', 'Thompson Sampling', 'Linear Thompson Sampling', 'NeuralUCB', 'Linear Successive Elimination']
    avg_regret = {name: float(np.mean([r[name] for r in all_regrets if name in r])) for name in names}
    avg_time = {name: float(np.mean([t[name] for t in all_times if name in t])) for name in names}
    regret_order = sorted(names, key=lambda z: avg_regret[z])
    time_order = sorted(names, key=lambda z: avg_time[z], reverse=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write('=' * 100 + '\n')
        f.write('REAL DATA EXPERIMENT RESULTS (Cumulative Regret)\n')
        f.write('=' * 100 + '\n')
        f.write(f'Number of runs: {len(all_regrets)}\n')
        f.write('=' * 100 + '\n\n')
        f.write('AVERAGE FINAL CUMULATIVE REGRET\n')
        f.write('=' * 100 + '\n')
        f.write(f'{"Strategy":<60}{"Avg Final Regret":<20}\n')
        f.write('-' * 100 + '\n')
        for name in regret_order:
            f.write(f'{name:<60}{avg_regret[name]:<20.2f}\n')
        f.write('=' * 100 + '\n\n')
        f.write('ALGORITHM RUNTIME STATISTICS\n')
        f.write('=' * 100 + '\n')
        f.write(f'{"Algorithm":<60}{"Avg Time (s)":<20}\n')
        f.write('-' * 100 + '\n')
        for name in time_order:
            f.write(f'{name:<60}{avg_time[name]:<20.2f}\n')

def load_data(path: str = DEFAULT_DATA_PATH) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    data = pd.read_csv(path)
    if DEFAULT_REWARD_COL not in data.columns and DEFAULT_REWARD_COL == 'reward_continuous' and 'reward' in data.columns:
        data['reward_continuous'] = data['reward'].astype(float)
    return data

def main() -> None:
    data = load_data(DEFAULT_DATA_PATH)
    feature_df = load_feature_dataframe(DEFAULT_FEATURES_PATH)
    if REGRET_MODE == 'simple':
        all_results = []
        all_times = []
        for run in range(NUM_RUNS):
            results, times = run_simple_once(2026 + run, data, feature_df)
            all_results.append(results)
            all_times.append(times)
        write_simple_results(all_results, all_times, 'experiment_results.txt')
    else:
        all_regrets = []
        all_times = []
        for run in range(NUM_RUNS):
            regrets, times = run_cumulative_once(2026 + run, data, feature_df)
            all_regrets.append(regrets)
            all_times.append(times)
        write_cumulative_results(all_regrets, all_times, 'experiment_results.txt')

if __name__ == '__main__':
    main()
