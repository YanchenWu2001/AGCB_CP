import numpy as np
import pandas as pd
import time
import warnings
from typing import Dict, List, Tuple, Any, Optional

warnings.filterwarnings("ignore")

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
except Exception:
    torch = None
    nn = None
    optim = None


CLASS_COLS = [
    "knife", "keyboard", "elephant", "bicycle", "airplane", "clock", "oven",
    "chair", "bear", "boat", "cat", "bottle", "truck", "car", "bird", "dog"
]

DEFAULT_DATA_PATH = "human_data_pool_processed_continuous.csv"
DEFAULT_FEATURES_PATH = "vgg19_epoch10_preds.xlsx"
DEFAULT_OUTPUT_PATH = "experiment_results.txt"
DEFAULT_REWARD_COL = "reward_continuous"


def load_feature_dataframe(features_path: str = DEFAULT_FEATURES_PATH) -> pd.DataFrame:
    if features_path.endswith((".xlsx", ".xls")):
        return pd.read_excel(features_path, sheet_name="vgg19_epoch10_preds")
    return pd.read_csv(features_path)


def load_sorted_labels(features_path: str = DEFAULT_FEATURES_PATH) -> Dict[str, List[str]]:
    df = load_feature_dataframe(features_path)
    sorted_labels = {}
    for _, row in df.iterrows():
        probs = row[CLASS_COLS].values.astype(float)
        sorted_indices = np.argsort(probs)[::-1]
        sorted_labels[row["image_name"]] = [CLASS_COLS[i] for i in sorted_indices]
    return sorted_labels


def load_category_map(features_path: str = DEFAULT_FEATURES_PATH) -> Dict[str, str]:
    df = load_feature_dataframe(features_path)
    return dict(zip(df["image_name"], df["category"]))


def compute_calibration_thresholds(
    feature_df: pd.DataFrame,
    alpha_values: np.ndarray,
    image_names: Optional[List[str]] = None,
) -> np.ndarray:
    if image_names is not None:
        feature_df = feature_df[feature_df["image_name"].isin(set(image_names))].copy()
    scores = []
    for _, row in feature_df.iterrows():
        label = row.get("category", None)
        if label in CLASS_COLS:
            score = 1.0 - float(row[label])
            scores.append(score)
    if not scores:
        scores = [0.0, 1.0]
    scores = np.asarray(scores, dtype=float)
    quantile_levels = np.clip(1.0 - alpha_values, 0.0, 1.0)
    try:
        thresholds = np.quantile(scores, quantile_levels, method="higher")
    except TypeError:
        thresholds = np.quantile(scores, quantile_levels, interpolation="higher")
    thresholds = np.minimum.accumulate(thresholds)
    return thresholds.astype(float)


def prepare_data(data: pd.DataFrame, reward_col: str, seed: int, noise_std: float = 0.1) -> pd.DataFrame:
    data = data.copy()
    rng = np.random.default_rng(seed)
    if reward_col not in data.columns:
        if "reward" in data.columns:
            base_reward = data["reward"].astype(float).to_numpy()
        else:
            base_reward = np.zeros(len(data), dtype=float)
        data[reward_col] = np.clip(base_reward + rng.normal(0.0, noise_std, len(data)), 0.0, 1.0)
    return data


def sample_run_data_by_image(
    data: pd.DataFrame,
    seed: int,
    image_fraction: float = 0.8,
    bootstrap: bool = False,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    image_names = np.array(sorted(data["image_name"].dropna().unique()))
    if len(image_names) == 0:
        return data.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    if bootstrap:
        sample_size = max(1, int(round(len(image_names) * image_fraction)))
        selected_images = rng.choice(image_names, size=sample_size, replace=True)
        sampled_parts = []
        for img in selected_images:
            sampled_parts.append(data[data["image_name"] == img])
        run_data = pd.concat(sampled_parts, axis=0).reset_index(drop=True)
    else:
        sample_size = max(1, int(round(len(image_names) * min(max(image_fraction, 0.0), 1.0))))
        selected_images = rng.choice(image_names, size=sample_size, replace=False)
        run_data = data[data["image_name"].isin(set(selected_images))].copy()
    return run_data.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def normalize_feature_columns(data: pd.DataFrame, feature_cols: List[str]) -> pd.DataFrame:
    data = data.copy()
    for col in feature_cols:
        if col in CLASS_COLS:
            continue
        values = data[col].astype(float)
        min_value = values.min()
        max_value = values.max()
        if max_value > min_value:
            data[col] = (values - min_value) / (max_value - min_value)
        else:
            data[col] = 0.0
    return data


class RealHumanExpertSystem:
    def __init__(
        self,
        data: pd.DataFrame,
        sorted_labels: Dict[str, List[str]],
        category_map: Dict[str, str],
        thresholds: np.ndarray,
        alpha_values: np.ndarray,
        reward_col: str = DEFAULT_REWARD_COL,
        seed: int = 0,
    ):
        self.data = data.copy().reset_index(drop=True)
        self.sorted_labels = sorted_labels
        self.category_map = category_map
        self.thresholds = np.asarray(thresholds, dtype=float)
        self.alpha_values = np.asarray(alpha_values, dtype=float)
        self.m = len(alpha_values)
        self.reward_col = reward_col
        self.rng = np.random.default_rng(seed)

        self.feature_cols = [
            "knife", "keyboard", "elephant", "bicycle", "airplane",
            "clock", "oven", "chair", "bear", "boat", "cat", "bottle",
            "truck", "car", "bird", "dog",
            "worker_encoding", "hour_of_day", "day_of_week", "month", "relative_time",
        ]
        self.feature_dim = len(self.feature_cols)
        self.n_samples = len(self.data)
        self.current_index = 0
        self.pending_samples = []
        self.current_image = None
        self.optimal_cache = {}
        self.image_prob_map = self._build_image_probability_map()
        self.candidate_indices = self._build_candidate_indices()
        self.image_set_reward_mean = self._build_image_set_reward_means()

    def _build_image_probability_map(self) -> Dict[str, Dict[str, float]]:
        prob_map = {}
        if "image_name" not in self.data.columns:
            return prob_map
        first_rows = self.data.drop_duplicates("image_name")
        for _, row in first_rows.iterrows():
            image_name = row["image_name"]
            prob_map[image_name] = {}
            for label in CLASS_COLS:
                if label in row.index:
                    prob_map[image_name][label] = float(row[label])
        return prob_map

    def _build_candidate_indices(self) -> Dict[Tuple[str, int], np.ndarray]:
        index_map = {}
        if "image_name" not in self.data.columns or "set" not in self.data.columns:
            return index_map
        for key, group in self.data.groupby(["image_name", "set"]):
            index_map[(key[0], int(key[1]))] = group.index.to_numpy()
        return index_map

    def _build_image_set_reward_means(self) -> Dict[Tuple[str, int], float]:
        means = {}
        if "set" not in self.data.columns or self.reward_col not in self.data.columns:
            return means
        grouped = self.data.groupby(["image_name", "set"])[self.reward_col].mean()
        for key, value in grouped.items():
            means[(key[0], int(key[1]))] = float(value)
        return means

    def clone(self, seed: int) -> "RealHumanExpertSystem":
        return RealHumanExpertSystem(
            self.data,
            self.sorted_labels,
            self.category_map,
            self.thresholds,
            self.alpha_values,
            self.reward_col,
            seed,
        )

    def generate_features(self, n_samples: int) -> np.ndarray:
        if n_samples <= 0:
            return np.empty((0, self.feature_dim), dtype=float)
        features = []
        for _ in range(n_samples):
            if self.current_index >= self.n_samples:
                self.current_index = 0
            row = self.data.iloc[self.current_index]
            x = row[self.feature_cols].values.astype(float).reshape(1, -1)
            img = row["image_name"]
            self.pending_samples.append((x.copy(), img))
            self.current_image = img
            features.append(x)
            self.current_index += 1
        return np.vstack(features)

    def get_true_label(self, x: Optional[np.ndarray] = None) -> str:
        return self.category_map.get(self.current_image, "")

    def get_prediction_set_for_image(self, image_name: str, arm_idx: int) -> set:
        labels = self.sorted_labels.get(image_name, [])
        probabilities = self.image_prob_map.get(image_name, {})
        threshold = self.thresholds[arm_idx]
        selected = []
        for label in labels:
            if label not in probabilities:
                continue
            if 1.0 - probabilities[label] <= threshold:
                selected.append(label)
        return set(selected)

    def get_prediction_set_for_alpha(self, x: np.ndarray, alpha_idx: int) -> set:
        return self.get_prediction_set_for_image(self.current_image, alpha_idx)

    def create_prediction_set(self, x: np.ndarray, alpha_idx: int) -> Tuple[set, float]:
        pred_set = self.get_prediction_set_for_alpha(x, alpha_idx)
        return pred_set, self.thresholds[alpha_idx]

    def _fallback_reward(self, image_name: str, set_size: int) -> float:
        key = (image_name, set_size)
        if key in self.image_set_reward_mean:
            return self.image_set_reward_mean[key]
        available = [(abs(k[1] - set_size), value) for k, value in self.image_set_reward_mean.items() if k[0] == image_name]
        if available:
            available.sort(key=lambda item: item[0])
            return float(available[0][1])
        return 0.0

    def get_expert_reward(self, x: np.ndarray, arm_idx: int) -> Tuple[str, float, set]:
        if not self.pending_samples:
            raise ValueError("No pending sample. Call generate_features before get_expert_reward.")
        _, image_name = self.pending_samples.pop(0)
        self.current_image = image_name
        true_label = self.get_true_label(x)
        pred_set = self.get_prediction_set_for_image(image_name, arm_idx)
        if true_label not in pred_set or len(pred_set) == 0:
            return "", 0.0, pred_set
        set_size = min(max(len(pred_set), 1), len(CLASS_COLS))
        candidate_indices = self.candidate_indices.get((image_name, set_size), np.array([], dtype=int))
        if len(candidate_indices) == 0:
            return "", self._fallback_reward(image_name, set_size), pred_set
        row_idx = int(candidate_indices[int(self.rng.integers(0, len(candidate_indices)))])
        row = self.data.loc[row_idx]
        prediction = row["prediction"] if "prediction" in row.index else ""
        reward = float(row[self.reward_col])
        return prediction, float(np.clip(reward, 0.0, 1.0)), pred_set

    def get_expected_reward_for_arm(self, image_name: str, arm_idx: int) -> float:
        true_label = self.category_map.get(image_name, "")
        pred_set = self.get_prediction_set_for_image(image_name, arm_idx)
        if true_label not in pred_set or len(pred_set) == 0:
            return 0.0
        set_size = min(max(len(pred_set), 1), len(CLASS_COLS))
        return float(np.clip(self._fallback_reward(image_name, set_size), 0.0, 1.0))

    def get_optimal_alpha_for_x(self, x: np.ndarray, n_trials: int = 20) -> Tuple[int, float]:
        image_name = self.current_image
        if image_name in self.optimal_cache:
            return self.optimal_cache[image_name]
        rewards = np.array([self.get_expected_reward_for_arm(image_name, arm) for arm in range(self.m)])
        best_arm = int(np.argmax(rewards))
        best_reward = float(rewards[best_arm])
        self.optimal_cache[image_name] = (best_arm, best_reward)
        return best_arm, best_reward


class StrictCounterfactualInference:
    def __init__(self, kernel_bandwidth: float = 0.5, min_weight: float = 0.01, use_soft_threshold: bool = True):
        self.kernel_bandwidth = kernel_bandwidth
        self.min_weight = min_weight
        self.use_soft_threshold = use_soft_threshold

    def kernel_weight(self, alpha_t: float, alpha: float, scale_factor: float = 1.0) -> float:
        bandwidth = max(self.kernel_bandwidth * scale_factor, 1e-8)
        distance = abs(alpha_t - alpha)
        return float(np.exp(-(distance ** 2) / (2.0 * bandwidth ** 2)))

    def infer_rewards(
        self,
        expert_system: RealHumanExpertSystem,
        chosen_arm: int,
        reward: float,
        true_label: str,
        chosen_pred_set: set,
        x: np.ndarray,
        active_arms: List[int],
    ) -> Dict[int, Tuple[float, float]]:
        inferred = {}
        chosen_alpha = expert_system.alpha_values[chosen_arm]
        chosen_covers = true_label in chosen_pred_set
        success = reward > 0.5 if self.use_soft_threshold else reward > 0.0

        for arm_idx in active_arms:
            if arm_idx == chosen_arm:
                continue
            target_pred_set = expert_system.get_prediction_set_for_alpha(x, arm_idx)
            target_covers = true_label in target_pred_set
            arm_alpha = expert_system.alpha_values[arm_idx]

            if not target_covers:
                inferred[arm_idx] = (0.0, 1.0)
                continue

            if chosen_covers and success and arm_alpha > chosen_alpha:
                weight = self.kernel_weight(chosen_alpha, arm_alpha)
                if weight >= self.min_weight:
                    inferred[arm_idx] = (reward, weight)
            elif chosen_covers and (not success) and arm_alpha < chosen_alpha:
                weight = self.kernel_weight(chosen_alpha, arm_alpha)
                if weight >= self.min_weight:
                    inferred[arm_idx] = (reward, weight)

        return inferred


class AlgorithmBase:
    def __init__(self, m: int, alpha_values: np.ndarray, expert_system: RealHumanExpertSystem, use_counterfactual: bool = False):
        self.m = m
        self.alpha_values = alpha_values
        self.expert_system = expert_system
        self.use_counterfactual = use_counterfactual
        self.cf_inference = StrictCounterfactualInference()

    def select_arm(self, x: np.ndarray) -> int:
        return int(np.random.randint(self.m))

    def update(self, arm: int, reward: float, x: np.ndarray, true_label: str, pred_set: set):
        pass

    def run(self, T: int) -> Tuple[List[float], List[float]]:
        rewards = []
        cumulative_regrets = []
        cumulative_regret = 0.0
        for _ in range(T):
            x = self.expert_system.generate_features(1)[0]
            _, optimal_reward = self.expert_system.get_optimal_alpha_for_x(x)
            arm = self.select_arm(x)
            true_label = self.expert_system.get_true_label(x)
            _, reward, pred_set = self.expert_system.get_expert_reward(x, arm)
            self.update(arm, reward, x, true_label, pred_set)
            cumulative_regret += optimal_reward - reward
            rewards.append(reward)
            cumulative_regrets.append(cumulative_regret)
        return rewards, cumulative_regrets


class UCB(AlgorithmBase):
    def __init__(
        self,
        m: int,
        alpha_values: np.ndarray,
        expert_system: RealHumanExpertSystem,
        exploration_param: float = 2.0,
        use_counterfactual: bool = False,
        beta = 10,
    ):
        super().__init__(m, alpha_values, expert_system, use_counterfactual)
        self.exploration_param = exploration_param
        self.reward_sums = np.zeros(m)
        self.counts = np.zeros(m)
        self.beta = beta
        self.t = 0

    def _estimate(self, arm: int) -> float:
        return self.reward_sums[arm] / self.counts[arm] if self.counts[arm] > 0 else 0.0

    def select_arm(self, x: np.ndarray) -> int:
        self.t += 1
        unpulled = np.where(self.counts <= 0)[0]
        if len(unpulled) > 0:
            return int(unpulled[0])
        estimates = self.reward_sums / np.maximum(self.counts, 1e-12)
        bonuses = self.beta * self.exploration_param * np.sqrt(np.log(max(self.t, 2)) / np.maximum(self.counts, 1e-12))
        return int(np.argmax(estimates + bonuses))

    def update(self, arm: int, reward: float, x: np.ndarray, true_label: str, pred_set: set):
        self.reward_sums[arm] += reward
        self.counts[arm] += 1.0
        if self.use_counterfactual:
            inferred = self.cf_inference.infer_rewards(
                self.expert_system, arm, reward, true_label, pred_set, x, list(range(self.m))
            )
            for inf_arm, (inf_reward, weight) in inferred.items():
                self.reward_sums[inf_arm] += inf_reward * weight
                self.counts[inf_arm] += weight


class ThompsonSampling(AlgorithmBase):
    def __init__(self, m: int, alpha_values: np.ndarray, expert_system: RealHumanExpertSystem, prior_var: float = 1.0):
        super().__init__(m, alpha_values, expert_system, False)
        self.reward_sums = np.zeros(m)
        self.counts = np.zeros(m)
        self.prior_var = prior_var

    def select_arm(self, x: np.ndarray) -> int:
        means = self.reward_sums / np.maximum(self.counts, 1.0)
        stds = np.sqrt(self.prior_var / np.maximum(self.counts, 1.0))
        samples = np.random.normal(means, stds)
        return int(np.argmax(samples))

    def update(self, arm: int, reward: float, x: np.ndarray, true_label: str, pred_set: set):
        self.reward_sums[arm] += reward
        self.counts[arm] += 1.0


class EpsilonGreedy(AlgorithmBase):
    def __init__(self, m: int, alpha_values: np.ndarray, expert_system: RealHumanExpertSystem, epsilon: float = 0.1):
        super().__init__(m, alpha_values, expert_system, False)
        self.epsilon = epsilon
        self.reward_sums = np.zeros(m)
        self.counts = np.zeros(m)

    def select_arm(self, x: np.ndarray) -> int:
        if np.random.rand() < self.epsilon or np.all(self.counts == 0):
            return int(np.random.randint(self.m))
        means = self.reward_sums / np.maximum(self.counts, 1.0)
        return int(np.argmax(means))

    def update(self, arm: int, reward: float, x: np.ndarray, true_label: str, pred_set: set):
        self.reward_sums[arm] += reward
        self.counts[arm] += 1.0


class SuccessiveElimination(AlgorithmBase):
    def __init__(self, m: int, alpha_values: np.ndarray, expert_system: RealHumanExpertSystem, use_counterfactual: bool = False):
        super().__init__(m, alpha_values, expert_system, use_counterfactual)
        self.reward_sums = np.zeros(m)
        self.counts = np.zeros(m)
        self.active_arms = list(range(m))
        self.unexplored_arms = self.active_arms.copy()
        self.phase_queue = self.active_arms.copy()
        self.t = 0

    def _mean(self, arm: int) -> float:
        return self.reward_sums[arm] / self.counts[arm] if self.counts[arm] > 0 else 0.0

    def _confidence(self, arm: int) -> float:
        if self.counts[arm] <= 0:
            return float("inf")
        return float(np.sqrt(2.0 * np.log(max(self.t + 2, 3)) / self.counts[arm]))

    def _eliminate(self):
        if len(self.active_arms) <= 1:
            return
        lcbs = {arm: self._mean(arm) - self._confidence(arm) for arm in self.active_arms}
        best_lcb = max(lcbs.values())
        new_active = []
        for arm in self.active_arms:
            ucb = self._mean(arm) + self._confidence(arm)
            if ucb >= best_lcb - 1e-12:
                new_active.append(arm)
        self.active_arms = new_active if new_active else self.active_arms
        self.unexplored_arms = [arm for arm in self.unexplored_arms if arm in self.active_arms]
        self.phase_queue = [arm for arm in self.phase_queue if arm in self.active_arms]

    def _median_unexplored_arm(self) -> int:
        if not self.unexplored_arms:
            self._eliminate()
            self.unexplored_arms = self.active_arms.copy()
        sorted_arms = sorted(self.unexplored_arms, key=lambda arm: self.alpha_values[arm])
        return int(sorted_arms[len(sorted_arms) // 2])

    def _normal_successive_elimination_arm(self) -> int:
        if not self.phase_queue:
            self._eliminate()
            self.phase_queue = self.active_arms.copy()
        if not self.phase_queue:
            return int(np.random.randint(self.m))
        return int(self.phase_queue.pop(0))

    def select_arm(self, x: np.ndarray) -> int:
        if len(self.active_arms) <= 1:
            return int(self.active_arms[0])
        if self.use_counterfactual:
            return self._median_unexplored_arm()
        return self._normal_successive_elimination_arm()

    def update(self, arm: int, reward: float, x: np.ndarray, true_label: str, pred_set: set):
        self.t += 1
        self.reward_sums[arm] += reward
        self.counts[arm] += 1.0
        updated_arms = {arm}
        if self.use_counterfactual:
            inferred = self.cf_inference.infer_rewards(
                self.expert_system, arm, reward, true_label, pred_set, x, self.active_arms
            )
            for inf_arm, (inf_reward, weight) in inferred.items():
                self.reward_sums[inf_arm] += inf_reward * weight
                self.counts[inf_arm] += weight
                updated_arms.add(inf_arm)
            self.unexplored_arms = [a for a in self.unexplored_arms if a not in updated_arms]
            if not self.unexplored_arms:
                self._eliminate()
                self.unexplored_arms = self.active_arms.copy()
        else:
            if not self.phase_queue:
                self._eliminate()
                self.phase_queue = self.active_arms.copy()


class LinearModelBase(AlgorithmBase):
    def __init__(
        self,
        m: int,
        alpha_values: np.ndarray,
        expert_system: RealHumanExpertSystem,
        feature_dim: int,
        lambda_reg: float = 1.0,
    ):
        super().__init__(m, alpha_values, expert_system, False)
        self.feature_dim = feature_dim
        self.lambda_reg = lambda_reg
        self.dim = feature_dim + 1
        self.A = [lambda_reg * np.eye(self.dim) for _ in range(m)]
        self.b = [np.zeros(self.dim) for _ in range(m)]
        self.counts = np.zeros(m)

    def phi(self, x: np.ndarray) -> np.ndarray:
        return np.concatenate([np.asarray(x, dtype=float), [1.0]])

    def theta(self, arm: int) -> np.ndarray:
        return np.linalg.solve(self.A[arm], self.b[arm])

    def update_linear(self, arm: int, reward: float, x: np.ndarray):
        z = self.phi(x)
        self.A[arm] += np.outer(z, z)
        self.b[arm] += reward * z
        self.counts[arm] += 1.0


class LinUCB(LinearModelBase):
    def __init__(
        self,
        m: int,
        alpha_values: np.ndarray,
        expert_system: RealHumanExpertSystem,
        feature_dim: int,
        alpha: float = 1.0,
        lambda_reg: float = 1.0,
    ):
        super().__init__(m, alpha_values, expert_system, feature_dim, lambda_reg)
        self.alpha = alpha

    def select_arm(self, x: np.ndarray) -> int:
        z = self.phi(x)
        values = []
        for arm in range(self.m):
            inv_A = np.linalg.inv(self.A[arm])
            mean = float(z @ inv_A @ self.b[arm])
            bonus = self.alpha * float(np.sqrt(z @ inv_A @ z))
            values.append(mean + bonus)
        return int(np.argmax(values))

    def update(self, arm: int, reward: float, x: np.ndarray, true_label: str, pred_set: set):
        self.update_linear(arm, reward, x)


class LinearThompsonSampling(LinearModelBase):
    def __init__(
        self,
        m: int,
        alpha_values: np.ndarray,
        expert_system: RealHumanExpertSystem,
        feature_dim: int,
        v: float = 0.5,
        lambda_reg: float = 1.0,
    ):
        super().__init__(m, alpha_values, expert_system, feature_dim, lambda_reg)
        self.v = v

    def select_arm(self, x: np.ndarray) -> int:
        z = self.phi(x)
        values = []
        for arm in range(self.m):
            inv_A = np.linalg.inv(self.A[arm])
            mean = inv_A @ self.b[arm]
            try:
                sample = np.random.multivariate_normal(mean, (self.v ** 2) * inv_A)
            except np.linalg.LinAlgError:
                sample = mean
            values.append(float(z @ sample))
        return int(np.argmax(values))

    def update(self, arm: int, reward: float, x: np.ndarray, true_label: str, pred_set: set):
        self.update_linear(arm, reward, x)


class LinearSuccessiveElimination(LinearModelBase):
    def __init__(
        self,
        m: int,
        alpha_values: np.ndarray,
        expert_system: RealHumanExpertSystem,
        feature_dim: int,
        lambda_reg: float = 1.0,
    ):
        super().__init__(m, alpha_values, expert_system, feature_dim, lambda_reg)
        self.active_arms = list(range(m))
        self.phase_queue = self.active_arms.copy()
        self.t = 0

    def _estimate(self, arm: int, x: np.ndarray) -> float:
        return float(self.phi(x) @ self.theta(arm))

    def _confidence(self, arm: int) -> float:
        if self.counts[arm] <= 0:
            return float("inf")
        return float(np.sqrt(2.0 * np.log(max(self.t + 2, 3)) / self.counts[arm]))

    def _eliminate(self, x: np.ndarray):
        if len(self.active_arms) <= 1:
            return
        values = [(arm, self._estimate(arm, x), self._confidence(arm)) for arm in self.active_arms]
        best_lcb = max(mean - conf for _, mean, conf in values)
        kept = [arm for arm, mean, conf in values if mean + conf >= best_lcb - 1e-12]
        if kept:
            self.active_arms = kept

    def select_arm(self, x: np.ndarray) -> int:
        if len(self.active_arms) <= 1:
            return int(self.active_arms[0])
        if not self.phase_queue:
            self._eliminate(x)
            self.phase_queue = self.active_arms.copy()
        return int(self.phase_queue.pop(0))

    def update(self, arm: int, reward: float, x: np.ndarray, true_label: str, pred_set: set):
        self.t += 1
        self.update_linear(arm, reward, x)


class GPUCB(AlgorithmBase):
    def __init__(
        self,
        m: int,
        alpha_values: np.ndarray,
        expert_system: RealHumanExpertSystem,
        feature_dim: int,
        num_features: int = 100,
        beta: float = 2.0,
        lambda_reg: float = 1.0,
        seed: int = 0,
    ):
        super().__init__(m, alpha_values, expert_system, False)
        self.feature_dim = feature_dim
        self.input_dim = feature_dim + 1
        self.num_features = num_features
        self.beta = beta
        self.lambda_reg = lambda_reg
        rng = np.random.default_rng(seed)
        self.W = rng.normal(0.0, 1.0, size=(num_features, self.input_dim))
        self.phase = rng.uniform(0.0, 2.0 * np.pi, size=num_features)
        self.A = lambda_reg * np.eye(num_features)
        self.b = np.zeros(num_features)

    def features(self, x: np.ndarray, arm: int) -> np.ndarray:
        z = np.concatenate([np.asarray(x, dtype=float), [self.alpha_values[arm]]])
        return np.sqrt(2.0 / self.num_features) * np.cos(self.W @ z + self.phase)

    def select_arm(self, x: np.ndarray) -> int:
        inv_A = np.linalg.inv(self.A)
        theta = inv_A @ self.b
        values = []
        for arm in range(self.m):
            phi = self.features(x, arm)
            mean = float(phi @ theta)
            std = float(np.sqrt(phi @ inv_A @ phi))
            values.append(mean + self.beta * std)
        return int(np.argmax(values))

    def update(self, arm: int, reward: float, x: np.ndarray, true_label: str, pred_set: set):
        phi = self.features(x, arm)
        self.A += np.outer(phi, phi)
        self.b += reward * phi


class NeuralUCB(AlgorithmBase):
    def __init__(
        self,
        m: int,
        alpha_values: np.ndarray,
        expert_system: RealHumanExpertSystem,
        feature_dim: int,
        hidden_size: int = 32,
        exploration_param: float = 1.0,
        learning_rate: float = 1e-3,
    ):
        super().__init__(m, alpha_values, expert_system, False)
        self.feature_dim = feature_dim
        self.exploration_param = exploration_param
        self.data_x = []
        self.data_y = []
        self.total_pulls = 0
        if torch is None:
            self.model = None
        else:
            self.model = nn.Sequential(
                nn.Linear(feature_dim + 1, hidden_size),
                nn.ReLU(),
                nn.Linear(hidden_size, 1),
                nn.Sigmoid(),
            )
            self.optimizer = optim.Adam(self.model.parameters(), lr=learning_rate)

    def encode(self, x: np.ndarray, arm: int) -> np.ndarray:
        return np.concatenate([np.asarray(x, dtype=float), [self.alpha_values[arm]]])

    def predict(self, x: np.ndarray, arm: int) -> float:
        if self.model is None or len(self.data_y) < 5:
            return 0.5
        with torch.no_grad():
            z = torch.tensor(self.encode(x, arm), dtype=torch.float32).unsqueeze(0)
            return float(self.model(z).item())

    def select_arm(self, x: np.ndarray) -> int:
        values = []
        bonus = self.exploration_param * np.sqrt(np.log(self.total_pulls + 2.0) / (self.total_pulls + 1.0))
        for arm in range(self.m):
            values.append(self.predict(x, arm) + bonus / np.sqrt(1.0 + self.total_pulls / max(self.m, 1)))
        return int(np.argmax(values))

    def train_model(self):
        if self.model is None or len(self.data_y) < 16:
            return
        idx = np.random.choice(len(self.data_y), size=min(128, len(self.data_y)), replace=False)
        X = torch.tensor(np.array([self.data_x[i] for i in idx]), dtype=torch.float32)
        y = torch.tensor(np.array([self.data_y[i] for i in idx]), dtype=torch.float32).view(-1, 1)
        for _ in range(3):
            pred = self.model(X)
            loss = ((pred - y) ** 2).mean()
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

    def update(self, arm: int, reward: float, x: np.ndarray, true_label: str, pred_set: set):
        self.data_x.append(self.encode(x, arm))
        self.data_y.append(reward)
        self.total_pulls += 1
        if self.total_pulls % 25 == 0:
            self.train_model()


class NeuralLinear(NeuralUCB):
    def __init__(
        self,
        m: int,
        alpha_values: np.ndarray,
        expert_system: RealHumanExpertSystem,
        feature_dim: int,
        hidden_size: int = 32,
        exploration_param: float = 1.0,
        learning_rate: float = 1e-3,
    ):
        super().__init__(m, alpha_values, expert_system, feature_dim, hidden_size, exploration_param, learning_rate)
        self.A = np.eye(hidden_size)
        self.b = np.zeros(hidden_size)
        self.hidden_size = hidden_size

    def embedding(self, x: np.ndarray, arm: int) -> np.ndarray:
        if self.model is None:
            return np.ones(self.hidden_size)
        layers = list(self.model.children())[:-2]
        if not layers:
            return np.ones(self.hidden_size)
        extractor = nn.Sequential(*layers)
        with torch.no_grad():
            z = torch.tensor(self.encode(x, arm), dtype=torch.float32).unsqueeze(0)
            emb = extractor(z).numpy().ravel()
        if len(emb) != self.hidden_size:
            return np.ones(self.hidden_size)
        return emb

    def select_arm(self, x: np.ndarray) -> int:
        inv_A = np.linalg.inv(self.A)
        theta = inv_A @ self.b
        values = []
        for arm in range(self.m):
            phi = self.embedding(x, arm)
            mean = float(phi @ theta)
            bonus = self.exploration_param * float(np.sqrt(phi @ inv_A @ phi))
            values.append(mean + bonus)
        return int(np.argmax(values))

    def update(self, arm: int, reward: float, x: np.ndarray, true_label: str, pred_set: set):
        phi = self.embedding(x, arm)
        self.A += np.outer(phi, phi)
        self.b += reward * phi
        super().update(arm, reward, x, true_label, pred_set)


class AdaptiveGroup:
    def __init__(self, group_id: str, bounds: np.ndarray, m: int, depth: int = 0):
        self.group_id = group_id
        self.bounds = bounds.copy()
        self.depth = depth
        self.m = m
        self.active_arms = list(range(m))
        self.unexplored_arms = self.active_arms.copy()
        self.reward_sums = np.zeros(m)
        self.counts = np.zeros(m)
        self.samples = []
        self.rewards = []
        self.raw_visits = 0.0
        self.children = []
        self.is_leaf = True

    @property
    def center(self) -> np.ndarray:
        return self.bounds.mean(axis=1)

    @property
    def diameter(self) -> float:
        return float(np.linalg.norm(self.bounds[:, 1] - self.bounds[:, 0]))

    def contains(self, x: np.ndarray) -> bool:
        return bool(np.all(x >= self.bounds[:, 0]) and np.all(x <= self.bounds[:, 1]))

    def estimate(self, arm: int) -> float:
        return self.reward_sums[arm] / self.counts[arm] if self.counts[arm] > 0 else 0.0


class AdaptiveGroupingBase(AlgorithmBase):
    def __init__(
        self,
        m: int,
        alpha_values: np.ndarray,
        expert_system: RealHumanExpertSystem,
        feature_dim: int,
        total_budget: int,
        use_counterfactual: bool = True,
        beta: float = 1.0,
        L: float = 1.0,
        min_group_samples: int = 30,
        max_depth: int = 8,
        sharing_bandwidth: float = 0.25,
    ):
        super().__init__(m, alpha_values, expert_system, use_counterfactual)
        self.feature_dim = feature_dim
        self.total_budget = total_budget
        self.beta = beta
        self.L = L
        self.min_group_samples = min_group_samples
        self.max_depth = max_depth
        self.sharing_bandwidth = sharing_bandwidth
        bounds = np.column_stack([np.zeros(feature_dim), np.ones(feature_dim)])
        self.groups = {"root": AdaptiveGroup("root", bounds, m, 0)}
        self.next_group_id = 0
        self.t = 0

    def leaf_groups(self) -> List[AdaptiveGroup]:
        return [group for group in self.groups.values() if group.is_leaf]

    def assign_group(self, x: np.ndarray) -> AdaptiveGroup:
        for group in self.leaf_groups():
            if group.contains(x):
                return group
        leaves = self.leaf_groups()
        distances = [np.linalg.norm(x - group.center) for group in leaves]
        return leaves[int(np.argmin(distances))]

    def _raw_observation_count(self, group: AdaptiveGroup) -> float:
        return max(float(group.raw_visits), float(len(group.samples)), 0.0)

    def _kernel_weight(self, query_group: AdaptiveGroup, source_group: AdaptiveGroup) -> float:
        dist = float(np.linalg.norm(query_group.center - source_group.center))
        bandwidth = max(self.sharing_bandwidth * max(query_group.diameter, 1e-6), 1e-6)
        return float(np.exp(-(dist ** 2) / (2.0 * bandwidth ** 2)))

    def _effective_n(self, group: AdaptiveGroup) -> float:
        ns = []
        ws = []
        for h in self.leaf_groups():
            n_h = max(self._raw_observation_count(h), 1e-12)
            w_gh = self._kernel_weight(group, h)
            ns.append(n_h)
            ws.append(w_gh)
        ns = np.asarray(ns, dtype=float)
        ws = np.asarray(ws, dtype=float)
        numerator = float(np.sum(ws * ns) ** 2)
        denominator = float(np.sum((ws ** 2) * ns))
        variance_equivalent_n = numerator / max(denominator, 1e-12)
        return max(self._raw_observation_count(group), variance_equivalent_n, 1.0)

    def _confidence(self, group: AdaptiveGroup, arm: int) -> float:
        if group.counts[arm] <= 0:
            return float("inf")
        return float(np.sqrt(2.0 * np.log(max(self.total_budget * self.m, 3)) / group.counts[arm]))

    def _group_uncertainty(self, group: AdaptiveGroup) -> float:
        n_eff = self._effective_n(group)
        return float(np.sqrt(2.0 * np.log(max(self.total_budget * self.m, 3)) / max(n_eff, 1.0)))

    def _maybe_split(self, group: AdaptiveGroup):
        n_eff = self._effective_n(group)
        if group.depth >= self.max_depth or n_eff < self.min_group_samples:
            return
        uncertainty = self._group_uncertainty(group)
        bias = self.L * (max(group.diameter, 1e-8) ** self.beta)
        if not np.isfinite(uncertainty) or uncertainty > 0.5 * bias:
            return
        if len(group.samples) >= 2 and len(group.rewards) == len(group.samples):
            sample_array = np.array(group.samples)
            reward_array = np.array(group.rewards)
            split_scores = []
            for dim in range(self.feature_dim):
                mid_value = (group.bounds[dim, 0] + group.bounds[dim, 1]) / 2.0
                left_rewards = reward_array[sample_array[:, dim] <= mid_value]
                right_rewards = reward_array[sample_array[:, dim] > mid_value]
                left_score = len(left_rewards) * float(np.var(left_rewards)) if len(left_rewards) > 1 else 0.0
                right_score = len(right_rewards) * float(np.var(right_rewards)) if len(right_rewards) > 1 else 0.0
                split_scores.append(left_score + right_score)
            split_dim = int(np.argmax(split_scores))
        else:
            split_dim = int(np.argmax(group.bounds[:, 1] - group.bounds[:, 0]))
        low, high = group.bounds[split_dim]
        if high - low <= 1e-6:
            return
        mid = (low + high) / 2.0
        left_bounds = group.bounds.copy()
        right_bounds = group.bounds.copy()
        left_bounds[split_dim, 1] = mid
        right_bounds[split_dim, 0] = mid
        left_id = f"g{self.next_group_id}"
        self.next_group_id += 1
        right_id = f"g{self.next_group_id}"
        self.next_group_id += 1
        left = AdaptiveGroup(left_id, left_bounds, self.m, group.depth + 1)
        right = AdaptiveGroup(right_id, right_bounds, self.m, group.depth + 1)
        if len(group.samples) >= 1:
            sample_array_for_inheritance = np.array(group.samples)
            left_mask = sample_array_for_inheritance[:, split_dim] <= mid
            frac_left = float(np.mean(left_mask))
        else:
            left_mask = np.array([], dtype=bool)
            frac_left = 0.5
        frac_left = float(np.clip(frac_left, 0.05, 0.95))
        frac_right = 1.0 - frac_left
        for child, fraction in ((left, frac_left), (right, frac_right)):
            child.active_arms = group.active_arms.copy()
            child.unexplored_arms = child.active_arms.copy()
            child.reward_sums = fraction * group.reward_sums.copy()
            child.counts = fraction * group.counts.copy()
            child.raw_visits = fraction * self._raw_observation_count(group)
        if len(group.samples) >= 1:
            for sample_idx, ctx in enumerate(group.samples):
                target = left if bool(left_mask[sample_idx]) else right
                target.samples.append(np.asarray(ctx, dtype=float).copy())
                if sample_idx < len(group.rewards):
                    target.rewards.append(float(group.rewards[sample_idx]))
            left.raw_visits = float(len(left.samples))
            right.raw_visits = float(len(right.samples))
        group.is_leaf = False
        group.children = [left_id, right_id]
        self.groups[left_id] = left
        self.groups[right_id] = right

    def _share_update(self, source_group: AdaptiveGroup, arm: int, reward: float, inferred: Dict[int, Tuple[float, float]]):
        for group in self.leaf_groups():
            if group.group_id == source_group.group_id:
                continue
            weight = self._kernel_weight(source_group, group)
            if weight < 0.01:
                continue
            share_weight = 0.25 * weight
            group.reward_sums[arm] += share_weight * reward
            group.counts[arm] += share_weight
            for inf_arm, (inf_reward, inf_weight) in inferred.items():
                group.reward_sums[inf_arm] += share_weight * inf_reward * inf_weight
                group.counts[inf_arm] += share_weight * inf_weight

    def _update_group(self, group: AdaptiveGroup, arm: int, reward: float, x: np.ndarray, true_label: str, pred_set: set):
        group.reward_sums[arm] += reward
        group.counts[arm] += 1.0
        group.samples.append(np.asarray(x, dtype=float).copy())
        group.rewards.append(reward)
        group.raw_visits += 1.0
        inferred = {}
        if self.use_counterfactual:
            inferred = self.cf_inference.infer_rewards(
                self.expert_system, arm, reward, true_label, pred_set, x, group.active_arms
            )
            for inf_arm, (inf_reward, weight) in inferred.items():
                group.reward_sums[inf_arm] += inf_reward * weight
                group.counts[inf_arm] += weight
        self._share_update(group, arm, reward, inferred)
        self._maybe_split(group)

    def update(self, arm: int, reward: float, x: np.ndarray, true_label: str, pred_set: set):
        group = self.assign_group(x)
        self._update_group(group, arm, reward, x, true_label, pred_set)


class AdaptiveGroupingUCB(AdaptiveGroupingBase):
    def __init__(
        self,
        m: int,
        alpha_values: np.ndarray,
        expert_system: RealHumanExpertSystem,
        feature_dim: int,
        total_budget: int,
        exploration_param: float = 2.0,
        use_counterfactual: bool = True,
    ):
        super().__init__(m, alpha_values, expert_system, feature_dim, total_budget, use_counterfactual)
        self.exploration_param = exploration_param

    def select_arm(self, x: np.ndarray) -> int:
        self.t += 1
        group = self.assign_group(x)
        active = group.active_arms if group.active_arms else list(range(self.m))
        values = []
        for arm in active:
            if group.counts[arm] <= 0:
                values.append((arm, float("inf")))
            else:
                estimate = group.estimate(arm)
                bonus = self.exploration_param * np.sqrt(np.log(max(self.t, 2)) / group.counts[arm])
                values.append((arm, estimate + bonus))
        return int(max(values, key=lambda item: item[1])[0])


class AdaptiveGroupingSuccessiveElimination(AdaptiveGroupingBase):
    def __init__(
        self,
        m: int,
        alpha_values: np.ndarray,
        expert_system: RealHumanExpertSystem,
        feature_dim: int,
        total_budget: int,
        use_counterfactual: bool = True,
    ):
        super().__init__(m, alpha_values, expert_system, feature_dim, total_budget, use_counterfactual)

    def _eliminate(self, group: AdaptiveGroup):
        if len(group.active_arms) <= 1:
            return
        lcbs = {}
        for arm in group.active_arms:
            if group.counts[arm] <= 0:
                lcbs[arm] = -float("inf")
            else:
                lcbs[arm] = group.estimate(arm) - self._confidence(group, arm)
        best_lcb = max(lcbs.values())
        kept = []
        for arm in group.active_arms:
            if group.counts[arm] <= 0:
                kept.append(arm)
            else:
                ucb = group.estimate(arm) + self._confidence(group, arm)
                if ucb >= best_lcb - 1e-12:
                    kept.append(arm)
        if kept:
            group.active_arms = kept
            group.unexplored_arms = [a for a in group.unexplored_arms if a in kept]

    def select_arm(self, x: np.ndarray) -> int:
        group = self.assign_group(x)
        if len(group.active_arms) <= 1:
            return int(group.active_arms[0])
        if not group.unexplored_arms:
            self._eliminate(group)
            group.unexplored_arms = group.active_arms.copy()
        sorted_arms = sorted(group.unexplored_arms, key=lambda arm: self.alpha_values[arm])
        return int(sorted_arms[len(sorted_arms) // 2])

    def update(self, arm: int, reward: float, x: np.ndarray, true_label: str, pred_set: set):
        group = self.assign_group(x)
        before_counts = group.counts.copy()
        self._update_group(group, arm, reward, x, true_label, pred_set)
        updated = set(np.where(group.counts > before_counts + 1e-12)[0].tolist())
        group.unexplored_arms = [a for a in group.unexplored_arms if a not in updated]
        if not group.unexplored_arms:
            self._eliminate(group)
            group.unexplored_arms = group.active_arms.copy()


def build_algorithm_suite(
    m: int,
    alpha_values: np.ndarray,
    base_expert: RealHumanExpertSystem,
    feature_dim: int,
    horizon: int,
    seed: int,
) -> List[Tuple[str, Any]]:
    return [
        ("AdaptiveGroupingUCB", lambda: AdaptiveGroupingUCB(m, alpha_values, base_expert.clone(seed + 1), feature_dim, horizon, use_counterfactual=True)),
        ("Adaptive Successive Elimination", lambda: AdaptiveGroupingSuccessiveElimination(m, alpha_values, base_expert.clone(seed + 2), feature_dim, horizon, use_counterfactual=True)),
        ("UCB (CF)", lambda: UCB(m, alpha_values, base_expert.clone(seed + 3), exploration_param=2.0, use_counterfactual=True)),
        ("GPUCB", lambda: GPUCB(m, alpha_values, base_expert.clone(seed + 4), feature_dim=feature_dim, seed=seed + 4)),
        ("LinUCB", lambda: LinUCB(m, alpha_values, base_expert.clone(seed + 5), feature_dim=feature_dim, alpha=1.0)),
        ("NeuralLinear", lambda: NeuralLinear(m, alpha_values, base_expert.clone(seed + 6), feature_dim=feature_dim)),
        ("UCB (Vanilla)", lambda: UCB(m, alpha_values, base_expert.clone(seed + 7), exploration_param=2.0, use_counterfactual=False)),
        ("epsilon-greedy", lambda: EpsilonGreedy(m, alpha_values, base_expert.clone(seed + 8), epsilon=0.3)),
        ("Thompson Sampling", lambda: ThompsonSampling(m, alpha_values, base_expert.clone(seed + 9))),
        ("Linear Thompson Sampling", lambda: LinearThompsonSampling(m, alpha_values, base_expert.clone(seed + 10), feature_dim=feature_dim, v=0.5)),
        ("NeuralUCB", lambda: NeuralUCB(m, alpha_values, base_expert.clone(seed + 11), feature_dim=feature_dim)),
        ("Linear Successive Elimination", lambda: LinearSuccessiveElimination(m, alpha_values, base_expert.clone(seed + 12), feature_dim=feature_dim)),
        ("Successive Elimination (CF)", lambda: SuccessiveElimination(m, alpha_values, base_expert.clone(seed + 13), use_counterfactual=True)),
        ("Successive Elimination (Vanilla)", lambda: SuccessiveElimination(m, alpha_values, base_expert.clone(seed + 14), use_counterfactual=False)),
    ]


def run_counterfactual_experiment_single(
    seed: int = 42,
    data_path: str = DEFAULT_DATA_PATH,
    features_path: str = DEFAULT_FEATURES_PATH,
    num_arms: int = 100,
    horizon: int = 1000,
    run_image_fraction: float = 0.8,
    bootstrap_run_data: bool = False,
    reward_col: str = DEFAULT_REWARD_COL,
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, float]]:
    np.random.seed(seed)
    if torch is not None:
        torch.manual_seed(seed)

    data = pd.read_csv(data_path)
    data = prepare_data(data, reward_col=reward_col, seed=seed)
    feature_df = load_feature_dataframe(features_path)
    sorted_labels = load_sorted_labels(features_path)
    category_map = load_category_map(features_path)

    feature_cols = [
        "knife", "keyboard", "elephant", "bicycle", "airplane",
        "clock", "oven", "chair", "bear", "boat", "cat", "bottle",
        "truck", "car", "bird", "dog",
        "worker_encoding", "hour_of_day", "day_of_week", "month", "relative_time",
    ]

    run_data = sample_run_data_by_image(
        data,
        seed=seed,
        image_fraction=run_image_fraction,
        bootstrap=bootstrap_run_data,
    )
    run_data = normalize_feature_columns(run_data, feature_cols)
    run_data = run_data.sample(frac=1.0, random_state=seed + 17).reset_index(drop=True)

    alpha_values = np.linspace(0.01, 1.0, num_arms)
    calibration_images = run_data["image_name"].dropna().unique().tolist()
    thresholds = compute_calibration_thresholds(feature_df, alpha_values, calibration_images)
    base_expert = RealHumanExpertSystem(
        run_data,
        sorted_labels,
        category_map,
        thresholds,
        alpha_values,
        reward_col=reward_col,
        seed=seed,
    )

    T = min(horizon, max(1, base_expert.n_samples))
    feature_dim = len(feature_cols)
    results = {}
    algorithm_times = {}

    for algo_name, constructor in build_algorithm_suite(num_arms, alpha_values, base_expert, feature_dim, T, seed):
        start = time.time()
        algorithm = constructor()
        rewards, cumulative_regrets = algorithm.run(T)
        elapsed = time.time() - start
        algorithm_times[algo_name] = elapsed
        results[algo_name] = {
            "rewards": rewards,
            "cumulative_regrets": cumulative_regrets,
            "final_cumulative_regret": float(cumulative_regrets[-1]) if cumulative_regrets else 0.0,
        }

    return results, algorithm_times


def run_multiple_experiments(
    num_runs: int = 30,
    data_path: str = DEFAULT_DATA_PATH,
    features_path: str = DEFAULT_FEATURES_PATH,
    num_arms: int = 100,
    horizon: int = 1000,
    run_image_fraction: float = 0.8,
    bootstrap_run_data: bool = False,
    output_path: str = DEFAULT_OUTPUT_PATH,
    reward_col: str = DEFAULT_REWARD_COL,
):
    all_results = []
    all_times = []

    for run in range(num_runs):
        seed = 42 + run * 100
        results, algorithm_times = run_counterfactual_experiment_single(
            seed=seed,
            data_path=data_path,
            features_path=features_path,
            num_arms=num_arms,
            horizon=horizon,
            run_image_fraction=run_image_fraction,
            bootstrap_run_data=bootstrap_run_data,
            reward_col=reward_col,
        )
        all_results.append(results)
        all_times.append(algorithm_times)

    strategy_names = list(all_results[0].keys()) if all_results else []
    final_regrets = {name: [] for name in strategy_names}
    for run_result in all_results:
        for name in strategy_names:
            final_regrets[name].append(run_result[name]["final_cumulative_regret"])

    avg_final_regret = {name: float(np.mean(values)) for name, values in final_regrets.items()}
    save_detailed_results(all_results, avg_final_regret, all_times, output_path)
    return all_results, avg_final_regret


def save_detailed_results(
    all_results: List[Dict[str, Dict[str, Any]]],
    avg_final_regret: Dict[str, float],
    all_times: List[Dict[str, float]],
    filename: str = DEFAULT_OUTPUT_PATH,
):
    with open(filename, "w", encoding="utf-8") as f:
        f.write("=" * 100 + "\n")
        f.write("REAL DATA EXPERIMENT RESULTS (Cumulative Regret)\n")
        f.write("=" * 100 + "\n\n")
        f.write(f"Number of runs: {len(all_results)}\n\n")

        f.write("=" * 100 + "\n")
        f.write("AVERAGE FINAL CUMULATIVE REGRET\n")
        f.write("=" * 100 + "\n\n")
        f.write("Strategy                            Avg Final Regret\n")
        f.write("-" * 100 + "\n")
        for strategy, avg_regret in sorted(avg_final_regret.items(), key=lambda item: item[1]):
            f.write(f"{strategy:<35} {avg_regret:.2f}\n")

        f.write("\n" + "=" * 100 + "\n")
        f.write("ALGORITHM RUNTIME STATISTICS\n")
        f.write("=" * 100 + "\n\n")
        all_algo_names = set()
        for time_dict in all_times:
            all_algo_names.update(time_dict.keys())
        avg_times = {}
        for algo_name in all_algo_names:
            avg_times[algo_name] = float(np.mean([run.get(algo_name, 0.0) for run in all_times]))
        f.write("Algorithm                                Avg Time (s)\n")
        f.write("-" * 100 + "\n")
        for algo_name, avg_time in sorted(avg_times.items(), key=lambda item: item[1], reverse=True):
            f.write(f"{algo_name:<40} {avg_time:.2f}\n")


if __name__ == "__main__":
    run_multiple_experiments(
        num_runs=30,
        data_path=DEFAULT_DATA_PATH,
        features_path=DEFAULT_FEATURES_PATH,
        num_arms=100,
        horizon=1000,
        run_image_fraction=0.8,
        bootstrap_run_data=False,
        output_path=DEFAULT_OUTPUT_PATH,
        reward_col=DEFAULT_REWARD_COL,
    )
