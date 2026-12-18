import math
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset


def lorenz63_rhs(xyz: np.ndarray, sigma: float, rho: float, beta: float) -> np.ndarray:
    """Lorenz-63 ODE right-hand side.

    Standard form:
        dx/dt = sigma * (y - x)
        dy/dt = x * (rho - z) - y
        dz/dt = x * y - beta * z

    Args:
        xyz: State vector (x, y, z), shape (3,).
        sigma, rho, beta: Lorenz-63 parameters.

    Returns:
        d(x,y,z)/dt, shape (3,).
    """
    if xyz.shape != (3,):
        raise ValueError(f"xyz must have shape (3,), got {xyz.shape}")
    x, y, z = xyz
    dx = sigma * (y - x)
    dy = x * (rho - z) - y
    dz = x * y - beta * z
    return np.array([dx, dy, dz], dtype=np.float64)


def rk4_step(xyz: np.ndarray, dt: float, sigma: float, rho: float, beta: float) -> np.ndarray:
    k1 = lorenz63_rhs(xyz, sigma, rho, beta)
    k2 = lorenz63_rhs(xyz + 0.5 * dt * k1, sigma, rho, beta)
    k3 = lorenz63_rhs(xyz + 0.5 * dt * k2, sigma, rho, beta)
    k4 = lorenz63_rhs(xyz + dt * k3, sigma, rho, beta)
    return xyz + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def simulate_lorenz63(
    length: int,
    sigma: float = 10.0,
    rho: float = 28.0,
    beta: float = 8.0 / 3.0,
    dt: float = 0.01,
    burn_in: int = 1000,
    x0: Optional[np.ndarray] = None,
    seed: Optional[int] = 0,
    obs_noise_std: float = 0.0,
) -> np.ndarray:
    """Simulate a Lorenz-63 trajectory.

    Args:
        length: Number of returned time steps (after burn-in).
        sigma, rho, beta: Lorenz-63 parameters.
        dt: Integration time step.
        burn_in: Steps to discard before collecting data.
        x0: Optional initial state, shape (3,). If None, uses a standard deterministic init.
        seed: RNG seed used only if obs_noise_std > 0.
        obs_noise_std: If > 0, add i.i.d. Gaussian noise to observations.

    Returns:
        Array of shape (length, 3), float32.
    """
    if length <= 0:
        raise ValueError(f"length must be > 0, got {length}")
    if dt <= 0:
        raise ValueError(f"dt must be > 0, got {dt}")

    rng = np.random.default_rng(seed)

    if x0 is None:
        xyz = np.array([1.0, 1.0, 1.0], dtype=np.float64)
        xyz[0] += 1e-3
    else:
        xyz = np.asarray(x0, dtype=np.float64).copy()
        if xyz.shape != (3,):
            raise ValueError(f"x0 must have shape (3,), got {xyz.shape}")

    total = burn_in + length
    traj = np.empty((total, 3), dtype=np.float64)

    for t in range(total):
        traj[t] = xyz
        xyz = rk4_step(xyz, dt=dt, sigma=sigma, rho=rho, beta=beta)

    traj = traj[burn_in:]

    if obs_noise_std > 0:
        traj = traj + rng.normal(loc=0.0, scale=obs_noise_std, size=traj.shape)

    return traj.astype(np.float32)


@dataclass
class WindowedSplit:
    train: np.ndarray
    val: np.ndarray
    test: np.ndarray


def train_val_test_split(
    series: np.ndarray,
    train_ratio: float = 0.7,
    val_ratio: float = 0.1,
) -> WindowedSplit:
    if series.ndim != 2:
        raise ValueError(f"series must have shape (T, D), got {series.shape}")
    t = series.shape[0]
    if not (0.0 < train_ratio < 1.0):
        raise ValueError("train_ratio must be in (0, 1)")
    if not (0.0 <= val_ratio < 1.0):
        raise ValueError("val_ratio must be in [0, 1)")
    if train_ratio + val_ratio >= 1.0:
        raise ValueError("train_ratio + val_ratio must be < 1")

    t_train = int(math.floor(t * train_ratio))
    t_val = int(math.floor(t * val_ratio))

    train = series[:t_train]
    val = series[t_train : t_train + t_val]
    test = series[t_train + t_val :]
    return WindowedSplit(train=train, val=val, test=test)


def save_npz(path: str, series: np.ndarray, meta: Optional[dict] = None) -> None:
    if meta is None:
        meta = {}
    np.savez_compressed(path, series=series, meta=np.array([meta], dtype=object))


def load_npz(path: str) -> Tuple[np.ndarray, dict]:
    obj = np.load(path, allow_pickle=True)
    series = obj["series"]
    meta_arr = obj.get("meta", None)
    meta = {} if meta_arr is None else dict(meta_arr.item())
    return series, meta


class Lorenz63ForecastDataset(Dataset):
    """Sliding-window dataset for multistep forecasting on Lorenz-63.

    Each item returns:
        x: (seq_len, D)
        y: (pred_len, D)

    D is typically 3 (x,y,z). If you want scalar Takens recon, pass series[:, [0]] etc.
    """

    def __init__(
        self,
        series: np.ndarray,
        seq_len: int,
        pred_len: int,
        stride: int = 1,
        normalize: bool = True,
        stats: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    ):
        if series.ndim != 2:
            raise ValueError(f"series must have shape (T, D), got {series.shape}")
        if seq_len <= 0 or pred_len <= 0:
            raise ValueError("seq_len and pred_len must be > 0")
        if stride <= 0:
            raise ValueError("stride must be > 0")

        self.series = series.astype(np.float32, copy=False)
        self.seq_len = int(seq_len)
        self.pred_len = int(pred_len)
        self.stride = int(stride)

        if normalize:
            if stats is None:
                mean = self.series.mean(axis=0, keepdims=True)
                std = self.series.std(axis=0, keepdims=True)
                std = np.where(std < 1e-8, 1.0, std)
            else:
                mean, std = stats
                mean = np.asarray(mean, dtype=np.float32).reshape(1, -1)
                std = np.asarray(std, dtype=np.float32).reshape(1, -1)
                std = np.where(std < 1e-8, 1.0, std)

            self.mean = mean.astype(np.float32)
            self.std = std.astype(np.float32)
            self.series_n = (self.series - self.mean) / self.std
        else:
            self.mean = None
            self.std = None
            self.series_n = self.series

        self._max_start = self.series_n.shape[0] - (self.seq_len + self.pred_len)
        if self._max_start < 0:
            raise ValueError(
                f"series too short for seq_len+pred_len: T={self.series_n.shape[0]} vs {self.seq_len + self.pred_len}"
            )

    def __len__(self) -> int:
        return (self._max_start // self.stride) + 1

    def __getitem__(self, idx: int):
        start = idx * self.stride
        x = self.series_n[start : start + self.seq_len]
        y = self.series_n[start + self.seq_len : start + self.seq_len + self.pred_len]
        return torch.from_numpy(x), torch.from_numpy(y)

    def get_stats(self) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        if self.mean is None or self.std is None:
            return None
        return self.mean.squeeze(0), self.std.squeeze(0)
