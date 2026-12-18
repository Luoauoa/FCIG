import numpy as np

EPS = 1e-12


def RSE(pred, true):
    return np.sqrt(np.sum((true - pred) ** 2)) / np.sqrt(np.sum((true - true.mean()) ** 2))


def CORR(pred, true):
    u = ((true - true.mean(0)) * (pred - pred.mean(0))).sum(0)
    d = np.sqrt(((true - true.mean(0)) ** 2 * (pred - pred.mean(0)) ** 2).sum(0))
    d += 1e-12
    return 0.01*(u / d).mean(-1)


def MAE(pred, true):
    return np.mean(np.abs(pred - true))


def MSE(pred, true):
    return np.mean((pred - true) ** 2)


def RMSE(pred, true):
    return np.sqrt(MSE(pred, true))


def MAPE(pred, true):
    return np.mean(np.abs((pred - true) / true))


def MSPE(pred, true):
    return np.mean(np.square((pred - true) / true))


def metric(pred, true):
    mae = MAE(pred, true)
    mse = MSE(pred, true)
    # rmse = RMSE(pred, true)
    # mape = MAPE(pred, true)
    # mspe = MSPE(pred, true)
    # rse = RSE(pred, true)
    # corr = CORR(pred, true)

    return mae, mse


def _to_numpy(x):
    if hasattr(x, 'detach'):
        x = x.detach().cpu().numpy()
    return np.asarray(x, dtype=np.float32)


def _valid_neighbor_order(dist, i, k, exclusion_window):
    n = dist.shape[0]
    valid = []
    candidate_count = min(n, max(k * 4, k + 1))
    if exclusion_window is not None:
        candidate_count = min(n, max(candidate_count, k + 2 * int(exclusion_window) + 2))

    while True:
        if candidate_count >= n:
            order = np.argsort(dist)
        else:
            cand = np.argpartition(dist, candidate_count - 1)[:candidate_count]
            order = cand[np.argsort(dist[cand])]

        valid = []
        for j in order:
            if j == i:
                continue
            if exclusion_window is not None and abs(i - j) < exclusion_window:
                continue
            valid.append(j)
            if len(valid) == k:
                return valid

        if candidate_count >= n:
            return valid
        candidate_count = min(n, candidate_count * 2)


def _pairwise_distances(rep, device):
    """Optional CUDA acceleration of the same Euclidean neighbor search."""
    import torch
    values = torch.as_tensor(rep, device=device)
    # Direct distances avoid the cancellation of the squared-norm/matmul identity.
    return torch.cdist(values, values, p=2, compute_mode='donot_use_mm_for_euclid_dist').cpu().numpy()


def _future_errors(future, pairs, device):
    """Average squared future distances, using bounded temporary batches."""
    import torch
    if not pairs:
        return np.empty(0, dtype=np.float32)
    values = torch.from_numpy(future)
    free, _ = torch.cuda.mem_get_info(device)
    if future.nbytes + 512 * 1024**2 < free:
        values = values.to(device)
    errors = np.empty(len(pairs), dtype=np.float32)
    # Group by neighbor count so short/edge windows are handled as before.
    groups = {}
    for i, (query, neighbors) in enumerate(pairs):
        groups.setdefault(len(neighbors), []).append((i, query, neighbors))
    for count, group in groups.items():
        chunk = max(1, 8_000_000 // (count * future.shape[1]))
        for start in range(0, len(group), chunk):
            block = group[start:start+chunk]
            output_ids, query, neighbors = zip(*block)
            query = torch.as_tensor(query, device=values.device)
            neighbors = torch.as_tensor(neighbors, device=values.device)
            diff = values[neighbors].to(device) - values[query].to(device)[:, None]
            errors[list(output_ids)] = diff.square_().mean(dim=(1, 2)).cpu().numpy()
    return errors


def knn_future_consistency(rep, future, k=10, exclusion_window=None, random_baseline=True, random_seed=0, device=None):
    rep = _to_numpy(rep)
    future = _to_numpy(future)
    if rep.ndim != 2:
        rep = rep.reshape(rep.shape[0], -1)
    future = future.reshape(future.shape[0], -1)
    # number of samples in a batch
    n = rep.shape[0]
    k = int(k)
    if n <= 1 or k < 1:
        return {'knn_fc': np.nan, 'random_fc': np.nan, 'knn_fc_ratio': np.nan,
                'num_samples': n, 'num_valid_queries': 0}

    future_var = np.var(future) + EPS
    knn_vals = []
    random_vals = []
    rng = np.random.default_rng(random_seed)
    if device is not None:
        distances = _pairwise_distances(rep, device)
        knn_pairs, random_pairs = [], []

    for i in range(n):
        # obtain neiborhood based on representation distance and temporal condition
        if device is None:
            diff = rep - rep[i:i + 1]
            dist = np.sum(diff * diff, axis=1)
        else:
            dist = distances[i]
        nbrs = _valid_neighbor_order(dist, i, k, exclusion_window)
        if len(nbrs) == 0:
            continue
        # compute the KNN_FC for sample i
        if device is None:
            f_diff = future[nbrs] - future[i:i + 1]
            knn_vals.append(np.mean(f_diff * f_diff) / future_var)
        else:
            knn_pairs.append((i, nbrs))

        if random_baseline:
            valid = np.ones(n, dtype=bool)
            valid[i] = False
            if exclusion_window is not None:
                idx = np.arange(n)
                valid &= np.abs(idx - i) >= exclusion_window
            pool = np.flatnonzero(valid)
            if len(pool) == 0:
                continue
            rand = rng.choice(pool, size=min(k, len(pool)), replace=False)
            if device is None:
                r_diff = future[rand] - future[i:i + 1]
                random_vals.append(np.mean(r_diff * r_diff) / future_var)
            else:
                random_pairs.append((i, rand.tolist()))

    if device is not None:
        del distances
        knn_vals = (_future_errors(future, knn_pairs, device) / future_var).tolist()
        random_vals = (_future_errors(future, random_pairs, device) / future_var).tolist()

    knn_fc = float(np.mean(knn_vals)) if knn_vals else np.nan
    random_fc = float(np.mean(random_vals)) if random_vals else np.nan
    ratio = knn_fc / (random_fc + EPS) if np.isfinite(random_fc) else np.nan
    return {'knn_fc': knn_fc, 'random_fc': random_fc, 'knn_fc_ratio': float(ratio),
            'num_samples': n, 'num_valid_queries': len(knn_vals)}


def latent_transition_consistency(rep, k=10, exclusion_window=None, device=None):
    rep = _to_numpy(rep)
    if rep.ndim != 2:
        rep = rep.reshape(rep.shape[0], -1)
    if rep.shape[0] < 3:
        return {'ltc': np.nan, 'num_samples': rep.shape[0], 'num_valid_queries': 0}

    z = rep[:-1]
    dz = rep[1:] - rep[:-1]
    n = z.shape[0]
    vals = []
    if device is not None:
        distances = _pairwise_distances(z, device)
    for i in range(n):
        if device is None:
            diff = z - z[i:i + 1]
            dist = np.sum(diff * diff, axis=1)
        else:
            dist = distances[i]
        nbrs = _valid_neighbor_order(dist, i, k, exclusion_window)
        nbrs = [j for j in nbrs if j < n]
        if len(nbrs) == 0:
            continue
        a = dz[i:i + 1]
        b = dz[nbrs]
        denom = (np.linalg.norm(a, axis=1, keepdims=True) * np.linalg.norm(b, axis=1, keepdims=True) + EPS)
        cos = np.sum(a * b, axis=1, keepdims=True) / denom
        vals.append(np.mean(1.0 - cos))

    return {'ltc': float(np.mean(vals)) if vals else np.nan,
            'num_samples': rep.shape[0], 'num_valid_queries': len(vals)}


def overlap_stitch_predictions(pred, true, seq_len, pred_len, starts=None):
    pred = _to_numpy(pred)
    true = _to_numpy(true)
    if pred.ndim != 3 or true.ndim != 3:
        raise ValueError('overlap_stitch_predictions expects pred and true with shape [N, H, C]')

    n, h, c = pred.shape
    if starts is None:
        starts = np.arange(n)
    else:
        starts = _to_numpy(starts).astype(np.int64)
    offsets = starts + int(seq_len)
    total_len = int(offsets.max() + h - offsets.min())
    base = int(offsets.min())

    pred_sum = np.zeros((total_len, c), dtype=np.float64)
    true_sum = np.zeros((total_len, c), dtype=np.float64)
    counts = np.zeros((total_len, c), dtype=np.float64)

    for i in range(n):
        s = int(offsets[i] - base)
        pred_sum[s:s + h] += pred[i]
        true_sum[s:s + h] += true[i]
        counts[s:s + h] += 1.0

    counts = np.maximum(counts, 1.0)
    return pred_sum / counts, true_sum / counts


def spectral_hellinger_distance(pred_traj, true_traj):
    pred = _to_numpy(pred_traj)
    true = _to_numpy(true_traj)
    if pred.ndim == 1:
        pred = pred[:, None]
    if true.ndim == 1:
        true = true[:, None]
    if pred.shape != true.shape:
        raise ValueError(f'spectral_hellinger_distance expects matching shapes, got {pred.shape} and {true.shape}')

    pred = pred - pred.mean(axis=0, keepdims=True)
    true = true - true.mean(axis=0, keepdims=True)

    vals = []
    for c in range(pred.shape[1]):
        p_power = np.abs(np.fft.rfft(pred[:, c])) ** 2
        t_power = np.abs(np.fft.rfft(true[:, c])) ** 2
        p = p_power / (np.sum(p_power) + EPS)
        q = t_power / (np.sum(t_power) + EPS)
        vals.append((1.0 / np.sqrt(2.0)) * np.linalg.norm(np.sqrt(p + EPS) - np.sqrt(q + EPS)))
    return float(np.mean(vals)) if vals else np.nan
