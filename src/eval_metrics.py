"""NumPy retrieval metrics for an explicit, already constructed query/gallery split.

VeRi removes same-identity/same-camera gallery items for each query. VehicleID
uses no camera filter; constructing/repeating its single-shot gallery is the
caller's responsibility. A call here does not perform repeated trials.
"""

import numpy as np


def _evaluate(distmat, q_pids, g_pids, q_camids, g_camids, max_rank, camera_filter):
    distmat = np.asarray(distmat)
    if distmat.ndim != 2 or not all(distmat.shape) or not np.isfinite(distmat).all():
        raise ValueError("distmat must be a finite, non-empty query-by-gallery matrix")
    if not isinstance(max_rank, (int, np.integer)) or max_rank < 1:
        raise ValueError("max_rank must be a positive integer")
    q_pids, g_pids, q_camids, g_camids = map(
        np.asarray, (q_pids, g_pids, q_camids, g_camids)
    )
    num_q, num_g = distmat.shape
    for name, values, expected in (
        ("q_pids", q_pids, num_q), ("g_pids", g_pids, num_g),
        ("q_camids", q_camids, num_q), ("g_camids", g_camids, num_g),
    ):
        if values.ndim != 1 or len(values) != expected:
            raise ValueError(f"{name} must contain {expected} aligned values")
    max_rank = min(max_rank, num_g)
    # Equal distances retain gallery order, making tie handling explicit.
    indices = np.argsort(distmat, axis=1, kind="stable")
    all_cmc, all_ap = [], []
    for query_idx, order in enumerate(indices):
        if camera_filter:
            same_view = (g_pids[order] == q_pids[query_idx]) & (
                g_camids[order] == q_camids[query_idx]
            )
            order = order[~same_view]
        relevant = (g_pids[order] == q_pids[query_idx]).astype(np.int32)
        if not np.any(relevant):
            continue
        cumulative = relevant.cumsum()
        cmc = np.minimum(cumulative, 1).astype(np.float64)
        # Filtering can leave a different eligible gallery length per query.
        # CMC remains constant after the last eligible gallery item.
        if len(cmc) < max_rank:
            cmc = np.pad(cmc, (0, max_rank - len(cmc)), mode="edge")
        all_cmc.append(cmc[:max_rank])
        precision = cumulative / np.arange(1, len(relevant) + 1)
        all_ap.append(float(np.sum(precision * relevant) / relevant.sum()))
    if not all_cmc:
        raise ValueError("No query has a relevant gallery item after protocol filtering")
    return np.mean(all_cmc, axis=0), float(np.mean(all_ap))


def eval_vehicleid(distmat, q_pids, g_pids, q_camids, g_camids, max_rank):
    """Score one provided VehicleID split without camera filtering."""
    return _evaluate(distmat, q_pids, g_pids, q_camids, g_camids, max_rank, False)


def eval_veri(distmat, q_pids, g_pids, q_camids, g_camids, max_rank):
    """Score VeRi after removing same-identity/same-camera gallery items."""
    return _evaluate(distmat, q_pids, g_pids, q_camids, g_camids, max_rank, True)


def evaluate(distmat, q_pids, g_pids, q_camids, g_camids, max_rank=50, protocol="veri"):
    evaluators = {"veri": eval_veri, "vehicleid": eval_vehicleid}
    protocol = protocol.lower()
    if protocol not in evaluators:
        raise ValueError(f"Unknown retrieval protocol: {protocol!r}")
    return evaluators[protocol](distmat, q_pids, g_pids, q_camids, g_camids, max_rank)
