"""
Detection day: cluster occupancy and condition similarity of the manifold clusters (one session).

Input: trial_slices.pkl (saved by NeurTSMA.py; the cluster label of every 7-frame bin, one array
per trial) and the behavioral responses. Note that the time axes below use bin_size = 0.5 s,
while one bin is 7 frames at 15 Hz (0.467 s).

1) ferdar_cluster_similarity: clusters are kept if they appear in >= pct_threshold of the trials
   of a condition, are above pct_threshold in >= 2 consecutive bins in a condition, and are not
   active (>= 0.4) in the first 3 bins. For each kept cluster: occupancy per bin and condition
   (fraction of trials, values < 0.1 set to 0), cosine similarity between conditions, and
   within-condition similarity (mean over 100 random half splits).
2) compute_windowed_cosine_similarity: the same between-condition similarity in the opto (0-5 s)
   and reward (5-10 s) windows.
3) run_detection_trialwise: binary per-trial vectors (kept clusters x bins after the 2 baseline
   bins, widened by one bin) and the trial-by-trial cosine similarity, summarized within and
   between conditions (conditions balanced to the same number of trials).

Outputs: <manifold folder>/<mouse>_<session>_results_v2/ (filtered_occ.pkl, sim_dict.pkl,
windowed_sim.pkl) and <trialwise_root>/all_trials_trialwise/ (cosine_summaries.pkl, S_cos.npy,
trial_binary_X.npy, trial_binary_meta.pkl and plots); read by cluster_similarity_across_mice.py.
"""
import os
import pickle
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics.pairwise import cosine_similarity
import random
from typing import Dict, List, Tuple
from sklearn.metrics.pairwise import cosine_similarity

# ---------------------------------------------------------------------------
# Data locations (set these before running)
# ---------------------------------------------------------------------------
DATA_ROOT = r'path\to\2p_data'  # folder with the imaging sessions (<mouse>/<session>/ML/...)


def ferdar_cluster_similarity(trial_slices, categories, pct_threshold=0.5, zero_thresh=0.1, n_boot=100):
    """
    Calculates per-bin proportion vectors and cosine similarities for given trial_slices.

    Clusters are selected only if they:
      1) Appear in ≥ pct_threshold of trials in any condition
      2) Have at least two consecutive time bins where their per-bin proportion ≥ pct_threshold
         in at least one condition

      3) Are not active in the first 3 bins (exclude_baseline_clusters, threshold 0.4)

    Values in occ_vectors below zero_thresh are zeroed.

    Returns:
      selected_clusters: list of cluster IDs passing all criteria
      occ_vectors: dict mapping (condition, cluster_id) to per-bin proportion vector (all candidates)
      sim_dict: dict of cosine similarities between conditions (and within each condition)
                for each selected cluster
      occ_filtered: occ_vectors restricted to the selected clusters
    """
    # 1. pick clusters present in >= pct_threshold of trials in any condition
    candidate = set()
    for cond, idxs in categories.items():
        n_trials = len(idxs)
        if n_trials == 0:
            continue
        labels = np.concatenate([
            np.unique(trial_slices[i][~np.isnan(trial_slices[i])])
            for i in idxs
        ])
        uniq, counts = np.unique(labels, return_counts=True)
        freqs = counts / n_trials
        candidate.update(uniq[freqs >= pct_threshold].astype(int))
    candidate = sorted(candidate)

    # 2. build per-condition proportion vectors for those candidates
    occ_vectors = {}
    n_bins = max(len(ts) for ts in trial_slices)
    for cond, idxs in categories.items():
        n_trials = len(idxs)
        if n_trials == 0:
            continue
        for cl in candidate:
            counts = np.zeros(n_bins, dtype=float)
            for i in idxs:
                mask = (trial_slices[i] == cl)
                counts[:len(mask)] += mask.astype(float)
            vec = counts / n_trials
            # zero small fractions
            vec[vec < zero_thresh] = 0.0
            occ_vectors[(cond, cl)] = vec

    # 3. filter to clusters with >= 2 consecutive bins above threshold
    from numpy.lib.stride_tricks import sliding_window_view
    k = 2
    selected = []
    for cl in candidate:
        ok = False
        for cond in categories:
            vec = occ_vectors.get((cond, cl))
            if vec is None:
                continue
            high = vec >= pct_threshold  # boolean
            # require k consecutive True
            if high.size >= k and np.any(sliding_window_view(high, k).all(axis=-1)):
                ok = True
                break
        if ok:
            selected.append(cl)

    selected = exclude_baseline_clusters(occ_vectors, selected, baseline_bins=3, thresh=0.4)
    #  filter the occ_vectors to only selected clusters
    occ_filtered = {k: v for k, v in occ_vectors.items() if k[1] in selected}

    # 4. compute cosine similarities for the final selected clusters
    sim_dict = {}
    conds = list(categories.keys())
    for cl in selected:
        sim_dict[cl] = {}

        # cache each condition's vector
        vecs = {c: occ_vectors.get((c, cl), np.zeros(n_bins)) for c in conds}

        for i in range(len(conds)):
            for j in range(i + 1, len(conds)):
                c1, c2 = conds[i], conds[j]
                v1, v2 = vecs[c1], vecs[c2]

                # undefined only if both are all-zero
                if np.all(v1 == 0) and np.all(v2 == 0):
                    sim = np.nan
                else:
                    sim = float(
                        cosine_similarity(v1[np.newaxis, :], v2[np.newaxis, :])[0, 0]
                    )

                sim_dict[cl][(c1, c2)] = sim
    # 5. compute within-condition self-similarity via random half splits (n_boot splits)
    # for each selected cluster and each condition
    for cl in selected:
        for cond, idxs in categories.items():
            n_trials = len(idxs)
            if n_trials < 2:
                sim_dict[cl][(cond, cond)] = np.nan
                continue

            sims = []
            for _ in range(n_boot):
                perm = np.random.permutation(idxs)
                split = n_trials // 2
                first, second = perm[:split], perm[split:]

                def occ_vec(trials):
                    v = np.zeros(n_bins)
                    for i in trials:
                        v[:len(trial_slices[i])] += (trial_slices[i] == cl)
                    v = v / max(len(trials), 1)
                    v[v < zero_thresh] = 0
                    return v

                v1, v2 = occ_vec(first), occ_vec(second)

                # keep the split only if at least one half has events
                if not (np.all(v1 == 0) and np.all(v2 == 0)):
                    sims.append(float(cosine_similarity(v1[None, :], v2[None, :])[0, 0]))

            # accept only if we collected the full quota
            sim_dict[cl][(cond, cond)] = (
                np.nanmean(sims) if len(sims) == n_boot else np.nan
            )
    return selected, occ_vectors, sim_dict, occ_filtered


def plot_cluster_timecourses_with_similarity(occ_vectors, selected_clusters, sim_dict, bin_size, xlim=None):
    """
    For each cluster, plot its per-bin proportion curves for all conditions
    and include cosine similarity values in the title.

    Parameters
    ----------
    occ_vectors : dict
        (condition, cluster_id) -> 1D array of proportions
    selected_clusters : list of int
        Cluster IDs to plot
    sim_dict : dict
        sim_dict[cluster_id][(cond1, cond2)] = cosine similarity
    bin_size : float
        Duration (s) per time bin
    xlim : tuple or None
        If set, limits for x axis (start, end)
    """
    # infer list of conditions
    conditions = sorted({cond for (cond, _) in occ_vectors.keys()})
    # prepare human-readable sim strings
    sim_strs = {}
    for cl in selected_clusters:
        pairs = sim_dict.get(cl, {})
        parts = [f"{a}-{b}: {pairs[(a,b)]:.2f}" for (a,b) in pairs]
        sim_strs[cl] = "; ".join(parts)

    for cl in selected_clusters:
        plt.figure(figsize=(8, 3))
        for cond in conditions:
            vec = occ_vectors.get((cond, cl))
            if vec is None:
                continue
            times = np.arange(len(vec)) * bin_size
            plt.plot(times, vec, label=cond)
        title_sim = sim_strs.get(cl, "")
        plt.title(f"Cluster {cl} time courses\n{title_sim}")
        plt.xlabel("Time (s)")
        plt.ylabel("Proportion of trials")
        plt.ylim(0, 1)
        if xlim is not None:
            plt.xlim(*xlim)
        plt.legend(loc="upper right", fontsize="small")
        plt.tight_layout()
        plt.show()
def save_mouse_results(base_env, mouse, day, occ_vectors, sim_dict, windowed_sim=None):
    """
    Saves occ_vectors, sim_dict, and optionally windowed_sim to disk for later aggregation.
    """
    out_dir = f"{base_env}/{mouse}_{day}_results_v2"
    os.makedirs(out_dir, exist_ok=True)

    with open(f"{out_dir}/filtered_occ.pkl", "wb") as f:
        pickle.dump(occ_vectors, f)

    with open(f"{out_dir}/sim_dict.pkl", "wb") as f:
        pickle.dump(sim_dict, f)

    if windowed_sim is not None:
        with open(f"{out_dir}/windowed_sim.pkl", "wb") as f:
            pickle.dump(windowed_sim, f)
def within_condition_bootstrap_similarity(trial_slices, categories,
                                          selected_clusters,
                                          pct_threshold=0.5,
                                          zero_thresh=0.1,
                                          n_boot=100,
                                          split_frac=0.5):
    """
    Within-condition similarity from random splits (not used by the main block below).

    Returns:
      cond_self_sim: dict mapping condition -> average within‐condition cosine similarity
      cond_cluster_sims: dict mapping condition -> dict(cluster -> mean similarity)
    """
    cond_self_sim = {}
    cond_cluster_sims = {}

    # precompute full occ_vectors for convenience
    _, full_occ, _, filtered_occ = ferdar_cluster_similarity(
        trial_slices, categories, pct_threshold, zero_thresh
    )
    n_bins = max(len(ts) for ts in trial_slices)

    for cond, idxs in categories.items():
        n = len(idxs)
        if n < 2:
            cond_self_sim[cond] = np.nan
            cond_cluster_sims[cond] = {cl: np.nan for cl in selected_clusters}
            continue

        # accumulate sims per cluster
        sims_per_cluster = {cl: [] for cl in selected_clusters}

        for _ in range(n_boot):
            # random split
            half = int(n * split_frac)
            idx_shuf = idxs.copy()
            random.shuffle(idx_shuf)
            split1, split2 = idx_shuf[:half], idx_shuf[half:]

            # recompute occ_vectors for split1 & split2
            occ1 = {}
            occ2 = {}
            for cl in selected_clusters:
                # build vector for split1
                cnt1 = np.zeros(n_bins)
                for i in split1:
                    mask = (trial_slices[i] == cl)
                    cnt1[:len(mask)] += mask
                vec1 = cnt1 / max(len(split1), 1)
                vec1[vec1 < zero_thresh] = 0

                # build vector for split2
                cnt2 = np.zeros(n_bins)
                for i in split2:
                    mask = (trial_slices[i] == cl)
                    cnt2[:len(mask)] += mask
                vec2 = cnt2 / max(len(split2), 1)
                vec2[vec2 < zero_thresh] = 0

                occ1[cl] = vec1
                occ2[cl] = vec2

                # cosine between concatenated condition-cluster vectors
                M = np.vstack([vec1, vec2])
                sims_per_cluster[cl].append(cosine_similarity(M)[0,1])

        # average across bootstraps for each cluster
        cond_cluster_sims[cond] = {
            cl: float(np.mean(sims_per_cluster[cl]))
            for cl in selected_clusters
        }
        # then average across clusters
        cond_self_sim[cond] = float(
            np.mean(list(cond_cluster_sims[cond].values()))
        )

    return cond_self_sim, cond_cluster_sims

def compute_windowed_cosine_similarity(occ_vectors, selected_clusters, bin_size, windows):
    """
    Compute cosine similarity between conditions (including self-similarity) for selected clusters
    in specified time windows.

    Parameters
    ----------
    occ_vectors : dict
        (condition, cluster_id) -> 1D array of proportions
    selected_clusters : list of int
        Clusters to evaluate
    bin_size : float
        Duration (s) per time bin
    windows : dict
        Name -> (start_time_sec, end_time_sec), e.g., {"opto": (0, 5), "reward": (5, 10)}

    Returns
    -------
    windowed_sim : dict
        windowed_sim[window_name][cluster_id][(cond1, cond2)] = cosine similarity
        Includes (cond, cond) keys for self-similarity.
    """
    conds = sorted({cond for (cond, _) in occ_vectors.keys()})
    n_bins = next(iter(occ_vectors.values())).size

    windowed_sim = {wname: {} for wname in windows}

    for wname, (t0, t1) in windows.items():
        i0 = int(t0 / bin_size)
        i1 = int(t1 / bin_size)
        for cl in selected_clusters:
            windowed_sim[wname][cl] = {}

            # Build matrix of vectors across conditions
            vecs = {
                c: occ_vectors.get((c, cl), np.zeros(n_bins))[i0:i1]
                for c in conds
            }

            # Pairwise similarities
            for i in range(len(conds)):
                for j in range(i, len(conds)):  # include self-comparisons
                    c1, c2 = conds[i], conds[j]
                    # if both vectors are all-zero, set similarity to NaN
                    if np.all(vecs[c1][np.newaxis, :] == 0) and np.all(vecs[c2][np.newaxis, :] == 0):
                        sim = np.nan
                    else:
                        sim = cosine_similarity(
                            vecs[c1][np.newaxis, :],
                            vecs[c2][np.newaxis, :]
                        )[0, 0]
                    windowed_sim[wname][cl][(c1, c2)] = float(sim)
    return windowed_sim
# ===== Trialwise helpers (the cluster selection is the one computed above) =====

def build_binary_trial_vectors(
    trial_slices: List[np.ndarray],
    selected_clusters: List[int],
    baseline_bins: int = 2
) -> Tuple[np.ndarray, Dict[int, Tuple[int, int]], int]:
    n_trials = len(trial_slices)
    n_bins_all = max(len(ts) for ts in trial_slices)
    T = max(0, n_bins_all - baseline_bins)
    K = len(selected_clusters)
    if T == 0 or K == 0:
        return np.zeros((n_trials, 0), dtype=np.uint8), {}, 0

    X = np.zeros((n_trials, K * T), dtype=np.uint8)
    cl_to_idx = {cl: k for k, cl in enumerate(sorted(selected_clusters))}
    block_map: Dict[int, Tuple[int, int]] = {}
    for k, cl in enumerate(sorted(selected_clusters)):
        start = k * T
        end = start + T
        block_map[cl] = (start, end)

    for t, arr in enumerate(trial_slices):
        L = len(arr)
        start_bin = min(baseline_bins, L)
        sl = arr[start_bin:L]
        if sl.size == 0:
            continue
        for cl, k in cl_to_idx.items():
            mask = (sl == cl)
            start, end = block_map[cl]
            write_len = min(T, mask.size)
            if write_len > 0:
                X[t, start:start+write_len] = mask[:write_len].astype(np.uint8)
    return X, block_map, T

def jaccard_similarity_binary(X: np.ndarray) -> np.ndarray:
    inter = X @ X.T
    row_sums = X.sum(axis=1, keepdims=True)
    unions = row_sums + row_sums.T - inter
    out = np.divide(inter, unions, where=(unions > 0))
    out[unions == 0] = np.nan
    return out

def summarize_trialwise_by_condition(S, categories, balance=False, seed=0):
    rng = np.random.default_rng(seed)
    cond_within, cond_between = {}, {}
    keys = list(categories.keys())

    # choose balanced indices
    if balance:
        min_n = min(len(categories[c]) for c in keys if len(categories[c])>0)
        bal = {c: rng.choice(categories[c], size=min_n, replace=False) if len(categories[c])>min_n else categories[c]
               for c in keys}
    else:
        bal = categories

    for c in keys:
        idx = bal[c]
        if len(idx) < 2 or S.size == 0:
            cond_within[c] = np.nan
            continue
        sub = S[np.ix_(idx, idx)].astype(float)
        m = ~np.eye(sub.shape[0], dtype=bool)
        vals = sub[m]
        cond_within[c] = float(np.nanmean(vals)) if vals.size > 0 else np.nan

    for i in range(len(keys)):
        for j in range(i+1, len(keys)):
            c1, c2 = keys[i], keys[j]
            i1, i2 = bal[c1], bal[c2]
            if len(i1) == 0 or len(i2) == 0 or S.size == 0:
                cond_between[(c1, c2)] = np.nan
                continue
            sub = S[np.ix_(i1, i2)].astype(float)
            cond_between[(c1, c2)] = float(np.nanmean(sub)) if sub.size > 0 else np.nan
    return cond_within, cond_between
# ===== Trialwise plotting =====
def plot_trialwise_similarity_heatmap(
    S: np.ndarray, categories: dict, out_dir: str,
    plot_title: str, fname: str
):
    if S is None or S.size == 0:
        return
    conds = list(categories.keys())
    order = np.concatenate([categories[c] for c in conds if len(categories[c]) > 0]) if len(conds) else np.arange(S.shape[0])
    if order.size == 0:
        return
    S_ord = S[np.ix_(order, order)]
    plt.figure(figsize=(6, 5))
    im = plt.imshow(S_ord, vmin=0, vmax=1, aspect="auto", interpolation="nearest")
    plt.colorbar(im, fraction=0.046, pad=0.04)
    plt.title(plot_title)
    plt.xlabel("Trials grouped by condition")
    plt.ylabel("Trials grouped by condition")
    ticks, tick_labels, start = [], [], 0
    for c in conds:
        n = len(categories[c])
        if n == 0:
            continue
        end = start + n
        plt.hlines([end - 0.5], xmin=-0.5, xmax=S_ord.shape[1]-0.5, colors="w", linewidth=1)
        plt.vlines([end - 0.5], ymin=-0.5, ymax=S_ord.shape[0]-0.5, colors="w", linewidth=1)
        ticks.append(start + n/2)
        tick_labels.append(c)
        start = end
    plt.xticks(ticks, tick_labels, rotation=45, ha="right")
    plt.yticks(ticks, tick_labels)
    plt.tight_layout()
    os.makedirs(out_dir, exist_ok=True)
    plt.savefig(os.path.join(out_dir, fname), dpi=200)
    plt.show()

def plot_similarity_histograms(S: np.ndarray, categories: dict, out_dir: str, title_prefix: str):
    if S is None or S.size == 0:
        return
    conds = list(categories.keys())
    # within
    for c in conds:
        idx = categories[c]
        if len(idx) < 2:
            continue
        sub = S[np.ix_(idx, idx)].astype(float)
        m = ~np.eye(sub.shape[0], dtype=bool)
        vals = sub[m]
        vals = vals[~np.isnan(vals)]
        if vals.size == 0:
            continue
        plt.figure(figsize=(4.5, 3))
        plt.hist(vals, bins=30, density=True)
        plt.title(f"{title_prefix} within {c}")
        plt.xlabel("Similarity")
        plt.ylabel("Density")
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"hist_within_{c}.png"), dpi=200)
        plt.show()
    # between
    for i in range(len(conds)):
        for j in range(i+1, len(conds)):
            c1, c2 = conds[i], conds[j]
            i1, i2 = categories[c1], categories[c2]
            if len(i1) == 0 or len(i2) == 0:
                continue
            vals = S[np.ix_(i1, i2)].astype(float).ravel()
            vals = vals[~np.isnan(vals)]
            if vals.size == 0:
                continue
            plt.figure(figsize=(4.5, 3))
            plt.hist(vals, bins=30, density=True)
            plt.title(f"{title_prefix} between {c1} vs {c2}")
            plt.xlabel("Similarity")
            plt.ylabel("Density")
            plt.tight_layout()
            plt.savefig(os.path.join(out_dir, f"hist_between_{c1}_vs_{c2}.png"), dpi=200)
            plt.show()

def plot_binary_occ_timecourses_from_X(
    X: np.ndarray, block_map: dict, categories: dict,
    bin_size: float, T: int, out_dir: str, variant_name: str
):
    if X is None or X.size == 0 or T == 0:
        return
    conds = list(categories.keys())
    for cl, (start, end) in block_map.items():
        plt.figure(figsize=(8, 3))
        for c in conds:
            idx = categories[c]
            if len(idx) == 0:
                continue
            block = X[np.ix_(idx, np.arange(start, end))].astype(float)
            mean_curve = block.mean(axis=0)
            times = np.arange(T) * bin_size
            plt.plot(times, mean_curve, label=c)
        plt.title(f"[{variant_name}] Cluster {cl} timecourses from binary")
        plt.xlabel("Time after baseline (s)")
        plt.ylabel("Fraction of trials active")
        plt.ylim(0, 1)
        plt.xlim(0, T * bin_size)
        plt.legend(loc="upper right", fontsize="small")
        plt.tight_layout()
        os.makedirs(out_dir, exist_ok=True)
        plt.savefig(os.path.join(out_dir, f"cluster_{cl}_timecourses_binary.png"), dpi=200)
        plt.show()

def dilate_binary_by_one(X, T, block_map):
    # X is binary, reshape each cluster block to [trials x T], dilate by 1 bin
    X2 = X.copy()
    for cl, (start, end) in block_map.items():
        B = X[:, start:end]
        # pad both sides and OR with shifts
        Bpad = np.pad(B, ((0,0),(1,1)), mode='constant')
        B2 = (Bpad[:, :-2] | B | Bpad[:, 2:]).astype(np.uint8)
        X2[:, start:end] = B2
    return X2
def exclude_baseline_clusters(occ_vectors, selected, baseline_bins=2, thresh=0.1):
    """Drops clusters whose occupancy is >= thresh in any of the first baseline_bins bins, in any condition."""
    keep = []
    conds = {c for (c,_) in occ_vectors.keys()}
    for cl in selected:
        has_base = False
        for c in conds:
            v = occ_vectors.get((c, cl))
            if v is not None and np.any(v[:baseline_bins] >= thresh):
                has_base = True
                break
        if not has_base:
            keep.append(cl)
    return keep
# ===== Trialwise runner for detection day =====
def run_detection_trialwise(
    trial_slices: List[np.ndarray],
    categories: Dict[str, np.ndarray],
    selected_clusters: List[int],
    bin_size: float = 0.5,
    baseline_bins: int = 2,
    out_root: str = None,
    variant_name: str = "all_trials_trialwise",
    save_jaccard: bool = False
):
    # Build the per-trial binary vectors after the baseline bins (clusters selected above)
    X, block_map, T = build_binary_trial_vectors(
        trial_slices, selected_clusters, baseline_bins=baseline_bins
    )
    X = dilate_binary_by_one(X, T, block_map)
    S_cos = cosine_similarity(X) if X.size > 0 else None
    within, between = summarize_trialwise_by_condition(S_cos if S_cos is not None else np.array([]), categories, balance=True)
    S_jac = jaccard_similarity_binary((X > 0).astype(np.uint8)) if (save_jaccard and X.size > 0) else None
    print(f"[{variant_name}] Jaccard similarity matrix shape: {S_jac.shape if S_jac is not None else 'N/A'}")

    # Save under out_root/variant_name
    base_trialwise = out_root if out_root is not None else ""
    out_dir = os.path.join(base_trialwise, variant_name)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "trial_binary_meta.pkl"), "wb") as f:
        pickle.dump({"selected": selected_clusters, "block_map": block_map, "T": T, "baseline_bins": baseline_bins}, f)
    np.save(os.path.join(out_dir, "trial_binary_X.npy"), X)
    if S_cos is not None:
        np.save(os.path.join(out_dir, "S_cos.npy"), S_cos)
    with open(os.path.join(out_dir, "cosine_summaries.pkl"), "wb") as f:
        pickle.dump({"within": within, "between": between}, f)
    if S_jac is not None:
        np.save(os.path.join(out_dir, "S_jaccard.npy"), S_jac)

    # Plots like before
    plot_trialwise_similarity_heatmap(
        S=S_cos, categories=categories, out_dir=out_dir,
        plot_title=f"{variant_name}: trialwise cosine similarity",
        fname="S_cos_heatmap.png"
    )
    plot_similarity_histograms(S=S_cos, categories=categories, out_dir=out_dir, title_prefix="Cosine")
    if S_jac is not None:
        plot_trialwise_similarity_heatmap(
            S=S_jac, categories=categories, out_dir=out_dir,
            plot_title=f"{variant_name}: trialwise Jaccard similarity",
            fname="S_jaccard_heatmap.png"
        )
        plot_similarity_histograms(S=S_jac, categories=categories, out_dir=out_dir, title_prefix="Jaccard")

    plot_binary_occ_timecourses_from_X(
        X=X, block_map=block_map, categories=categories,
        bin_size=bin_size, T=T, out_dir=out_dir, variant_name=variant_name
    )

    print(f"[{variant_name}] trials: {X.shape[0]}  features: {X.shape[1]}  selected clusters: {len(selected_clusters)}")
    print(f"[{variant_name}] within:", {k: (None if np.isnan(v) else round(v, 3)) for k, v in within.items()})
    print(f"[{variant_name}] between:", {str(k): (None if np.isnan(v) else round(v, 3)) for k, v in between.items()})
    return {"X": X, "S_cos": S_cos, "within": within, "between": between, "block_map": block_map, "T": T}

# ---------------------------------------------------------------------------
# Session (run once per session)
# ---------------------------------------------------------------------------
# detection days:  mouse09/sess05, mouse01/sess01, mouse05/sess03, mouse14/sess11, mouse16/sess14
# reversal days:   mouse14/sess13, mouse16/sess15, mouse09/sess10
# psychophysics:   mouse09/sess06, mouse01/sess02, mouse05/sess04, mouse14/sess12
mouse = "mouse05"
day = "sess03"
base_environment = DATA_ROOT + f"/{mouse}/{day}/ML/data/manifold"
# folder for the trial-wise results
trialwise_root = DATA_ROOT + f"/{mouse}/{day}/ML/data/manifold_trialwise_v3"
os.makedirs(trialwise_root, exist_ok=True)
# Load trial_slices and responses
with open(f"{base_environment}/trial_slices.pkl", "rb") as f:
    trial_slices = pickle.load(f)
# (for sessions without an ML\data2 folder, read responses.npy from ML\data; same file)
responses = np.load(DATA_ROOT + r"\{}\{}\ML\data2\responses.npy".format(mouse, day))
# Define condition indices
correct_reject   = np.where(responses == 4)[0]
false_alarm      = np.where(responses == 5)[0]
hit              = np.where(responses == 3)[0]
# for the reversal task, the labels are:
# correct_reject = np.where(responses == 2)[0]
# hit = np.where(responses == 5)[0]
# miss = np.where(responses == 4)[0]
categories = {
    "Hit": hit,
    "Correct Reject": correct_reject,
    "False Alarm": false_alarm
}
# categories = {
#     "Hit": hit,
#     "Correct Reject": correct_reject,
#     "Miss": miss
# }
# Compute occ_vectors
selected_clusters, occ_vectors, sim_dict, filtered_occ = ferdar_cluster_similarity(
    trial_slices, categories, pct_threshold=0.4
)

windows = {
    "opto": (0, 5),
    "reward": (5, 10)
}
windowed_sim = compute_windowed_cosine_similarity(
    occ_vectors,
    selected_clusters,
    bin_size=0.5,
    windows=windows
)
plot_cluster_timecourses_with_similarity(
    occ_vectors,
    selected_clusters,
    sim_dict,
    bin_size=0.5,
    xlim=(0,35)
)

bin_size = 0.5
n_bins = next(iter(occ_vectors.values())).size
times = np.arange(n_bins) * bin_size

# get the list of conditions and clusters
conds = sorted({c for (c, _) in occ_vectors})
clusters = sorted({cl for (_, cl) in occ_vectors})

for cond in conds:
    plt.figure(figsize=(10, 4))
    for cl in clusters[1:]:
        # plot only the selected clusters
        if cl not in selected_clusters:
            continue
        vec = occ_vectors.get((cond, cl), None)
        if vec is None:
            continue
        plt.plot(times, vec, label=f'Cluster {cl}')
    plt.title(f'Condition: {cond}')
    plt.xlabel('Time (s)')
    plt.ylabel(f'Proportion of trials')
    plt.ylim(0, 1)
    plt.xlim(0, 35)
    plt.legend(title='Cluster', bbox_to_anchor=(1.02, 1), loc='upper left')
    plt.tight_layout()
    plt.show()


# --- Save per-mouse results ---
save_mouse_results(
    base_environment,
    mouse,
    day,
    filtered_occ,
    sim_dict,
    windowed_sim=windowed_sim
)

# Trialwise pair similarity for detection day

_ = run_detection_trialwise(
    trial_slices=trial_slices,
    categories=categories,
    selected_clusters=selected_clusters,   # clusters selected above
    bin_size=0.5,
    baseline_bins=2,
    out_root=trialwise_root,
    variant_name="all_trials_trialwise",
    save_jaccard=False
)
