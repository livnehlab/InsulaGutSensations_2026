"""
Detection and reversal days: across-mice summary of the manifold cluster similarity
(per-session results saved by cluster_similarity.py).

1) plot_condition_similarity: mean cosine similarity between / within conditions over the
   selected clusters of each mouse (bars = mean +/- SEM across mice, dots = mice).
2) plot_windowed_condition_similarity: the same in the opto (0-5 s) and reward (5-10 s) windows.
3) plot_fraction_per_condition: for each condition, the fraction of mice with at least one cluster
   at or above per_mouse_thresh in each bin (for False Alarm also the CR+Hit maximum).
4) plot_condition_similarity_trialwise: mean trial-by-trial cosine similarity within / between
   conditions (from cosine_summaries.pkl).
Rows with the plotted per-mouse values are appended to condition_similarity_results.csv/.pkl.

As set here, the script runs the reversal days (Hit / CR / Miss) from the <mouse>_<session>_results
folders with per_mouse_thresh = 0.2. For the detection days use the commented-out mice_days list,
the <mouse>_<session>_results_v2 folders (written by cluster_similarity.py), per_mouse_thresh = 0.3
and the Hit / CR / FA condition pairs. Note that the time axis uses bin_size = 0.5 s, while one bin
is 7 frames at 15 Hz (0.467 s).
"""
import os
import pickle
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import sem
import matplotlib
import pandas as pd
matplotlib.rcParams['pdf.fonttype'] = 42
plt.rcParams["font.family"] = "Arial"

# ---------------------------------------------------------------------------
# Data locations (set these before running)
# ---------------------------------------------------------------------------
DATA_ROOT    = r'path\to\2p_data'  # folder with the imaging sessions (<mouse>/<session>/ML/...)
RESULTS_ROOT = r'path\to\results'  # folder where the across-mice results are saved


def _pair_str(pair):
    a, b = pair
    return f"{a}-{b}"

def _append_results(rows_path_csv, rows_path_pkl, rows):
    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(rows_path_csv), exist_ok=True)
    write_header = not os.path.isfile(rows_path_csv)
    df.to_csv(rows_path_csv, mode="a", index=False, header=write_header)
    if os.path.isfile(rows_path_pkl):
        old = pd.read_pickle(rows_path_pkl)
        df_all = pd.concat([old, df], ignore_index=True)
    else:
        df_all = df
    df_all.to_pickle(rows_path_pkl)

def _normalize_per_mouse_max(per_mouse_means_by_pair):
    pairs = list(per_mouse_means_by_pair.keys())
    if not pairs:
        return {}, np.array([], float)
    n_mice = max(len(per_mouse_means_by_pair[p]) for p in pairs)
    max_per_mouse = []
    for i in range(n_mice):
        vals_i = [per_mouse_means_by_pair[p][i] for p in pairs if i < len(per_mouse_means_by_pair[p])]
        vals_i = [v for v in vals_i if not np.isnan(v)]
        max_per_mouse.append(np.nanmax(vals_i) if len(vals_i) else np.nan)
    norm = {p: [] for p in pairs}
    for p in pairs:
        for i, v in enumerate(per_mouse_means_by_pair[p]):
            m = max_per_mouse[i]
            if np.isnan(v) or np.isnan(m) or m == 0:
                norm[p].append(np.nan)
            else:
                norm[p].append(v / m)
    return norm, np.array(max_per_mouse, float)
def load_all_results(mice_days, base_env):
    """
    Loads occ_vectors and sim_dict for each (mouse, day) tuple.
    Returns lists of occ_vectors dicts and sim_dict dicts.
    """
    occ_list = []
    sim_list = []
    for mouse, day in mice_days:
        mouse_dir = f"{base_env}/{mouse}/{day}/ML/data/manifold"
        out_dir = f"{mouse_dir}/{mouse}_{day}_results"
        with open(f"{out_dir}/filtered_occ.pkl", "rb") as f:
            occ_list.append(pickle.load(f))
        with open(f"{out_dir}/sim_dict.pkl", "rb") as f:
            sim_list.append(pickle.load(f))
    return occ_list, sim_list

def plot_condition_similarity(
    sim_list,
    condition_pairs,
    output_dir,
    mice_days=None,
    variant="unknown",
    normalize_per_mouse_max=True,
    title="Mean condition similarity across mice"
):
    per_mouse_means = {pair: [] for pair in condition_pairs}
    for sim_dict in sim_list:
        for pair in condition_pairs:
            vals = [sim_dict[cl].get(pair, np.nan) for cl in sim_dict]
            per_mouse_means[pair].append(np.nanmean(vals))

    raw_per_mouse = {p: per_mouse_means[p][:] for p in condition_pairs}

    if normalize_per_mouse_max:
        per_mouse_means, per_mouse_max = _normalize_per_mouse_max(per_mouse_means)
        ylabel = "Cosine similarity (per-mouse max normalized)"
    else:
        per_mouse_max = np.full(len(next(iter(raw_per_mouse.values()))), np.nan)
        ylabel = "Cosine similarity"

    means = [np.nanmean(per_mouse_means[p]) for p in condition_pairs]
    errors = [sem([v for v in per_mouse_means[p] if not np.isnan(v)]) for p in condition_pairs]

    x = np.arange(len(condition_pairs))
    plt.figure(figsize=(6,4))
    plt.bar(x, means, yerr=errors, capsize=5)
    for i, pair in enumerate(condition_pairs):
        for val in per_mouse_means[pair]:
            if not np.isnan(val):
                plt.plot(i, val, 'o', color='gray', alpha=0.5)
    n_mice = len(per_mouse_means[condition_pairs[0]])
    for i_mouse in range(n_mice):
        vals = []
        ok = True
        for pair in condition_pairs:
            v = per_mouse_means[pair][i_mouse]
            if np.isnan(v):
                ok = False
                break
            vals.append(v)
        if ok:
            plt.plot(x, vals, 'o--', color='gray', alpha=0.3)

    plt.xticks(x, [_pair_str(p) for p in condition_pairs], rotation=45, ha='right')
    plt.ylabel(ylabel)
    plt.title(title)
    plt.ylim(0, 1)
    plt.tight_layout()
    os.makedirs(output_dir, exist_ok=True)
    plt.savefig(f"{output_dir}/condition_similarity.png")
    plt.savefig(f"{output_dir}/condition_similarity.pdf")
    plt.show()

    # save rows
    rows = []
    for i in range(n_mice):
        mouse, day = mice_days[i] if mice_days and i < len(mice_days) else ("NA", "NA")
        for pair in condition_pairs:
            rows.append({
                "variant": variant,
                "window": "all",
                "mouse": mouse,
                "day": day,
                "pair": _pair_str(pair),
                "value_raw": raw_per_mouse[pair][i],
                "value_norm": per_mouse_means[pair][i] if normalize_per_mouse_max else np.nan,
                "per_mouse_max": per_mouse_max[i],
                "plot_type": "aggregate"
            })
    _append_results(
        os.path.join(output_dir, "condition_similarity_results.csv"),
        os.path.join(output_dir, "condition_similarity_results.pkl"),
        rows
    )
def plot_fraction_per_condition(occ_list, per_mouse_thresh, bin_size, xlim=None, output_dir=None):
    """
    For each condition, line plot of the fraction of mice that have at least one cluster
    with occupancy >= per_mouse_thresh in each time bin (mean across mice of the per-mouse
    0/1 values; no SEM is drawn).

    If the condition is 'False Alarm', also plots a CR+Hit composite line (element-wise max).
    """
    # infer conditions
    conditions = sorted({cond for occ in occ_list for (cond, _) in occ.keys()})

    for cond in conditions:
        all_frac = []
        all_comb = []

        for occ in occ_list:
            vecs = [v for (c, cl), v in occ.items() if c == cond]
            if not vecs:
                continue
            M = np.vstack(vecs)
            binary = (M >= per_mouse_thresh).astype(float)
            max = np.max(binary, axis=0)
            all_frac.append(max)

            # If plotting False Alarm, prepare combined CR+Hit line
            if cond == "False Alarm":
                hit_vecs = [v for (c, cl), v in occ.items() if c == "Hit"]
                cr_vecs = [v for (c, cl), v in occ.items() if c == "Correct Reject"]
                if hit_vecs and cr_vecs:
                    M_hit = np.vstack(hit_vecs)
                    M_cr  = np.vstack(cr_vecs)
                    binary_hit = (M_hit >= per_mouse_thresh).astype(float)
                    binary_cr  = (M_cr  >= per_mouse_thresh).astype(float)
                    max_hit = np.max(binary_hit, axis=0)
                    max_cr  = np.max(binary_cr, axis=0)
                    combined = np.maximum(max_hit, max_cr)
                    all_comb.append(combined)

        if not all_frac:
            continue

        # trim to shortest
        min_len = min(f.size for f in all_frac)
        all_frac = np.vstack([f[:min_len] for f in all_frac])

        mean_frac = np.nanmean(all_frac, axis=0)
        times = np.arange(min_len) * bin_size

        plt.figure(figsize=(10, 3))
        plt.plot(times, mean_frac, label=f"{cond}", color="black", linewidth=2)

        # Add CR+Hit line
        if cond == "False Alarm" and all_comb:
            min_len_comb = min(f.size for f in all_comb)
            all_comb = np.vstack([f[:min_len_comb] for f in all_comb])
            mean_comb = np.nanmean(all_comb, axis=0)
            comb_times = np.arange(min_len_comb) * bin_size
            plt.plot(comb_times, mean_comb, label="CR+Hit (max)", color="blue", linestyle="--")

        plt.axvspan(5, 7, color='gray', alpha=0.1, label="Odor")
        plt.axvspan(1, 5, color='red', alpha=0.1, label="Opto")
        plt.title(f"{cond}")
        plt.xlabel("Time (s)")
        plt.ylabel("Fraction of mice clusters active")
        if xlim:
            plt.xlim(*xlim)
        plt.tight_layout()
        plt.legend()
        plt.savefig(f"{output_dir}/{cond}_fraction_per_condition.png")
        plt.savefig(f"{output_dir}/{cond}_fraction_per_condition.pdf")
        plt.show()

# def plot_fraction_per_condition(occ_list, per_mouse_thresh, bin_size, xlim=None, output_dir=None):
#     """
#     For each condition, line–plot the mean ± SEM across mice of the fraction
#     of clusters (for that condition) active at each time bin.
#
#     occ_list : list of occ_vectors dicts
#       each dict maps (condition, cluster_id) -> 1D proportion array
#     per_mouse_thresh : float
#       threshold to call a cluster “active” in a given bin
#     bin_size : float
#       time (s) per bin
#     xlim : tuple (xmin, xmax) or None
#       if set, apply to all plots
#     """
#     # infer conditions
#     conditions = sorted({cond for occ in occ_list for (cond, _) in occ.keys()})
#
#     for cond in conditions:
#         # build per‐mouse global fractions for this condition
#         all_frac = []
#         for occ in occ_list:
#             # collect all cluster‐vectors for this condition
#             vecs = [v for (c, cl), v in occ.items() if c == cond]
#             if not vecs:
#                 continue
#             M = np.vstack(vecs)  # shape = (n_clusters_cond, n_bins)
#             binary = (M >= per_mouse_thresh).astype(float)
#             max = np.max(binary, axis=0)  # max across clusters for each bin
#             all_frac.append(max)
#
#         if not all_frac:
#             continue
#
#         # trim to shortest
#         min_len = min(f.size for f in all_frac)
#         all_frac = np.vstack([f[:min_len] for f in all_frac])  # (n_mice, min_len)
#
#         # mean & SEM
#         mean_frac = np.nanmean(all_frac, axis=0)
#         # err = sem(all_frac, axis=0, nan_policy='omit')
#         times = np.arange(min_len) * bin_size
#
#         # plot
#         plt.figure(figsize=(10, 3))
#         plt.plot(times, mean_frac, label=f"{cond}", color="black", linewidth=2)
#         # plt.fill_between(times, mean_frac - err, mean_frac + err, alpha=0.3)
#         # mark the time of the opto stimulation and odor with shaded areas
#         plt.axvspan(5, 7, color='gray', alpha=0.1, label="Odor")
#         plt.axvspan(1, 5, color='red', alpha=0.1, label="Opto")
#         plt.title(f"{cond}")
#         plt.xlabel("Time (s)")
#         plt.ylabel(f"Fraction of mice clusters active")
#         if xlim:
#             plt.xlim(*xlim)
#         # plt.ylim(0, 5)
#         plt.tight_layout()
#         plt.savefig(f"{output_dir}/{cond}_fraction_per_condition.png")
#         plt.savefig(f"{output_dir}/{cond}_fraction_per_condition.pdf")
#         plt.show()

def load_windowed_sim(mice_days, base_env):
    """
    Load saved windowed cosine similarity results.
    Returns: list of dicts, each: window_name -> cluster -> (cond1, cond2) -> similarity
    """
    sim_windows = []
    for mouse, day in mice_days:
        mouse_dir = f"{base_env}/{mouse}/{day}/ML/data/manifold"
        out_dir = f"{mouse_dir}/{mouse}_{day}_results"
        with open(f"{out_dir}/windowed_sim.pkl", "rb") as f:
            sim_windows.append(pickle.load(f))
    return sim_windows

# def plot_windowed_condition_similarity(windowed_sim_list, condition_pairs, output_dir):
#     """
#     Plot bar graphs of cosine similarities per window across mice.
#
#     Parameters
#     ----------
#     windowed_sim_list : list of dicts
#         Each dict: window_name -> cluster_id -> (cond1, cond2) -> similarity
#     condition_pairs : list of tuple
#         Pairs of condition labels to compare
#     output_dir : str
#         Folder to save plots
#     """
#     all_windows = windowed_sim_list[0].keys()
#
#     for wname in all_windows:
#         per_mouse_means = {pair: [] for pair in condition_pairs}
#
#         for sim_dict in windowed_sim_list:
#             sim_by_cluster = sim_dict[wname]
#             for pair in condition_pairs:
#                 vals = [sim_by_cluster[cl].get(pair, np.nan) for cl in sim_by_cluster]
#                 valid_vals = [v for v in vals if not np.isnan(v)]
#                 if all(np.isnan(v) for v in vals):
#                     print(f"All NaNs for pair {pair} in window {wname}")
#                 per_mouse_means[pair].append(np.nanmean(valid_vals) if valid_vals else np.nan)
#
#         # Filter out pairs with all-NaN values across mice
#         filtered_pairs = [
#             pair for pair in condition_pairs
#             if any(not np.isnan(v) for v in per_mouse_means[pair])
#         ]
#
#         if not filtered_pairs:
#             print(f"Skipping window '{wname}': no valid data for any condition pair.")
#             continue
#
#         means = [np.nanmean(per_mouse_means[p]) for p in filtered_pairs]
#         errors = [sem([v for v in per_mouse_means[p] if not np.isnan(v)]) for p in filtered_pairs]
#         x = np.arange(len(filtered_pairs))
#         print(f"\nPlotting window: {wname}")
#         for i, pair in enumerate(filtered_pairs):
#             print(
#                 f"{i}: {pair} → mean = {means[i]:.2f}, n_mice = {len([v for v in per_mouse_means[pair] if not np.isnan(v)])}")
#         plt.figure(figsize=(6, 4))
#         plt.bar(x, means, yerr=errors, capsize=5)
#
#         for i, pair in enumerate(filtered_pairs):
#             for val in per_mouse_means[pair]:
#                 if not np.isnan(val):
#                     plt.plot(i, val, 'o', color='gray', alpha=0.5)
#
#         for i in range(len(windowed_sim_list)):
#             line_vals = [
#                 per_mouse_means[pair][i] for pair in filtered_pairs
#                 if not np.isnan(per_mouse_means[pair][i])
#             ]
#             if len(line_vals) == len(filtered_pairs):  # only plot full lines
#                 plt.plot(x, line_vals, 'o--', color='gray', alpha=0.3)
#
#         plt.xticks(x, [f"{a}-{b}" for a, b in filtered_pairs], rotation=45, ha='right')
#         plt.ylabel("Cosine similarity")
#         plt.title(f"Condition similarity ({wname} window)")
#         plt.ylim(0, 1)
#         plt.tight_layout()
#         plt.savefig(f"{output_dir}/condition_similarity_{wname}.png")
#         plt.savefig(f"{output_dir}/condition_similarity_{wname}.pdf")
#         plt.show()
def plot_windowed_condition_similarity(
    windowed_sim_list,
    condition_pairs,
    output_dir,
    mice_days=None,
    variant="unknown",
    normalize_per_mouse_max=True
):
    all_windows = list(windowed_sim_list[0].keys())

    for wname in all_windows:
        per_mouse_means = {pair: [] for pair in condition_pairs}
        for sim_dict in windowed_sim_list:
            sim_by_cluster = sim_dict[wname]
            for pair in condition_pairs:
                vals = [sim_by_cluster[cl].get(pair, np.nan) for cl in sim_by_cluster]
                per_mouse_means[pair].append(np.nanmean([v for v in vals if not np.isnan(v)]))

        # drop windows with no data
        if not any(any(not np.isnan(v) for v in per_mouse_means[p]) for p in per_mouse_means):
            print(f"Skipping window '{wname}': no valid data")
            continue

        raw_per_mouse = {p: per_mouse_means[p][:] for p in condition_pairs}

        if normalize_per_mouse_max:
            per_mouse_means, per_mouse_max = _normalize_per_mouse_max(per_mouse_means)
            ylabel = "Cosine similarity (per-mouse max normalized)"
        else:
            per_mouse_max = np.full(len(next(iter(raw_per_mouse.values()))), np.nan)
            ylabel = "Cosine similarity"

        filtered_pairs = [p for p in condition_pairs if any(not np.isnan(v) for v in per_mouse_means[p])]

        means = [np.nanmean(per_mouse_means[p]) for p in filtered_pairs]
        errors = [sem([v for v in per_mouse_means[p] if not np.isnan(v)]) for p in filtered_pairs]

        x = np.arange(len(filtered_pairs))
        plt.figure(figsize=(6,4))
        plt.bar(x, means, yerr=errors, capsize=5)
        for i, pair in enumerate(filtered_pairs):
            for val in per_mouse_means[pair]:
                if not np.isnan(val):
                    plt.plot(i, val, 'o', color='gray', alpha=0.5)

        n_mice = len(per_mouse_means[filtered_pairs[0]]) if filtered_pairs else 0
        for i_mouse in range(n_mice):
            vals = []
            ok = True
            for pair in filtered_pairs:
                v = per_mouse_means[pair][i_mouse]
                if np.isnan(v):
                    ok = False
                    break
                vals.append(v)
            if ok:
                plt.plot(x, vals, 'o--', color='gray', alpha=0.3)

        plt.xticks(x, [_pair_str(p) for p in filtered_pairs], rotation=45, ha='right')
        plt.ylabel(ylabel)
        plt.title(f"{wname} window")
        plt.tight_layout()
        os.makedirs(output_dir, exist_ok=True)
        plt.savefig(f"{output_dir}/condition_similarity_{wname}.png")
        plt.savefig(f"{output_dir}/condition_similarity_{wname}.pdf")
        plt.show()

        # save rows
        rows = []
        for i in range(n_mice):
            mouse, day = mice_days[i] if mice_days and i < len(mice_days) else ("NA", "NA")
            for pair in filtered_pairs:
                rows.append({
                    "variant": variant,
                    "window": wname,
                    "mouse": mouse,
                    "day": day,
                    "pair": _pair_str(pair),
                    "value_raw": raw_per_mouse[pair][i],
                    "value_norm": per_mouse_means[pair][i] if normalize_per_mouse_max else np.nan,
                    "per_mouse_max": per_mouse_max[i],
                    "plot_type": "windowed"
                })
        _append_results(
            os.path.join(output_dir, "condition_similarity_results.csv"),
            os.path.join(output_dir, "condition_similarity_results.pkl"),
            rows
        )

# ========= Trialwise cross-mice loaders and plots =========
def _results_root_trialwise(base_root, mouse, day, trialwise_dir="manifold_trialwise_v2"):
    """
    Root folder for trialwise outputs.
    Example: <DATA_ROOT>\<mouse>\<day>\ML\data\<trialwise_dir>
    """
    return os.path.join(base_root, mouse, day, "ML", "data", trialwise_dir)

def load_trialwise_results_across_mice(mice_days, base_root, variant_name, trialwise_dir="manifold_trialwise_v2"):
    """
    Loads trialwise results for each (mouse, day), saved under:
      <base_root>/<mouse>/<day>/ML/data/<trialwise_dir>/<variant_name>/

    Returns a list of dicts with keys:
      'mouse','day','cos_summaries','X','S_cos','meta'
    Only 'cos_summaries' is required for group plotting.
    """
    out = []
    for mouse, day in mice_days:
        var_dir = os.path.join(_results_root_trialwise(base_root, mouse, day, trialwise_dir), variant_name)
        if not os.path.isdir(var_dir):
            print(f"[load_trialwise] missing folder: {var_dir}")
            continue

        # required
        with open(os.path.join(var_dir, "cosine_summaries.pkl"), "rb") as f:
            cos_sum = pickle.load(f)

        # optional
        X_path = os.path.join(var_dir, "trial_binary_X.npy")
        S_path = os.path.join(var_dir, "S_cos.npy")
        meta_path = os.path.join(var_dir, "trial_binary_meta.pkl")

        X = np.load(X_path) if os.path.isfile(X_path) else None
        S = np.load(S_path) if os.path.isfile(S_path) else None
        meta = None
        if os.path.isfile(meta_path):
            with open(meta_path, "rb") as f:
                meta = pickle.load(f)

        out.append({
            "mouse": mouse, "day": day,
            "cos_summaries": cos_sum,
            "X": X, "S_cos": S, "meta": meta
        })
    return out

def plot_condition_similarity_trialwise(
    trialwise_list,
    condition_pairs,
    output_dir,
    title="Mean condition similarity across mice (trialwise)",
    mice_days=None,
    variant="unknown",
    normalize_per_mouse_max=True
):
    if len(trialwise_list) == 0:
        print("No trialwise items to plot")
        return

    per_mouse = {pair: [] for pair in condition_pairs}
    for item in trialwise_list:
        sums = item["cos_summaries"]
        w = sums.get("within", {})
        b = sums.get("between", {})
        for pair in condition_pairs:
            if pair[0] == pair[1]:
                per_mouse[pair].append(w.get(pair[0], np.nan))
            else:
                per_mouse[pair].append(b.get(pair, np.nan))

    raw_per_mouse = {p: per_mouse[p][:] for p in condition_pairs}

    if normalize_per_mouse_max:
        per_mouse, per_mouse_max = _normalize_per_mouse_max(per_mouse)
        ylabel = "Cosine similarity (per-mouse max normalized)"
    else:
        per_mouse_max = np.full(len(next(iter(raw_per_mouse.values()))), np.nan)
        ylabel = "Cosine similarity"

    means = [np.nanmean(per_mouse[p]) for p in condition_pairs]
    errors = [sem([v for v in per_mouse[p] if not np.isnan(v)]) for p in condition_pairs]

    x = np.arange(len(condition_pairs))
    plt.figure(figsize=(6,4))
    plt.bar(x, means, yerr=errors, capsize=5)
    for i, pair in enumerate(condition_pairs):
        for val in per_mouse[pair]:
            if not np.isnan(val):
                plt.plot(i, val, 'o', color='gray', alpha=0.5)

    n_mice = len(per_mouse[condition_pairs[0]])
    for i in range(n_mice):
        vals_i = []
        ok = True
        for pair in condition_pairs:
            v = per_mouse[pair][i]
            if np.isnan(v):
                ok = False
                break
            vals_i.append(v)
        if ok:
            plt.plot(x, vals_i, 'o--', color='gray', alpha=0.3)

    plt.xticks(x, [_pair_str(p) for p in condition_pairs], rotation=45, ha='right')
    plt.ylabel(ylabel)
    plt.title(title)
    plt.ylim(0, 1)
    plt.tight_layout()
    os.makedirs(output_dir, exist_ok=True)
    plt.savefig(os.path.join(output_dir, "condition_similarity_trialwise.png"))
    plt.savefig(os.path.join(output_dir, "condition_similarity_trialwise.pdf"))
    plt.show()

    rows = []
    for i in range(n_mice):
        mouse, day = mice_days[i] if mice_days and i < len(mice_days) else ("NA", "NA")
        for pair in condition_pairs:
            rows.append({
                "variant": variant,
                "window": "all",
                "mouse": mouse,
                "day": day,
                "pair": _pair_str(pair),
                "value_raw": raw_per_mouse[pair][i],
                "value_norm": per_mouse[pair][i] if normalize_per_mouse_max else np.nan,
                "per_mouse_max": per_mouse_max[i],
                "plot_type": "trialwise"
            })
    _append_results(
        os.path.join(output_dir, "condition_similarity_results.csv"),
        os.path.join(output_dir, "condition_similarity_results.pkl"),
        rows
    )
# === Running cross-mice plots ===

# Sessions (mouse, day)
# detection days:
# mice_days = [("mouse09","sess05"), ("mouse01","sess01"), ("mouse05", "sess03"), ("mouse14", "sess11")]#, ("mouse16", "sess14") ]  # extend as needed
# reversal days:
mice_days = [("mouse14", "sess13"), ("mouse16", "sess15"), ("mouse09", "sess10")]
# psychophysics days:
# mice_days = [("mouse09", "sess06"),  ("mouse01","sess02"), ("mouse05", "sess04"), ("mouse14", "sess12")]
# condition_pairs = [("Hit","Correct Reject"),("Hit","False Alarm"),("Correct Reject","False Alarm"), ("Hit", "Hit"), ("Correct Reject", "Correct Reject"), ("False Alarm", "False Alarm")]
condition_pairs = [("Hit","Correct Reject"),("Hit","Miss"),("Correct Reject","Miss"), ("Hit", "Hit"), ("Correct Reject", "Correct Reject"), ("Miss", "Miss")]
base_environment = DATA_ROOT
output_dir = RESULTS_ROOT + r"\manifold_detetion_v13_not_norm"
os.makedirs(output_dir, exist_ok=True)
normalization = False  # whether to normalize each mouse to its maximum across the plotted pairs
# Load per-mouse results
occ_list, sim_list = load_all_results(mice_days, base_environment)
# 1) remove cluster -1 from each occ_vectors dict
occ_list = [
    { (cond, cl): vec
      for (cond, cl), vec in occ.items()
      if cl != -1}
    for occ in occ_list
]

# 2) remove cluster -1 from each sim_dict
sim_list = [
    { cl: sims
      for cl, sims in sim.items()
      if cl != -1}
    for sim in sim_list
]
# Plot bar plot of condition similarities
plot_condition_similarity(
    sim_list,
    condition_pairs,
    output_dir,
    mice_days=mice_days,
    variant="manifold_aggregate",
    normalize_per_mouse_max=normalization
)
# Load windowed similarity results
windowed_sim_list = load_windowed_sim(mice_days, base_environment)
# remove cluster -1 from each windowed_sim_list
windowed_sim_list = [
    { wname: { cl: sims
              for cl, sims in sim_by_cluster.items()
              if cl != -1 }
      for wname, sim_by_cluster in sim_dict.items() }
    for sim_dict in windowed_sim_list
]

# Plot per-window condition similarity
plot_windowed_condition_similarity(
    windowed_sim_list,
    condition_pairs=[
        ("Correct Reject", "Hit"),
        ("Miss", "Hit"),
        ("Correct Reject", "Miss"),
        ("Hit", "Hit"),
        ("Correct Reject", "Correct Reject"),
        ("Miss", "Miss"),
    ],
    output_dir=output_dir,
    mice_days=mice_days,
    variant="manifold_windowed",
    normalize_per_mouse_max=normalization
)
# Plot averaged global fraction line plot
plot_fraction_per_condition(
    occ_list,
    per_mouse_thresh=0.2,
    bin_size=0.5,
    xlim=(0,35),
    output_dir=output_dir
)

# Trialwise: pooled_high_freqs_trialwise (skipped with a message if the folders do not exist)
variant_tw = "pooled_high_freqs_trialwise"
out_dir_tw = os.path.join(output_dir, variant_tw)
os.makedirs(out_dir_tw, exist_ok=True)

tw_list = load_trialwise_results_across_mice(
    mice_days,
    base_environment,          # same root as above (DATA_ROOT)
    variant_tw,
    trialwise_dir="manifold_trialwise"
)
# Trialwise: pooled_high_freqs_trialwise
plot_condition_similarity_trialwise(
    tw_list,
    condition_pairs=[("Hit","Correct Reject"),
                     ("Hit","False Alarm"),
                     ("Correct Reject","False Alarm"),
                     ("Hit","Hit"),
                     ("Correct Reject","Correct Reject"),
                     ("False Alarm","False Alarm")],
    output_dir=out_dir_tw,
    title="Mean condition similarity across mice (trialwise, pooled)",
    mice_days=mice_days,
    variant=variant_tw,
    normalize_per_mouse_max=normalization
)
# Trialwise: all_trials_all_freqs_trialwise
variant_tw = "all_trials_trialwise"
out_dir_tw = os.path.join(output_dir, variant_tw)
os.makedirs(out_dir_tw, exist_ok=True)

tw_list = load_trialwise_results_across_mice(
    mice_days,
    base_environment,
    variant_tw,
    trialwise_dir="manifold_trialwise"
)
# Trialwise: all_trials_trialwise
plot_condition_similarity_trialwise(
    tw_list,
    condition_pairs=[("Hit","Correct Reject"),
                     ("Hit","False Alarm"),
                     ("Correct Reject","False Alarm"),
                     ("Hit","Hit"),
                     ("Correct Reject","Correct Reject"),
                     ("False Alarm","False Alarm")],
    output_dir=out_dir_tw,
    title="Mean condition similarity across mice (trialwise, all trials)",
    mice_days=mice_days,
    variant=variant_tw,
    normalize_per_mouse_max=normalization
)