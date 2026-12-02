"""
Psychophysics: across-mice summary of the manifold cluster similarity. Reads the per-session
results in <DATA_ROOT>/<mouse>/<session>/ML/data/manifold_v4_trialwise/<variant>/ (saved by the
psychophysics per-session cluster-similarity script):
  pooled_high_freqs_trialwise     - trials of the pooled high frequencies
  all_trials_all_freqs_trialwise  - all trials, all frequencies
  per_freq_*                      - one variant per frequency (listed from the first session)

For each variant: the fraction of mice with at least one cluster at or above per_mouse_thresh in
each bin (plot_fraction_per_condition) and the mean trial-by-trial cosine similarity within /
between Hit, CR and FA (plot_condition_similarity_trialwise); for the per-frequency variants also
the cluster-level and windowed similarities. Rows with the plotted per-mouse values are appended
to condition_similarity_results.csv/.pkl. Note that the time axis uses bin_size = 0.5 s, while
one bin is 7 frames at 15 Hz (0.467 s).
"""
import os
import pickle
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import sem
import matplotlib
import pandas as pd
from collections import defaultdict
plt.rcParams["font.family"] = "Arial"
matplotlib.rcParams['pdf.fonttype'] = 42

# ---------------------------------------------------------------------------
# Data locations (set these before running)
# ---------------------------------------------------------------------------
DATA_ROOT    = r'path\to\2p_data'  # folder with the imaging sessions (<mouse>/<session>/ML/...)
RESULTS_ROOT = r'path\to\results'  # folder where the across-mice results are saved

# ------------------------------------------------------------------
# Loaders for the variant-based save structure
# ------------------------------------------------------------------
def _pair_str(pair):
    a, b = pair
    return f"{a}-{b}"

def _append_results(rows_path_csv, rows_path_pkl, rows):
    """Append results to CSV and save a full pickle snapshot for convenience."""
    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(rows_path_csv), exist_ok=True)
    # Append or create CSV
    write_header = not os.path.isfile(rows_path_csv)
    df.to_csv(rows_path_csv, mode="a", index=False, header=write_header)
    # Save a pickle with the entire table for quick loading
    if os.path.isfile(rows_path_pkl):
        old = pd.read_pickle(rows_path_pkl)
        df_all = pd.concat([old, df], ignore_index=True)
    else:
        df_all = df
    df_all.to_pickle(rows_path_pkl)

def _normalize_per_mouse_max(per_mouse_means_by_pair):
    """
    Input: dict pair -> list of values per mouse (length = n_mice)
    Output: normalized dict, and the per-mouse max vector.
    """
    pairs = list(per_mouse_means_by_pair.keys())
    n_mice = max(len(per_mouse_means_by_pair[p]) for p in pairs) if pairs else 0
    # build per-mouse maxima
    max_per_mouse = []
    for i in range(n_mice):
        vals_i = [per_mouse_means_by_pair[p][i] for p in pairs if i < len(per_mouse_means_by_pair[p])]
        vals_i = [v for v in vals_i if not np.isnan(v)]
        max_per_mouse.append(np.nanmax(vals_i) if len(vals_i) else np.nan)
    # normalize
    norm = {p: [] for p in pairs}
    for p in pairs:
        for i, v in enumerate(per_mouse_means_by_pair[p]):
            m = max_per_mouse[i]
            if np.isnan(v) or np.isnan(m) or m == 0:
                norm[p].append(np.nan)
            else:
                norm[p].append(v / m)
    return norm, np.array(max_per_mouse, float)
def _results_root(base_root, mouse, day):
    # e.g. <DATA_ROOT>\mouse09\sess06\ML\data\manifold_v4_trialwise
    return os.path.join(base_root, mouse, day, "ML", "data", "manifold_v4_trialwise") #, f"{mouse}_{day}_results"

def load_variant_results(mice_days, base_root, variant_name):
    """
    Load occ_vectors and sim_dict for a specific variant across mice.
    Looks in:
      <base_root>/<mouse>/<day>/ML/data/manifold_v4_trialwise/<variant_name>/
    Returns: occ_list, sim_list
    """
    occ_list, sim_list = [], []
    for mouse, day in mice_days:
        var_dir = os.path.join(_results_root(base_root, mouse, day), variant_name)
        if not os.path.isdir(var_dir):
            raise FileNotFoundError(f"Missing variant folder: {var_dir}")
        with open(os.path.join(var_dir, "filtered_occ.pkl"), "rb") as f:
            occ_list.append(pickle.load(f))
        with open(os.path.join(var_dir, "sim_dict.pkl"), "rb") as f:
            sim_list.append(pickle.load(f))
    # strip cluster -1 if present
    occ_list = [{(c, cl): v for (c, cl), v in occ.items() if cl != -1} for occ in occ_list]
    sim_list = [{cl: s for cl, s in sim.items() if cl != -1} for sim in sim_list]
    return occ_list, sim_list

def load_variant_windowed(mice_days, base_root, variant_name):
    """
    Load windowed_sim for a specific variant across mice.
    Returns list of dicts: window_name -> cluster -> (cond1, cond2) -> similarity
    """
    out = []
    for mouse, day in mice_days:
        var_dir = os.path.join(_results_root(base_root, mouse, day), variant_name)
        with open(os.path.join(var_dir, "windowed_sim.pkl"), "rb") as f:
            d = pickle.load(f)
        # strip -1
        d = {w: {cl: s for cl, s in sim_by_cluster.items() if cl != -1} for w, sim_by_cluster in d.items()}
        out.append(d)
    return out

def list_per_freq_variants(base_root, mouse, day):
    """
    Inspect one session and list all per-frequency variant subfolders:
      per_freq_*. Example: per_freq_15p0Hz
    """
    root = _results_root(base_root, mouse, day)
    if not os.path.isdir(root):
        raise FileNotFoundError(f"Missing session root: {root}")
    return sorted([d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)) and d.startswith("per_freq_")])

# ------------------------------------------------------------------
# Plotting helpers
# ------------------------------------------------------------------

def plot_condition_similarity(
    sim_list,
    condition_pairs,
    output_dir,
    mice_days=None,
    variant="unknown",
    normalize_per_mouse_max=True,
    title="Mean condition similarity across mice"
):
    """
    sim_list: list of {cluster_id -> {(condA, condB) -> cosine}}
    mice_days: list aligned with sim_list like [("mouse09","sess06"), ...]
    """
    per_mouse_means = {pair: [] for pair in condition_pairs}
    for sim_dict in sim_list:
        for pair in condition_pairs:
            vals = [sim_dict[cl].get(pair, np.nan) for cl in sim_dict]
            per_mouse_means[pair].append(np.nanmean(vals))

    raw_per_mouse = {p: per_mouse_means[p][:] for p in condition_pairs}  # shallow copy

    # Optional per-mouse max normalization across the plotted pairs
    if normalize_per_mouse_max:
        per_mouse_means, per_mouse_max = _normalize_per_mouse_max(per_mouse_means)
        ylabel = "Cosine similarity (per-mouse max normalized)"
    else:
        per_mouse_max = np.full(len(next(iter(raw_per_mouse.values()))), np.nan)
        ylabel = "Cosine similarity"

    # Aggregate for bars
    means = [np.nanmean(per_mouse_means[p]) for p in condition_pairs]
    errors = [sem([v for v in per_mouse_means[p] if not np.isnan(v)]) for p in condition_pairs]

    x = np.arange(len(condition_pairs))
    plt.figure(figsize=(6,4))
    plt.bar(x, means, yerr=errors, capsize=5)
    for i, pair in enumerate(condition_pairs):
        for val in per_mouse_means[pair]:
            if not np.isnan(val):
                plt.plot(i, val, 'o', color='gray', alpha=0.5)
    # connect within-mouse
    n_mice = len(per_mouse_means[condition_pairs[0]])
    for i_mouse in range(n_mice):
        line_vals = []
        ok = True
        for pair in condition_pairs:
            v = per_mouse_means[pair][i_mouse]
            if np.isnan(v):
                ok = False
                break
            line_vals.append(v)
        if ok:
            plt.plot(x, line_vals, 'o--', color='gray', alpha=0.3)

    plt.xticks(x, [_pair_str(p) for p in condition_pairs], rotation=45, ha='right')
    plt.ylabel(ylabel)
    plt.title(title)
    plt.ylim(0, 1)
    plt.tight_layout()
    os.makedirs(output_dir, exist_ok=True)
    plt.savefig(f"{output_dir}/condition_similarity.png")
    plt.savefig(f"{output_dir}/condition_similarity.pdf")
    plt.show()

    # ------- Save per-mouse rows for later comparisons -------
    rows = []
    n_mice = len(per_mouse_means[condition_pairs[0]]) if condition_pairs else 0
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
                "plot_type": "fraction_aggregate"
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
#     conditions = sorted({cond for occ in occ_list for (cond, _) in occ_list.keys()})
#     for cond in conditions:
#         all_frac = []
#         all_comb = []
#
#         for occ in occ_list:
#             vecs = [v for (c, cl), v in occ.items() if c == cond]
#             if not vecs:
#                 continue
#             M = np.vstack(vecs)
#             binary = (M >= per_mouse_thresh).astype(float)
#             maxv = np.max(binary, axis=0)
#             all_frac.append(maxv)
#
#             if cond == "False Alarm":
#                 hit_vecs = [v for (c, cl), v in occ.items() if c == "Hit"]
#                 cr_vecs  = [v for (c, cl), v in occ.items() if c == "Correct Reject"]
#                 if hit_vecs and cr_vecs:
#                     M_hit = np.vstack(hit_vecs)
#                     M_cr  = np.vstack(cr_vecs)
#                     binary_hit = (M_hit >= per_mouse_thresh).astype(float)
#                     binary_cr  = (M_cr  >= per_mouse_thresh).astype(float)
#                     max_hit = np.max(binary_hit, axis=0)
#                     max_cr  = np.max(binary_cr, axis=0)
#                     combined = np.maximum(max_hit, max_cr)
#                     all_comb.append(combined)
#
#         if not all_frac:
#             continue
#
#         min_len = min(f.size for f in all_frac)
#         all_frac = np.vstack([f[:min_len] for f in all_frac])
#
#         mean_frac = np.nanmean(all_frac, axis=0)
#         times = np.arange(min_len) * bin_size
#
#         plt.figure(figsize=(10, 3))
#         plt.plot(times, mean_frac, label=f"{cond}", color="black", linewidth=2)
#
#         if cond == "False Alarm" and all_comb:
#             min_len_comb = min(f.size for f in all_comb)
#             all_comb = np.vstack([f[:min_len_comb] for f in all_comb])
#             mean_comb = np.nanmean(all_comb, axis=0)
#             comb_times = np.arange(min_len_comb) * bin_size
#             plt.plot(comb_times, mean_comb, label="CR+Hit (max)", linestyle="--")
#
#         plt.axvspan(5, 7, color='gray', alpha=0.1, label="Odor")
#         plt.axvspan(1, 5, color='red',  alpha=0.1, label="Opto")
#         plt.title(f"{cond}")
#         plt.xlabel("Time (s)")
#         plt.ylabel("Fraction of mice clusters active")
#         if xlim:
#             plt.xlim(*xlim)
#         plt.tight_layout()
#         plt.legend()
#         os.makedirs(output_dir, exist_ok=True)
#         plt.savefig(f"{output_dir}/{cond}_fraction_per_condition.png")
#         plt.savefig(f"{output_dir}/{cond}_fraction_per_condition.pdf")
#         plt.show()

def plot_windowed_condition_similarity(
    windowed_sim_list,
    condition_pairs,
    output_dir,
    mice_days=None,
    variant="unknown",
    normalize_per_mouse_max=True
):
    """
    windowed_sim_list: list of dict window_name -> cluster -> {(condA,condB)->cos}
    """
    all_windows = list(windowed_sim_list[0].keys())

    for wname in all_windows:
        # Build raw per-mouse values for the pairs we plan to show
        per_mouse_means = {pair: [] for pair in condition_pairs}
        for sim_dict in windowed_sim_list:
            sim_by_cluster = sim_dict[wname]
            for pair in condition_pairs:
                vals = [sim_by_cluster[cl].get(pair, np.nan) for cl in sim_by_cluster]
                per_mouse_means[pair].append(np.nanmean([v for v in vals if not np.isnan(v)]))

        # Filter empty windows
        if not any(np.isfinite(per_mouse_means[p]).any() for p in per_mouse_means):
            print(f"Skipping window '{wname}': no valid data")
            continue

        raw_per_mouse = {p: per_mouse_means[p][:] for p in condition_pairs}

        # Optional per-mouse max normalization across the plotted pairs
        if normalize_per_mouse_max:
            per_mouse_means, per_mouse_max = _normalize_per_mouse_max(per_mouse_means)
            ylabel = "Cosine similarity (per-mouse max normalized)"
        else:
            per_mouse_max = np.full(len(next(iter(raw_per_mouse.values()))), np.nan)
            ylabel = "Cosine similarity"

        # Bars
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

        # connect within-mouse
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

        # ------- Save per-mouse rows for later comparisons -------
        rows = []
        n_mice = len(next(iter(per_mouse_means.values()))) if filtered_pairs else 0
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
                    "plot_type": "fraction_windowed"
                })
        _append_results(
            os.path.join(output_dir, "condition_similarity_results.csv"),
            os.path.join(output_dir, "condition_similarity_results.pkl"),
            rows
        )
# ------------------------------------------------------------------
# Trialwise loaders and plots
# ------------------------------------------------------------------
def _results_root_trialwise(base_root, mouse, day):
    """
    Root folder for trialwise results.
    Example: <DATA_ROOT>\<mouse>\<day>\ML\data\manifold_v4_trialwise
    """
    return os.path.join(base_root, mouse, day, "ML", "data", "manifold_v4_trialwise")
def load_trialwise_results(mice_days, base_root, variant_name):
    """
    Returns (list of dicts for the trialwise variants saved under manifold_v4_trialwise,
             list of their filtered_occ dicts without cluster -1).
    """
    out = []
    occ_list = []
    for mouse, day in mice_days:
        var_dir = os.path.join(_results_root_trialwise(base_root, mouse, day), variant_name)
        if not os.path.isdir(var_dir):
            print(f"Missing trialwise folder: {var_dir}")
            continue

        with open(os.path.join(var_dir, "trial_binary_meta.pkl"), "rb") as f:
            meta = pickle.load(f)

        X_path = os.path.join(var_dir, "trial_binary_X.npy")
        S_path = os.path.join(var_dir, "S_cos.npy")
        X = np.load(X_path) if os.path.isfile(X_path) else None
        S = np.load(S_path) if os.path.isfile(S_path) else None

        with open(os.path.join(var_dir, "cosine_summaries.pkl"), "rb") as f:
            cos_sum = pickle.load(f)

        with open(os.path.join(var_dir, "filtered_occ.pkl"), "rb") as f:
            occ = pickle.load(f)
            occ = {(c, cl): v for (c, cl), v in occ.items() if cl != -1}
            occ_list.append(occ)

        out.append({
            "mouse": mouse,
            "day": day,
            "X": X,
            "S_cos": S,
            "cos_summaries": cos_sum,
            "meta": meta
        })
    return out, occ_list

def plot_condition_similarity_trialwise(
    trialwise_list,
    condition_pairs,
    output_dir,
    title="Trialwise cosine similarity",
    mice_days=None,
    variant="unknown",
    normalize_per_mouse_max=True
):
    """
    Uses per-mouse summaries saved in cosine_summaries.pkl
    """
    per_mouse = {pair: [] for pair in condition_pairs}
    for item in trialwise_list:
        sums = item["cos_summaries"]
        w = sums.get("within", {})
        b = sums.get("between", {})
        for pair in condition_pairs:
            if pair[0] == pair[1]:
                val = w.get(pair[0], np.nan)
            else:
                val = b.get(pair, np.nan)
            per_mouse[pair].append(val)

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
        vals_i, ok = [], True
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
    # plt.ylim(0, 1)
    plt.tight_layout()
    os.makedirs(output_dir, exist_ok=True)
    plt.savefig(f"{output_dir}/condition_similarity_trialwise.png")
    plt.savefig(f"{output_dir}/condition_similarity_trialwise.pdf")
    plt.show()

    # ------- Save per-mouse rows -------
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

# ------------------------------------------------------------------
# Runner
# ------------------------------------------------------------------

# Sessions (mouse, day)
mice_days = [
    ("mouse09","sess06"),
    ("mouse01","sess02"),
    ("mouse05", "sess04"),
    ("mouse14","sess12"),
]
#
base_root = DATA_ROOT
global_output = RESULTS_ROOT + r"\manifold_psycho_v14_not_norm"
os.makedirs(global_output, exist_ok=True)
normalization = False  # whether to normalize each mouse to its maximum across the plotted pairs
# ---------- A) pooled_high_freqs (fraction version, as before) ----------
# variant = "pooled_high_freqs"
# out_dir = os.path.join(global_output, variant)
# os.makedirs(out_dir, exist_ok=True)
#
# occ_list, sim_list = load_variant_results(mice_days, base_root, variant)
# plot_condition_similarity(
#     sim_list,
#     condition_pairs=[("Hit","Correct Reject"),
#                      ("Hit","False Alarm"),
#                      ("Correct Reject","False Alarm"),
#                      ("Hit","Hit"),
#                      ("Correct Reject","Correct Reject"),
#                      ("False Alarm","False Alarm")],
#     output_dir=out_dir
# )
# win_list = load_variant_windowed(mice_days, base_root, variant)
# plot_windowed_condition_similarity(
#     win_list,
#     condition_pairs=[("Correct Reject","Hit"),
#                      ("False Alarm","Hit"),
#                      ("Correct Reject","False Alarm"),
#                      ("Hit","Hit"),
#                      ("Correct Reject","Correct Reject"),
#                      ("False Alarm","False Alarm")],
#     output_dir=out_dir
# )
# plot_fraction_per_condition(
#     occ_list,
#     per_mouse_thresh=0.3,
#     bin_size=0.5,
#     xlim=(0,35),
#     output_dir=out_dir
# )

# ---------- A.1) pooled_high_freqs_trialwise ----------
variant_tw = "pooled_high_freqs_trialwise"
out_dir_tw = os.path.join(global_output, variant_tw)
os.makedirs(out_dir_tw, exist_ok=True)

trialwise_list, occ_vector = load_trialwise_results(mice_days, base_root, variant_tw)
plot_fraction_per_condition(
    occ_vector,
    per_mouse_thresh=0.3,
    bin_size=0.5,
    xlim=(0,35),
    output_dir=out_dir_tw
)

if len(trialwise_list) > 0:
    plot_condition_similarity_trialwise(
        trialwise_list,
        condition_pairs=[("Hit","Correct Reject"),
                         ("Hit","False Alarm"),
                         ("Correct Reject","False Alarm"),
                         ("Hit","Hit"),
                         ("Correct Reject","Correct Reject"),
                         ("False Alarm","False Alarm")],
        output_dir=out_dir_tw,
        title="Mean condition similarity across mice (trialwise)",
        mice_days=mice_days,
        variant=variant_tw,
        normalize_per_mouse_max=normalization
    )
else:
    print(f"No trialwise data for {variant_tw}")

# ---------- B) all_trials_all_freqs (fraction version, as before) ----------
# variant = "all_trials_all_freqs"
# out_dir = os.path.join(global_output, variant)
# os.makedirs(out_dir, exist_ok=True)
#
# occ_list, sim_list = load_variant_results(mice_days, base_root, variant)
# plot_condition_similarity(
#     sim_list,
#     condition_pairs=[("Hit","Correct Reject"),
#                      ("Hit","False Alarm"),
#                      ("Correct Reject","False Alarm"),
#                      ("Hit","Hit"),
#                      ("Correct Reject","Correct Reject"),
#                      ("False Alarm","False Alarm")],
#     output_dir=out_dir,
#     title="Mean condition similarity across mice (all trials, all freqs)",
#     mice_days=mice_days,
#     variant=variant,
#     normalize_per_mouse_max=normalization
# )
# win_list = load_variant_windowed(mice_days, base_root, variant)
# plot_windowed_condition_similarity(
#     win_list,
#     condition_pairs=[("Correct Reject","Hit"),
#                      ("False Alarm","Hit"),
#                      ("Correct Reject","False Alarm"),
#                      ("Hit","Hit"),
#                      ("Correct Reject","Correct Reject"),
#                      ("False Alarm","False Alarm")],
#     output_dir=out_dir,
#     mice_days=mice_days,
#     variant=variant,
#     normalize_per_mouse_max=normalization
# )

# ---------- B.1) all_trials_all_freqs_trialwise ----------
variant_tw = "all_trials_all_freqs_trialwise"
out_dir_tw = os.path.join(global_output, variant_tw)
os.makedirs(out_dir_tw, exist_ok=True)

trialwise_list, occ_vector = load_trialwise_results(mice_days, base_root, variant_tw)
plot_fraction_per_condition(
    occ_vector,
    per_mouse_thresh=0.3,
    bin_size=0.5,
    xlim=(0,35),
    output_dir=out_dir_tw
)
if len(trialwise_list) > 0:
    plot_condition_similarity_trialwise(
        trialwise_list,
        condition_pairs=[("Hit","Correct Reject"),
                         ("Hit","False Alarm"),
                         ("Correct Reject","False Alarm"),
                         ("Hit","Hit"),
                         ("Correct Reject","Correct Reject"),
                         ("False Alarm","False Alarm")],
        output_dir=out_dir_tw,
        title="Mean condition similarity across mice (trialwise)",
        mice_days=mice_days,
        variant=variant_tw,
        normalize_per_mouse_max=normalization
    )
else:
    print(f"No trialwise data for {variant_tw}")

# ---------- C) per-frequency variants ----------
first_mouse, first_day = mice_days[0]
per_freq_tags = list_per_freq_variants(base_root, first_mouse, first_day)

for tag in per_freq_tags:
    # fraction version aggregate
    tag_out = os.path.join(global_output, "per_freq", tag)
    os.makedirs(tag_out, exist_ok=True)

    occ_list, sim_list, win_list = [], [], []
    have_any = False
    for mouse, day in mice_days:
        var_dir = os.path.join(_results_root(base_root, mouse, day), tag)
        if not os.path.isdir(var_dir):
            print(f"Skip {mouse}_{day} for {tag}: not found")
            continue
        have_any = True
        with open(os.path.join(var_dir, "occ_vectors.pkl"), "rb") as f:
            occ = pickle.load(f)
            occ_list.append({(c, cl): v for (c, cl), v in occ.items() if cl != -1})
        with open(os.path.join(var_dir, "sim_dict.pkl"), "rb") as f:
            sim = pickle.load(f)
            sim_list.append({cl: s for cl, s in sim.items() if cl != -1})
        with open(os.path.join(var_dir, "windowed_sim.pkl"), "rb") as f:
            d = pickle.load(f)
            d = {w: {cl: s for cl, s in sim_by_cluster.items() if cl != -1}
                 for w, sim_by_cluster in d.items()}
            win_list.append(d)

    if have_any and len(occ_list) > 0:
        plot_condition_similarity(
            sim_list,
            condition_pairs=[("Hit","Correct Reject"),
                             ("Hit","False Alarm"),
                             ("Correct Reject","False Alarm"),
                             ("Hit","Hit"),
                             ("Correct Reject","Correct Reject"),
                             ("False Alarm","False Alarm")],
            output_dir=tag_out,
            title=f"{tag} cosine similarity",
            mice_days=mice_days,
            variant=tag,
            normalize_per_mouse_max=normalization
        )
        plot_windowed_condition_similarity(
            win_list,
            condition_pairs=[("Correct Reject","Hit"),
                             ("False Alarm","Hit"),
                             ("Correct Reject","False Alarm"),
                             ("Hit","Hit"),
                             ("Correct Reject","Correct Reject"),
                             ("False Alarm","False Alarm")],
            output_dir=tag_out,
            title=f"{tag} windowed cosine similarity",
            mice_days=mice_days,
            variant=tag,
            normalize_per_mouse_max=normalization
        )
        plot_fraction_per_condition(
            occ_list,
            per_mouse_thresh=0.3,
            bin_size=0.5,
            xlim=(0,35),
            output_dir=tag_out
        )
    else:
        print(f"No data to plot for {tag}")

    # trialwise tag, if saved, e.g. per_freq_15p0Hz_trialwise
    # (note: load_trialwise_results returns a (list, occ_list) tuple, so this part fails
    #  when it is reached; the pooled and all-trials results above are saved before it)
    tag_tw = f"{tag}_trialwise"
    tag_tw_out = os.path.join(global_output, "per_freq", tag_tw)
    os.makedirs(tag_tw_out, exist_ok=True)
    tw_list = load_trialwise_results(mice_days, base_root, tag_tw)
    if len(tw_list) > 0:
        plot_condition_similarity_trialwise(
            tw_list,
            condition_pairs=[("Hit","Correct Reject"),
                             ("Hit","False Alarm"),
                             ("Correct Reject","False Alarm"),
                             ("Hit","Hit"),
                             ("Correct Reject","Correct Reject"),
                             ("False Alarm","False Alarm")],
            output_dir=tag_tw_out,
            title=f"{tag} trialwise cosine similarity",
            mice_days=mice_days,
            variant=tag_tw,
            normalize_per_mouse_max=normalization
        )
    else:
        print(f"No trialwise data to plot for {tag_tw}")