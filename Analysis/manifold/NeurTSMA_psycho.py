"""
Psychophysics: neural population manifold of one session, with the NeurTSMA library
(Itay Talpir, https://github.com/drprfitay/NeurTSMA). Same processing as NeurTSMA.py (the
wrapper functions are taken from the library's NeurTSMA.py; visualize_datasets.py in this folder
is a modified copy of the library file). The library folder must be on the Python path.

Inputs from the psychophysics manifold prep script, in
<DATA_ROOT>/<mouse>/<session>/ML/data/manifold_v2 (priming trials already removed):
responses.pkl, conditions_played.pkl, trial_starts_binned.npy, opto_reward_binned.npy
(event code = 2 x stimulation frequency in Hz, 100 = reward).

Outputs (same folder): manifold plots, trial_slices.pkl (the cluster label of every bin, one
array per trial) and the per-trial cluster heat maps, per category and, for CR and FA, sorted by
frequency.
"""
import pickle
from os.path import join
import internal
import numpy as np
import numpy as np
import matplotlib.pyplot as plt
from visualize_datasets import visualize_dataset
from matplotlib.colors import ListedColormap, BoundaryNorm
import matplotlib
matplotlib.rcParams['pdf.fonttype'] = 42
plt.rcParams["font.family"] = "Arial"

# ---------------------------------------------------------------------------
# Data locations (set these before running)
# ---------------------------------------------------------------------------
NEURTSMA_ROOT = r'path\to\NeurTSMA_environment'  # NeurTSMA working folder (holds the saved datasets)
DATA_ROOT     = r'path\to\2p_data'  # folder with the imaging sessions (<mouse>/<session>/ML/...); must be an absolute path


def initialize_environment(working_directory):
    """
    Initializes the environment if not already initialized.

    Parameters:
    - working_directory (str): The directory to set as the working directory.

    Returns:
    None
    """
    internal._initialize_environment(working_directory)
    

def create_dataset(matrix=None, dataset_name=None):
    """
    Creates a dataset.
    
    Parameters:
    - matrix (numpy.ndarray): The data matrix for the dataset.
    - dataset_name (str): The name of the dataset.
    
    Returns:
    Created dataset
    """

    return(internal._create_dataset(matrix, dataset_name))



def process_dataset(dataset_name=None, alias=None, prefix=None, op_list=list()):
    """
    Processes a dataset.
    
    Parameters:
    - dataset_name (str): The name of the dataset.
    - alias (str, optional): An alias for the dataset.
    - prefix (str, optional): A prefix for the dataset.
    - op_list (list): A list of operations to perform.
    
    Returns:
    Processed dataset
    """

    return(internal._process_dataset(dataset_name=dataset_name,
                                     alias=alias,
                                     prefix=prefix,
                                     op_list=op_list))


def get_dataset(dataset_name=None, alias=None, prefix=None):
    """
    Fetches a dataset. If alias and prefix are not set, fetches
    originally saved dataset

    Parameters:
    - dataset_name (str): The name of the dataset .
    - alias (str, optional): An alias for the dataset.
    - prefix (str, optional): A prefix for the dataset.

    Returns:
    Fetched dataset
    """
    
    return(internal._get_dataset(dataset_name=dataset_name,
                                 alias=alias,
                                 prefix=prefix))


def estimate_dimensionality(matrix=None, dataset_name=None, alias=None, prefix=None,
							exclusion_fraction_dimensionality_estimation=0.04):
    """
    Estimates the dimensionality of a dataset. If dataset_name is not set, estimates
    dimensionality over `matrix`

    Parameters:
    - matrix (numpy.ndarray, optional): The data matrix for the dataset.
    - dataset_name (str, optional): The name of the dataset.
    - alias (str, optional): An alias for the dataset.
    - prefix (str, optional): A prefix for the dataset.
    - exclusion_fraction_dimensionality_estimation (float, optional): Fraction of datapoints to exclude.

    Returns:
    float: Estimated dimensionality of the dataset.
    """    
    
    if matrix is None:
        matrix = get_dataset(dataset_name=dataset_name,
                             alias=alias,
                             prefix=prefix)

    return(internal._get_intrinsic_dimension(matrix,
                                             percentile=(1-exclusion_fraction_dimensionality_estimation)))
    

def cluster_dataset(dataset_name=None, 
                    alias=None, 
                    prefix=None,
                    number_of_clusters=None,
                    pointcloud_size=None,
                    timepoints_to_include=None,
                    kmeans_reps=500):
    """
    Clusters a dataset. If `pointcloud_size` is set ignores `timepoints_to_include`

    Parameters:
    - dataset_name (str): The name of the dataset.
    - alias (str, optional): An alias for the dataset.
    - prefix (str, optional): A prefix for the dataset.
    - number_of_clusters (int, optional): The number of clusters to form.
    - pointcloud_size (float, optional): Fraction of datapoints to use for clustering, between [0,1].
    - timepoints_to_include (int, optional): Number of timepoints to include in clustering.
    - kmeans_reps (int, optional): Number of repetitions for k-means.

    Returns:
    Clustered dataset labels
    """
    
    # pointcloud_size (if given) sets timepoints_to_include
    if pointcloud_size is not None and pointcloud_size >= 0 and pointcloud_size <= 1:
        matrix = get_dataset(dataset_name=dataset_name, alias=alias, prefix=prefix)
        timepoints_to_include = int(np.floor(matrix.shape[1] * (1-pointcloud_size)))
        
    
    return(internal._stochastic_kmeans_clustering(dataset_name=dataset_name,
                                                  alias=alias,
                                                  prefix=prefix,
                                                  number_of_clusters=number_of_clusters,
                                                  timepoints_to_include=timepoints_to_include,
                                                  stochastic_kmeans_reps=kmeans_reps))


def get_cluster_map(dataset_name=None, 
                    alias=None,
                    prefix=None,
                    max_cluster_number=20, 
                    min_num_of_frames=500,
                    timepoint_bins=40,
                    map_reps=20,
                    kmeans_reps=500):
    """
    Builds a cluster map unless already exists.

    Parameters:
    - dataset_name (str): The name of the dataset.
    - alias (str, optional): An alias for the dataset.
    - prefix (str, optional): A prefix for the dataset.
    - max_cluster_number (int, optional): Maximum number of clusters.
    - min_num_of_frames (int, optional): Minimum number of frames per cluster.
    - timepoint_bins (int, optional): Number of timepoint bins.
    - map_reps (int, optional): Number of repetitions for cluster mapping.
    - kmeans_reps (int, optional): Number of repetitions for k-means.

    Returns:
    A dictionary containing optimal number of clusters, excluded datapoints, clusters heatmap
    and labels for clustering under optimal configuration.
    """
    
    return(internal._process_cluster_map(dataset_name=dataset_name,
                                         alias=alias,
                                         prefix=prefix,
                                         max_cluster_number=max_cluster_number,
                                         min_num_of_frames=min_num_of_frames,
                                         timepoint_bins=timepoint_bins,
                                         nreps=map_reps,
                                         stochastic_kmeans_reps=kmeans_reps))



# Not implemented (kept from the NeurTSMA template)
# def calculate_mutual_information_with_clustered_dataset(matrix=None, dataset_name=None,
#                                                          preset_name=None, clustered_labels=None,
#                                                          variable_labels=None):
#     """
#     Calculates mutual information with a clustered dataset.

#     Parameters:
#     - matrix (numpy.ndarray, optional): The data matrix for the dataset.
#     - dataset_name (str, optional): The name of the dataset.
#     - preset_name (str, optional): The name of the preset to use.
#     - clustered_labels (numpy.ndarray, optional): The labels obtained from clustering.
#     - variable_labels (list, optional): The labels for variables.

#     Returns:
#     None
#     """

#     pass


# ---------------------------------------------------------------------------
# Session (run once per session)
# ---------------------------------------------------------------------------
base_environment = NEURTSMA_ROOT
initialize_environment(base_environment)
mouse = "mouse14"
day = "sess12"
data_name = mouse + "_" + day  # name of this session's dataset in the NeurTSMA environment
data_dir = DATA_ROOT + r'\{}\{}\ML\data\dff_running_4.5min.pkl'.format(mouse, day)
# ---- load responses (priming trials removed by the prep script) ----
with open(join(base_environment, DATA_ROOT + rf"\{mouse}\{day}\ML\data\manifold_v2\responses.pkl"), 'rb') as f:
    responses = pickle.load(f)
with open(join(base_environment, DATA_ROOT + rf"\{mouse}\{day}\ML\data\manifold_v2\conditions_played.pkl"), 'rb') as f:
    conditions_played = pickle.load(f)
with open(data_dir, 'rb') as f:
    data = pickle.load(f)
# The session's NeurTSMA dataset was created once with the line below (now commented out),
# so `data` is not used further.
# create_dataset(data, dataset_name=data_name)

# est_dim_1 = estimate_dimensionality(dataset_name="mouse34_sess18", alias="high_dim_clean")

# Processing: bin (7 frames per bin), keep neurons with |mean| <= 0.5, z-score, then two
# Laplacian eigenmap (LEM) reductions (20, then 6 dimensions)
bin_params = {'bin_size':7}
scale_params = {'scale':"Zscore"} #Zscore
filter_params = {'threshold':.5} #.5
lem_iter_1_params = {'method': "lem", 'ndim': 20, 'knn':.075} # .075
lem_iter_2_params = {'method': "lem", 'ndim': 6, 'knn':.025} #.025

dataset_processing = [{'opcode': internal.BIN,    'params':  bin_params},\
                      {'opcode': internal.FILTER, 'params':  filter_params},\
                      {'opcode': internal.SCALE,  'params':  scale_params,      'alias':"high_dim_clean"},\
                      {'opcode': internal.REDUCE, 'params':  lem_iter_1_params, 'alias':"lem_1"},\
                      {'opcode': internal.REDUCE, 'params':  lem_iter_2_params, 'alias':"lem_final"}]
    
    
process_dataset(data_name, op_list=dataset_processing)
# lem_1 = get_dataset("mouse34_sess19", alias="lem_1")
# est_dim = estimate_dimensionality(matrix=lem_1)
reduced_dataset = get_dataset(data_name, alias="lem_final")
# get_cluster_map builds the cluster map (saved in the NeurTSMA environment); the cluster
# labels used below come from cluster_dataset with 7 clusters
cluster_map = get_cluster_map(dataset_name=data_name, alias="lem_final")
#
cluster_map = cluster_dataset(dataset_name=data_name, alias="lem_final", number_of_clusters=7, pointcloud_size=.4)



color_map = {-1:"#5E4FA2",1:"#48A0B2",\
              2:"#E25249",3:"#EDF7A3",\
              4:"#9E0142",5:"#FBA45C",\
              6:"#A1D9A4",7:"#FEE899"}


visualize_dataset(reduced_dataset,
                  file_name=DATA_ROOT + r"\{}\{}\ML\data\manifold_v2\lem_final.pdf".format(mouse, day))
    
visualize_dataset(reduced_dataset,
                  variable=cluster_map, #['cluster_labels']
                  color_map=color_map,
                  file_name=DATA_ROOT + r"\{}\{}\ML\data\manifold_v2\lem_final_clustered.pdf".format(mouse, day))


# -----------------------------------------
# Additional figure: color by opto vs reward
# -----------------------------------------

# binned event indicator saved by the manifold prep script (1=opto, 2=reward, 0=neither)
event_labels = np.load(join(base_environment,
                            DATA_ROOT + r"\{}\{}\ML\data\manifold_v2\opto_reward_binned.npy".format(mouse, day)))

# (join keeps only the second path when it is absolute)
# get number of points in the embedding
# reduced_dataset is shape (ndim, n_pts)
_, n_pts = reduced_dataset.shape

# if event_labels is too long, truncate; if too short, pad with zeros
if event_labels.size > n_pts:
    event_labels = event_labels[:n_pts]
elif event_labels.size < n_pts:
    event_labels = np.pad(event_labels,
                          (0, n_pts - event_labels.size),
                          mode='constant',
                          constant_values=0)

# pick colors: key = 2 x stimulation frequency (Hz), 100 = reward
event_color_map = {
        0: "#CCCCCC",  # no stimulation
        1: "#f3e4e4",  # 0.5 Hz (light to dark red with frequency)
        2: "#e7caca",  # 1 Hz
        6: "#daafaf",  # 3 Hz
        10: "#ce9595",  # 5 Hz
        15: "#c27a7a",  # 7.5 Hz
        20: "#b25959",  # 10 Hz
        30: "#D0021B",  # 15 Hz
        100: "#4A90E2",  # reward blue
    }

visualize_dataset(reduced_dataset,
                  variable=event_labels,
                  color_map=event_color_map,
                  file_name= DATA_ROOT + r"\{}\{}\ML\data\manifold_v2\opto_reward_transitions.pdf".format(mouse, day))

# 1. load binned trial starts (1 = start of trial)
xlim = 35


trial_starts = np.load(join(base_environment,
                            DATA_ROOT + r"\{}\{}\ML\data\manifold_v2\trial_starts_binned.npy".format(mouse, day)))

cluster_labels = cluster_map  # ['cluster_labels']; length = total number of bins

# 2. find each trial's start-bin indices
starts = np.where(trial_starts == 1)[0]
if len(starts) == 0:
    raise ValueError("No trial starts found in trial_starts_binned.npy")

# 3. slice out each trial's sequence of cluster labels
trial_slices = []
for i, s in enumerate(starts):
    end = starts[i+1] if i+1 < len(starts) else len(cluster_labels)
    trial_slices.append(cluster_labels[s:end])

# save the trial_slices for later use
with open(join(base_environment,
               DATA_ROOT + r"\{}\{}\ML\data\manifold_v2\trial_slices.pkl".format(mouse, day)), 'wb') as f:
    pickle.dump(trial_slices, f)

# 4. pad all to the same max length with NaN
max_len = max(len(ts) for ts in trial_slices)
mat     = np.full((len(trial_slices), max_len), np.nan)
for i, ts in enumerate(trial_slices):
    mat[i, :len(ts)] = ts

# 5. build a discrete colormap + norm from the color_map keys
keys_sorted = sorted(color_map.keys())
cmap   = ListedColormap([color_map[k] for k in keys_sorted])
bounds = [k - 0.5 for k in keys_sorted] + [keys_sorted[-1] + 0.5]
norm   = BoundaryNorm(bounds, cmap.N)

# 6. mask the NaNs so they appear blank
masked_mat = np.ma.masked_invalid(mat)

# 7. plot
fig, ax = plt.subplots(figsize=(8,6))
im = ax.imshow(masked_mat,
               aspect='auto',
               interpolation='nearest',
               cmap=cmap,
               norm=norm)

# 8. colorbar with the cluster labels
cbar = fig.colorbar(im, ax=ax, boundaries=bounds, ticks=keys_sorted)
cbar.set_label('Cluster label')
cbar.set_ticklabels(keys_sorted)

ax.set_xlim(0, xlim)
ax.set_xlabel('Bin within trial')
ax.set_ylabel('Trial number')
ax.set_title('Cluster transitions per trial')
plt.tight_layout()
plt.savefig(join(base_environment,
                 DATA_ROOT + r"\{}\{}\ML\data\manifold_v2\cluster_transitions.pdf".format(mouse, day)))
plt.show()

# trial categories and frequencies (0 Hz trials get NaN)
frequency_map = {6: np.nan, 7: 15, 8: 10, 9: 7.5, 10: 5, 11: 3, 12: 1, 13: 0.5}
trial_frequencies = np.array([frequency_map[c] for c in conditions_played])
correct_reject = np.where(responses == 4)[0]
false_alarm    = np.where(responses == 5)[0]
hit            = np.where(responses == 3)[0]
miss           = np.where(responses == 2)[0]

categories = {
    'Hit':             hit,
    'Miss':            miss,
    'Correct Reject':  correct_reject,
    'False Alarm':     false_alarm,
}

# whole-dataset heatmaps (trial indices beyond the last trial slice are skipped) ----
n_rows = masked_mat.shape[0]
print("responses length:", responses.shape[0])
print("masked_mat rows:", masked_mat.shape[0])
for name, inds in categories.items():
    # keep only valid row-indices
    valid_inds = inds[inds < n_rows]
    if valid_inds.size == 0:
        continue

    data = masked_mat[valid_inds, :]

    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(
        data,
        aspect='auto',
        interpolation='nearest',
        cmap=cmap,
        norm=norm
    )
    cbar = fig.colorbar(
        im,
        ax=ax,
        boundaries=bounds,
        ticks=keys_sorted
    )
    cbar.set_label('Cluster label')

    ax.set_title(f'Cluster transitions - {name}')
    ax.set_xlim(0, xlim)
    ax.set_xlabel('Bin within trial')
    ax.set_ylabel('Trial index in category')
    plt.tight_layout()
    plt.savefig(join(base_environment,
                     DATA_ROOT + r"\{}\{}\ML\data\manifold_v2\cluster_transitions_{}.pdf".format(mouse, day, name)))
    plt.show()

# ---- per-frequency heatmaps for Correct Reject and False Alarm ----
freq_values = sorted(set(trial_frequencies))

# unique, finite frequency values (drops NaN; this replaces the line above)
freq_values = sorted(set(x for x in trial_frequencies if not np.isnan(x)))

# Create frequency color map for the side indicator
freq_colors = plt.cm.viridis(np.linspace(0, 1, len(freq_values)))
freq_color_map = dict(zip(freq_values, freq_colors))

for name in ['Correct Reject', 'False Alarm']:
    raw_inds = categories[name]          # same length as responses
    
    # Collect all trials for this category across all frequencies
    all_trials_data = []
    all_trials_freqs = []
    
    for f in freq_values:
        freq_trials = np.where(trial_frequencies == f)[0]   # indices still match raw_inds
        inds = np.intersect1d(raw_inds, freq_trials)

        # filter out any out-of-bounds
        inds = inds[inds < n_rows]
        if inds.size == 0:
            continue

        data = masked_mat[inds, :]
        
        # Store data and corresponding frequencies
        for i in range(data.shape[0]):
            all_trials_data.append(data[i, :])
            all_trials_freqs.append(f)
    
    if not all_trials_data:
        continue
    
    # Convert to numpy array and sort by frequency
    all_trials_data = np.array(all_trials_data)
    all_trials_freqs = np.array(all_trials_freqs)
    
    # Sort by frequency (low to high)
    sort_indices = np.argsort(all_trials_freqs)
    sorted_data = all_trials_data[sort_indices]
    sorted_freqs = all_trials_freqs[sort_indices]
    
    # Create the main plot

    fig, ax_main = plt.subplots(figsize=(10, 6))

    # Plot the main heatmap
    im = ax_main.imshow(
        sorted_data,
        aspect='auto',
        interpolation='nearest',
        cmap=cmap,
        norm=norm
    )

    # Add frequency transition markers on y-axis
    unique_freqs = np.unique(sorted_freqs)

    # Find transition points between frequencies
    current_pos = 0
    freq_labels = []

    for freq in unique_freqs:
        freq_indices = np.where(sorted_freqs == freq)[0]
        if len(freq_indices) > 0:
            # Mark the start of each frequency group (except the first one)
            if current_pos > 0:
                # Add a horizontal line to mark the transition
                ax_main.axhline(y=current_pos - 0.5, color='white', linewidth=2, alpha=0.8)
            
            # Add frequency label at the middle of the group
            middle_pos = current_pos + len(freq_indices) / 2 - 0.5
            freq_labels.append((middle_pos, f'{freq}Hz'))
            current_pos += len(freq_indices)

    # Add frequency labels to the right y-axis
    ax2 = ax_main.twinx()
    ax2.set_ylim(ax_main.get_ylim())
    ax2.set_yticks([pos for pos, label in freq_labels])
    ax2.set_yticklabels([label for pos, label in freq_labels])
    ax2.set_ylabel('Frequency')

    # Add colorbar for cluster labels - positioned to avoid overlap
    cbar = fig.colorbar(im, ax=ax_main, boundaries=bounds, ticks=keys_sorted, 
                        shrink=0.8, pad=0.15)
    cbar.set_label('Cluster label')
    # Add frequency transition markers on y-axis
    # (same as the block above: the lines and the right-axis labels are drawn a second time)
    unique_freqs = np.unique(sorted_freqs)
    
    # Find transition points between frequencies
    current_pos = 0
    freq_labels = []
    
    for freq in unique_freqs:
        freq_indices = np.where(sorted_freqs == freq)[0]
        if len(freq_indices) > 0:
            # Mark the start of each frequency group (except the first one)
            if current_pos > 0:
                # Add a horizontal line to mark the transition
                ax_main.axhline(y=current_pos - 0.5, color='white', linewidth=2, alpha=0.8)
            
            # Add frequency label at the middle of the group
            middle_pos = current_pos + len(freq_indices) / 2 - 0.5
            freq_labels.append((middle_pos, f'{freq}Hz'))
            current_pos += len(freq_indices)
    
    # Add frequency labels to the right y-axis
    ax2 = ax_main.twinx()
    ax2.set_ylim(ax_main.get_ylim())
    ax2.set_yticks([pos for pos, label in freq_labels])
    ax2.set_yticklabels([label for pos, label in freq_labels])
    ax2.set_ylabel('Frequency')
    
    # Set up the main plot
    ax_main.set_title(f'Cluster transitions - {name} (sorted by frequency)')
    ax_main.set_xlim(0, xlim)
    ax_main.set_xlabel('Bin within trial')
    ax_main.set_ylabel('Trial index (sorted by frequency)')
    
    plt.tight_layout()
    plt.savefig(join(
        base_environment,
        DATA_ROOT + rf"\{mouse}\{day}\ML\data\manifold_v2\cluster_transitions_{name.replace(' ','')}_all_freqs_sorted.pdf"
    ))
    plt.show()