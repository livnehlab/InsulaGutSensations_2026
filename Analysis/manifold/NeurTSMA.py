"""
Detection day: neural population manifold of one session, with the NeurTSMA library
(Itay Talpir, https://github.com/drprfitay/NeurTSMA). The wrapper functions below are taken
from the library's NeurTSMA.py; visualize_datasets.py in this folder is a modified copy of the
library file (it adds the file_name argument used here). The library folder (internal.py,
reduce_internal.py) must be on the Python path.

The dF/F of the session (saved once as a NeurTSMA dataset) is binned (7 frames per bin), filtered,
z-scored and reduced with two Laplacian eigenmap steps to 6 dimensions, and the reduced points are
clustered with k-means (7 clusters). Inputs from the manifold prep script, in
<DATA_ROOT>/<mouse>/<session>/ML/data/manifold: trial_starts_binned.npy, opto_reward_binned.npy.

Outputs (same folder): manifold plots (lem_final.pdf, lem_final_clustered.pdf,
opto_reward_transitions.pdf), trial_slices.pkl (the cluster label of every bin, one array per
trial; read by cluster_similarity.py) and the per-trial cluster heat maps (cluster_transitions*.pdf).
"""
import pickle
from os.path import join
import internal
import numpy as np
import numpy as np
import matplotlib.pyplot as plt
from visualize_datasets import visualize_dataset
from matplotlib.colors import ListedColormap, BoundaryNorm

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
day = "sess11"
data_name = mouse + "_" + day  # name of this session's dataset in the NeurTSMA environment
data_dir = DATA_ROOT + r'\{}\{}\ML\data\dff_running_4.5min.pkl'.format(mouse, day)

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



color_map = {-1:"#5E4FA2",1:"#9E0142",\
              2:"#EDF7A3",3:"#FBA45C",\
              4:"#E25249",5:"#A1D9A4",\
              6:"#48A0B2",7:"#FEE899"}


# color_map = {-1:"#5E4FA2",1:"#A1D9A4",\
#               2:"#48A0B2",3:"#9E0142",\
#               4:"#FEE899",5:"#FBA45C",\
#               6:"#EDF7A3",7:"#E25249"}


visualize_dataset(reduced_dataset,
                  file_name=DATA_ROOT + r"\{}\{}\ML\data\manifold\lem_final.pdf".format(mouse, day))
    
visualize_dataset(reduced_dataset,
                  variable=cluster_map, #['cluster_labels']
                  color_map=color_map,
                  file_name=DATA_ROOT + r"\{}\{}\ML\data\manifold\lem_final_clustered.pdf".format(mouse, day))


# -----------------------------------------
# Additional figure: color by opto vs reward
# -----------------------------------------

# binned event indicator saved by the manifold prep script (1=opto, 2=reward, 0=neither)
event_labels = np.load(join(base_environment,
                            DATA_ROOT + r"\{}\{}\ML\data\manifold\opto_reward_binned.npy".format(mouse, day)))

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

# pick colors
event_color_map = {
    0: "#CCCCCC",   # neither gray
    1: "#D0021B",  # opto - red
    2: "#4A90E2",   # reward - blue
}


visualize_dataset(reduced_dataset,
                  variable=event_labels,
                  color_map=event_color_map,
                  file_name= DATA_ROOT + r"\{}\{}\ML\data\manifold\opto_reward_transitions.pdf".format(mouse, day))

# 1. load binned trial starts (1 = start of trial)
xlim = 35
# color_map = {
#     -1: "#5E4FA2",
#      1: "#48A0B2",
#      2: "#A1D9A4",
#      3: "#EDF7A3",
#      4: "#FEE899",
#      5: "#FBA45C",
#      6: "#E25249",
#      7: "#9E0142",
# }
# color_map = {-1:"#5E4FA2",1:"#48A0B2",\
#               2:"#A1D9A4",3:"#FEE899",\
#               4:"#EDF7A3",5:"#FBA45C",\
#               6:"#9E0142",7:"#E25249"}

trial_starts = np.load(join(base_environment,
                            DATA_ROOT + r"\{}\{}\ML\data\manifold\trial_starts_binned.npy".format(mouse, day)))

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
               DATA_ROOT + r"\{}\{}\ML\data\manifold\trial_slices.pkl".format(mouse, day)), 'wb') as f:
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
                 DATA_ROOT + r"\{}\{}\ML\data\manifold\cluster_transitions.pdf".format(mouse, day)))
plt.show()

# load the responses array
responses        = np.load(join(base_environment,
                            DATA_ROOT + r"\{}\{}\ML\data\responses.npy".format(mouse, day)))
correct_reject   = np.where(responses == 4)[0]
false_alarm      = np.where(responses == 5)[0]
hit              = np.where(responses == 3)[0]
miss             = np.where(responses == 2)[0]

# for the reversal task, the labels are:
# correct_reject = np.where(responses == 2)[0]
# false_alarm = np.where(responses == 3)[0]
# hit = np.where(responses == 5)[0]
# miss = np.where(responses == 4)[0]
# map each label to the trial rows in masked_mat
categories = {
    'Hit':             hit,
    'Miss':            miss,
    'Correct Reject':  correct_reject,
    'False Alarm':     false_alarm,
}

for name, inds in categories.items():
    if inds.size == 0:
        continue

    # slice out only those trials
    data = masked_mat[inds, :]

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
                     DATA_ROOT + r"\{}\{}\ML\data\manifold\cluster_transitions_{}.pdf".format(mouse, day, name)))
    plt.show()

# NeurTSMA library examples (not used):
# ##### Example 2:
# TSNE_processing = [{'opcode': internal.REDUCE,
#                     'params':  {'method':'tsne', 'ndim':3, 'perplexity':50, 'n_iter':800},
#                     'alias':"tsne_example"}]
#
# reduced_tsnse = process_dataset("mouse35_sess20",
#                                 alias="high_dim_clean",
#                                 op_list=TSNE_processing)
#
#
#
# ##### Example 3:
# MDS_processing = [{'opcode': internal.REDUCE,
#                     'params':  {'method':'mds', 'ndim':6},
#                     'alias':"mds_example"}]
#
# reduced_mds = process_dataset("mouse35_sess20",
#                               alias="high_dim_clean",
#                               op_list=MDS_processing)
#
#
#
# ##### Example 4:
# isomap_pca_processing = [{'opcode': internal.BIN,    'params':  bin_params},\
#                          {'opcode': internal.FILTER, 'params':  filter_params},\
#                          {'opcode': internal.SCALE,  'params':  scale_params},\
#                          {'opcode': internal.REDUCE, 'params':  {'method':'pca', 'ndim':100}, 'alias':"pca_100"},\
#                          {'opcode': internal.REDUCE, 'params':  {'method':'isomap', 'ndim':6, 'n_neighbors':70}, 'alias':"isomap_example"}]
#
# reduced_iso_pca = process_dataset("mouse35_sess20",
#                                   op_list=isomap_pca_processing)
#
# clustered_iso = cluster_dataset("mouse35_sess20", alias="isomap_example", number_of_clusters=7, pointcloud_size=.58)
#


#
#
#
