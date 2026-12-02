"""
Modified copy of visualize_datasets.py from the NeurTSMA library by Itay Talpir
(https://github.com/drprfitay/NeurTSMA, first commit 2024-05-05).

Changes from the library version, used by NeurTSMA.py / NeurTSMA_psycho.py:
  - visualize_dataset has an optional file_name argument; if given, the figure is saved there
  - the legend handles are built (the legend itself is commented out)
  - small layout clean-ups (same plot)
Everything else (including the imported internal module) is the library code; the library
folder must be on the Python path.
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
import itertools
import internal


color_map = {-1:"#5E4FA2",1:"#48A0B2",\
              2:"#A1D9A4",3:"#EDF7A3",\
              4:"#FEE899",5:"#FBA45C",\
              6:"#E25249",7:"#9E0142"}


dim_map = {2:[1,2],
           3:[1,3],
           4:[3,2],
           5:[5,2],
           6:[5,3],
           7:[7,3],
           8:[7,4],
           9:[9,4],
           10:[6,5]}


def _get_color_variable(variable, color_map):
    if not all([type(x) is int for x  in color_map.keys()]):
        internal._raise_error("Color map dictionary keys must be integers")
    
    keys = np.array([x for x in color_map.keys()])    
    keys = keys - np.min(keys)
    
    corrected_var = variable - min(variable)
    corrected_var = np.array(corrected_var)
    
    final_color_map = np.repeat("#606060", np.max(keys) + 1)
    values = np.array([color_map[x] for x in color_map.keys()])
    
    final_color_map[keys] = values
    
    return(final_color_map[corrected_var])
def visualize_dataset(mat, variable=None, color_map=None, file_name=None):
    if variable is not None and color_map is not None:
        color = _get_color_variable(variable, color_map)
    else:
        color = "#606060"

    dim = mat.shape[0]
    num_rows, num_cols = dim_map[dim]

    all_planes = list(itertools.combinations(range(dim), 2))

    fig, axs = plt.subplots(num_rows, num_cols, figsize=(12, 15))

    plane_counter = 0
    for i in range(num_rows):
        for j in range(num_cols):
            dim1, dim2 = all_planes[plane_counter]
            plane_counter += 1

            ax = axs[i, j]
            # clean up spines and ticks
            for spine in ('top','right','bottom','left'):
                ax.spines[spine].set_visible(False)
            ax.get_xaxis().set_ticks([])
            ax.get_yaxis().set_ticks([])

            ax.scatter(mat[dim1, :],
                       mat[dim2, :],
                       alpha=.35,
                       color=color)
            ax.set_xlabel(f'Dim {dim1}')
            ax.set_ylabel(f'Dim {dim2}')

    # ---- legend handles (the legend is not drawn) ----
    if variable is not None and color_map is not None:
        handles = [
            Patch(color=col, label=str(cat))
            for cat, col in color_map.items()
        ]
        # placing the legend in the upper right corner of the figure
        # fig.legend(handles=handles,
        #            loc='upper right',
        #            title='Category')
    # ------------------------

    plt.tight_layout()
    if file_name is not None:
        plt.savefig(file_name, dpi=300)
    plt.show()
#ToDo: clean this up
#def _plot_dataset():
#    colnames = [str(x) for x in range(0,6)] + ["color"]
#    fdf = pd.DataFrame(np.transpose(np.vstack([mat, [int(l) for l in final_labels]])), columns=colnames)
#    sns.pairplot(fdf, hue="color", palette=color_map)