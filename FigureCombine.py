import os
from PIL import Image
import matplotlib.pyplot as plt

# Define the root folder
root_folder = 'inference_results/plot_results'

# Define the cell types and force types
cell_types = ['HT1080', 'MCF10A', 'MDA-MB-231']
force_types = [
    'g(r)r+h(r)dv',
    'g(r)r+h(r,dv)dv',
    'g(dx,dv)',
    'g(dx,vi-vj,vi+vj)',
    'g(dx,vij,vi)',
    'g(dx,vj,vi)'
]

# Define the N ranges
n_ranges = {
    'short_range': list(range(2, 10)),
    'long_range': list(range(2, 18, 2))
}

# Mapping force types to LaTeX notation
def force_type_to_latex(force_type):
    if force_type == "g(r)r+h(r)dv":
        return r"$g(|\Delta r|) \Delta r + h(|\Delta r|)\Delta v$"
    elif force_type == "g(r)r+h(r,dv)dv":
        return r"$g(\Delta r) \Delta r + h(\Delta r, |\Delta v|)\Delta v$"
    elif force_type == "g(dx,dv)":
        return r"$g(\Delta x, \Delta v)$"
    elif force_type == "g(dx,vi-vj,vi+vj)":
        return r"$g(\Delta x, v_{i} - v_{j}) + h(\Delta x, v_{i} + v_{j})$"
    elif force_type == "g(dx,vij,vi)":
        return r"$g(\Delta x, \Delta v_{ij}, v_{i})$"
    elif force_type == "g(dx,vj,vi)":
        return r"$g(\Delta x, v_{j}, v_{i})$"
    else:
        return force_type

# Iterate over each cell type
for cell_type in cell_types:
    fig, axes = plt.subplots(len(force_types), len(n_ranges['long_range']), figsize=(30, 20))  # Increased figure width

    # Iterate over each force type
    for i, force_type in enumerate(force_types):
        force_folder = os.path.join(root_folder, cell_type, 'order_1', force_type)
        
        # Determine if it's a long or short range N based on existing files
        files = os.listdir(force_folder)
        if any(f'evaluation_N_17.png' in f for f in files):
            n_values = n_ranges['long_range']
        else:
            n_values = n_ranges['short_range']

        # Load the images for each N value
        for j, n in enumerate(n_values):
            img_path = os.path.join(force_folder, f'evaluation_N_{n}.png')
            if os.path.exists(img_path):
                img = Image.open(img_path)
                if n == 2:
                    # Reserve more space for N=2
                    axes[i, j].set_position([axes[i, j].get_position().x0, axes[i, j].get_position().y0,
                                             axes[i, j].get_position().width * 1.5, axes[i, j].get_position().height])
                axes[i, j].imshow(img)
                axes[i, j].axis('off')

        # Manual placement of y-axis labels
        latex_force = force_type_to_latex(force_type)
        fig.text(0.1, 1.15*axes[i, 0].get_position().y0 + -0.5*axes[i, 0].get_position().height / 2, latex_force,
                 fontsize=24, ha='center', va='center', rotation=0, color="white")

    # Remove x-axis labels
    for ax in axes[-1, :]:
        ax.set_xlabel('')

    plt.suptitle(f'Combined Images for {cell_type}')
    plt.subplots_adjust(left=0.2, right=0.95, top=0.95, bottom=0.05)  # Adjusted to ensure space for labels
    
    # Save with higher resolution
    plt.savefig(f'combined_images_{cell_type}.png', dpi=300)
    plt.close()
