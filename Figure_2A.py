import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import f_oneway, ttest_1samp
from scipy.interpolate import Rbf
import mne

# === Load Data ===
base_path = 'C:/shared/sanaz_eeg/raw'
gamma_array = np.load(os.path.join(base_path, 'stacked_gamma_subject_matrices.npy'))  # (subjects, electrodes, stimuli)
alpha_array = np.load(os.path.join(base_path, 'stacked_alpha_subject_matrices.npy'))  # (subjects, electrodes, stimuli)

# === Updated Stimulus Groups ===
comparisons = {
    "Left vs Right": [[1], [2]],
    "Top vs Bottom": [[3], [4]],
    "Octants": [[5], [6], [7], [8], [9], [10], [11], [12]],
    "Quadrants": [[13], [14], [15], [16]],
    "Periphery vs Fovea": [[18], [19]],
    "Blank ≠ 0": [17]  # changed from [17, 0] to just [17]
}

# === Electrode positions (spherical flattening) ===
raw = mne.io.read_raw_brainvision(os.path.join(base_path, 'shahin.visual.vhdr'), preload=True)
raw.drop_channels(raw.ch_names[-4:])
remove_chs = {'TP9', 'TP10', 'Iz', 'T7', 'T8', 'FT9', 'FT10'}
ch_names = raw.ch_names
keep_idx = [i for i, ch in enumerate(ch_names) if ch not in remove_chs]
locs_3d = np.array([raw.info['chs'][i]['loc'][:3] for i in keep_idx])
x, y, z = locs_3d[:, 0], locs_3d[:, 1], locs_3d[:, 2]
r = np.linalg.norm(locs_3d, axis=1)
theta, phi = np.arctan2(y, x), np.arccos(z / r)
x_flat = phi * np.cos(theta)
y_flat = phi * np.sin(theta)
locs_2d = np.stack((x_flat, y_flat), axis=1)
locs_2d /= np.max(np.linalg.norm(locs_2d, axis=1))

grid_extent = 1.4
grid_x, grid_y = np.mgrid[-grid_extent:grid_extent:100j, -grid_extent:grid_extent:100j]
grid_r = np.sqrt(grid_x**2 + grid_y**2)
circle_mask = grid_r <= 1.15

# === Plotting helper (returns image for shared colorbar)
def draw_log_pval_topoplot(p_vals, title, ax):
    log_p = -np.log10(np.clip(p_vals, 1e-10, 1.0))
    rbf = Rbf(locs_2d[:, 0], locs_2d[:, 1], log_p, function='multiquadric', smooth=0.1)
    interp = rbf(grid_x, grid_y)
    interp[~circle_mask] = np.nan

    im = ax.imshow(interp.T, origin='lower',
                   extent=(-grid_extent, grid_extent, -grid_extent, grid_extent),
                   cmap='hot', vmin=0, vmax=5)

    sig_mask = p_vals < 0.05
    ax.scatter(locs_2d[:, 0], locs_2d[:, 1],
               c=np.where(sig_mask, 'white', 'black'),
               s=20, zorder=2)

    circle = plt.Circle((0, 0), 1.12, color='gray', fill=False, linewidth=2)
    ax.add_patch(circle)
    ax.set_title(title, fontsize=10)
    ax.axis('off')
    return im

# === Updated Plot Layout (6 comparisons)
fig, axs = plt.subplots(2, 6, figsize=(24, 6))  # 6 columns for 6 comparisons
images = []

for i, (label, groups) in enumerate(comparisons.items()):
    for row, data_array in enumerate([gamma_array, alpha_array]):
        # === Special case for "Blank ≠ 0"
        if label == "Blank ≠ 0":
            stim_idx = groups[0]
            vals = data_array[:, keep_idx, stim_idx]  # (subjects, electrodes)
            p_vals = np.array([
                ttest_1samp(vals[:, elec], popmean=0, nan_policy='omit')[1]
                for elec in range(vals.shape[1])
            ])
        else:
            group_data = []
            for group in groups:
                idxs = [stim for stim in group if stim < data_array.shape[2]]
                group_vals = data_array[:, keep_idx, :][:, :, idxs]
                group_vals = group_vals.mean(axis=2)
                group_data.append(group_vals)

            # Per-electrode ANOVA
            p_vals = np.array([
                f_oneway(*[group[:, elec] for group in group_data])[1]
                for elec in range(len(keep_idx))
            ])

        row_label = "Gamma" if row == 0 else "Alpha"
        im = draw_log_pval_topoplot(p_vals, f"{label}\n({row_label})", axs[row, i])
        images.append(im)

# === Shared Colorbar for All Plots ===
cbar_ax = fig.add_axes([0.94, 0.15, 0.015, 0.7])
fig.colorbar(images[0], cax=cbar_ax).set_label("−log₁₀(p-value)", fontsize=12)

plt.suptitle("Per-Electrode ANOVA & t-test −log₁₀(p), Gamma (top) vs Alpha (bottom)", fontsize=16)
plt.tight_layout(rect=[0, 0, 0.93, 1])
plt.show()  






import sys
import mne
import picard

print("Python version:", sys.version)
print("MNE-Python version:", mne.__version__)
print("Picard version:", picard.__version__)







