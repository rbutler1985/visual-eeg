import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import rotate
from scipy.interpolate import Rbf
import mne
import math

# === Setup ===
res = 512
x = np.linspace(-1, 1, res)
y = np.linspace(-1, 1, res)
xx, yy = np.meshgrid(x, y)
rr = np.sqrt(xx**2 + yy**2)
theta = (np.arctan2(yy, xx) + 2 * np.pi) % (2 * np.pi)
background = np.ones_like(rr) * 0.5
grating = 0.5 + 0.5 * np.sin(20 * rr * 2 * np.pi)

# === Stimulus Helpers ===
def annulus_mask(inner=0.0, outer=0.9): return (rr >= inner) & (rr <= outer)
def hemi_mask(direction): return {'left': xx < 0, 'right': xx > 0, 'top': yy < 0, 'bottom': yy > 0}[direction]
def octant_mask(start_deg, end_deg):
    start, end = np.deg2rad(start_deg % 360), np.deg2rad(end_deg % 360)
    return (theta >= start) & (theta < end) if start < end else (theta >= start) | (theta < end)
def quadrant_mask(label): return {
    'botr': (yy > 0) & (xx > 0), 'botl': (yy > 0) & (xx < 0),
    'topl': (yy < 0) & (xx < 0), 'topr': (yy < 0) & (xx > 0)
}[label]
def make_stim(mask): stim = background.copy(); stim[mask] = grating[mask]; return stim

# === Generate 20 retinotopy stimuli ===
stimuli = [make_stim(annulus_mask())]
stimuli += [make_stim(annulus_mask() & hemi_mask(d)) for d in ['left', 'right', 'top', 'bottom']]
octant_degs = [(0,45), (45,90), (90,135), (135,180), (180,225), (225,270), (270,315), (315,360)]
stimuli += [make_stim(annulus_mask() & octant_mask(start, end)) for start, end in octant_degs]
stimuli += [make_stim(annulus_mask() & quadrant_mask(q)) for q in ['botr', 'botl', 'topl', 'topr']]
blank = np.ones_like(background) * 0.5  # pure gray
stimuli.append(blank)
stimuli.append(make_stim((rr > 0.3) & (rr < 0.9)))
stimuli.append(make_stim(rr < 0.3))

import matplotlib.patches as patches

# === Stimulus Names by Index ===
stimulus_names = {
    0: "Full",
    1: "Left",
    2: "Right",
    3: "Top",
    4: "Bottom",
    5: "Octant 0–45°",
    6: "Octant 45–90°",
    7: "Octant 90–135°",
    8: "Octant 135–180°",
    9: "Octant 180–225°",
    10: "Octant 225–270°",
    11: "Octant 270–315°",
    12: "Octant 315–360°",
    13: "Quadrant BotRight",
    14: "Quadrant BotLeft",
    15: "Quadrant TopLeft",
    16: "Quadrant TopRight",
    17: "Blank",
    18: "Periphery",
    19: "Fovea"
}

# === Add green arrow for direction ===
def add_drift_arrow(ax, stim_idx):
    angle_deg = {
        1: 180,  # left
        2: 0,    # right
        3: 90,   # top
        4: 270,  # bottom
        5: 22.5, 6: 67.5, 7: 112.5, 8: 157.5,
        9: 202.5, 10: 247.5, 11: 292.5, 12: 337.5,
        13: 315, 14: 225, 15: 135, 16: 45
    }.get(stim_idx, None)

    if angle_deg is not None:
        angle_rad = np.deg2rad(angle_deg)
        ax.add_patch(
            patches.FancyArrow(
                256, 256,
                100 * np.cos(angle_rad),
                -100 * np.sin(angle_rad),
                color='lime', width=6
            )
        )




# === Generate 16 orientation stimuli ===
xg, yg = np.meshgrid(np.arange(-50, 50.5, 0.5), np.arange(-50, 50.5, 0.5))
circle = np.sqrt(xg**2 + yg**2) < 50
singrate = np.sin(xg)
rots = np.arange(0, 360, 22.5)[::-1]
grates = []
for angle in rots:
    rotated = rotate(singrate, angle, reshape=False, order=1, mode='nearest')
    masked = rotated * circle
    gray_background = np.ones_like(masked) * 0.5
    final_grating = gray_background.copy()
    final_grating[circle] += 0.5 * masked[circle]  # Grating contrast
    grates.append(final_grating)


# === Load ERSPs ===
ersp_file = 'C:/shared/sanaz_eeg/raw/all_subject_ersps.npz'
data = np.load(ersp_file, allow_pickle=True)
freq_range = (80, 100)
stim_ersp = {}
for i, subject in enumerate(data.files):
    d = data[subject].item()
    ersp, freqs, times, stim_ids = d['ersp'], d['freqs'], d['times'], d['stim_ids']
    ersp_avg = ersp.mean(axis=1)
    band_ts = ersp_avg[:, (freqs >= 80) & (freqs <= 100), :].mean(axis=1)
    z_vals = (band_ts.max(axis=1) - band_ts.max(axis=1).mean()) / band_ts.max(axis=1).std()
    keep = np.where(np.abs(z_vals) <= 4)[0]
    for idx in keep:
        stim = stim_ids[idx]
        if stim not in stim_ersp: stim_ersp[stim] = []
        stim_ersp[stim].append(ersp_avg[idx])
ersp_means = {}
for stim, trials in stim_ersp.items():
    trials = [x[:, times >= -0.35] for x in trials]
    ersp_means[stim] = np.mean(trials, axis=0)

# === Load topoplots ===
base_path = 'C:/shared/sanaz_eeg/raw'
gamma_array = np.load(os.path.join(base_path, 'stacked_gamma_subject_matrices.npy'))
alpha_array = np.load(os.path.join(base_path, 'stacked_alpha_subject_matrices.npy'))
mean_gamma = np.nanmean(gamma_array, axis=0)
mean_alpha = np.nanmean(alpha_array, axis=0)




# === Global vmin/vmax setup ===

# ERSP global vmin/vmax over 30–80 Hz band
ersp_band_mask = (freqs >= 30) & (freqs <= 80)
ersp_band_vals = []

for ersp in ersp_means.values():  # shape: (freqs, times)
    if ersp.shape[0] == len(freqs):
        band = ersp[ersp_band_mask, :]  # (band_freqs, times)
        ersp_band_vals.append(band)

if ersp_band_vals:
    combined_band = np.concatenate([b.flatten() for b in ersp_band_vals])
    vmin_ersp_global = combined_band.min()
    vmax_ersp_global = combined_band.max()
else:
    vmin_ersp_global, vmax_ersp_global = -0.5, 0.25  # fallback

# Gamma and Alpha global min/max from topoplot matrices
vmin_gamma_global = np.nanmin(mean_gamma)
vmax_gamma_global = np.nanmax(mean_gamma)
vmin_alpha_global = np.nanmin(mean_alpha)
vmax_alpha_global = np.nanmax(mean_alpha)




def add_drift_arrow(ax, stim_idx):
    # Retinotopy drift direction angles in degrees (based on stim index)
    drift_angles = {
        1: 180,  # left
        2: 0,    # right
        3: 90,   # top
        4: 270,  # bottom
        5: 22.5, 6: 67.5, 7: 112.5, 8: 157.5,
        9: 202.5, 10: 247.5, 11: 292.5, 12: 337.5,
        13: 315, 14: 225, 15: 135, 16: 45
    }

    angle_deg = drift_angles.get(stim_idx, None)
    if angle_deg is None:
        return  # No arrow for this stimulus

    angle_rad = np.deg2rad(angle_deg + 180)  # Add 180° for drift direction (opposite motion)

    dx = 50 * np.cos(angle_rad)
    dy = 50 * np.sin(angle_rad)

    ax.arrow(256, 256, dx, -dy, head_width=10, head_length=15, fc='lime', ec='lime', alpha=0.7)









# === Electrode positions for topo ===
raw = mne.io.read_raw_brainvision(os.path.join(base_path, 'shahin.visual.vhdr'), preload=True)
raw.drop_channels(raw.ch_names[-4:])
ch_names = raw.ch_names
remove_chs = {'TP9', 'TP10', 'Iz', 'T7', 'T8', 'FT9', 'FT10'}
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

def draw_topoplot(vals, cmap, vmin=None, vmax=None, contour=False, ax=None):
    rbf = Rbf(locs_2d[:, 0], locs_2d[:, 1], vals, function='multiquadric', smooth=0.1)
    interp = rbf(grid_x, grid_y)
    interp[~circle_mask] = np.nan

    im = ax.imshow(interp.T, origin='lower',
                   extent=(-grid_extent, grid_extent, -grid_extent, grid_extent),
                   cmap=cmap, vmin=vmin, vmax=vmax)

    # Electrode positions as dots
    ax.scatter(locs_2d[:, 0], locs_2d[:, 1], c='k', s=15, zorder=3)

    if contour:
        try:
            levels = np.linspace(np.nanmin(vals), np.nanmax(vals), 5)[1:-1]
            ax.contour(grid_x, grid_y, interp, levels=levels, colors='k', linewidths=0.7)
        except Exception as e:
            print(f"⚠️ Contour warning: {e}")

    # Circle outline
    circle = plt.Circle((0, 0), 1.14, color='gray', fill=False, linewidth=3)
    ax.add_patch(circle)

    ax.axis('off')
    return im


# === Mapping: trigger code to EEG matrix index ===
trigger_to_index = {trigger: idx for idx, trigger in enumerate(sorted(ersp_means.keys()))}
def plot_retinotopy_layout(stim_indices, stimuli_list, title):
    n = len(stim_indices)

    # === Collect data for vmin/vmax ===
    ersps, gammas, alphas = [], [], []
    for stim_idx in stim_indices:
        ersp = ersp_means.get(stim_idx + 1)
        if ersp is not None:
            ersps.append(ersp)
        if stim_idx < mean_gamma.shape[1]:
            gammas.append(mean_gamma[keep_idx, stim_idx])
        if stim_idx < mean_alpha.shape[1]:
            alphas.append(mean_alpha[keep_idx, stim_idx])

    # Compute global vmin/vmax
    vmin_ersp = np.min([e.min() for e in ersps]) if ersps else -0.5
    vmax_ersp = np.max([e.max() for e in ersps]) if ersps else 0.25
    vmin_gamma = np.min([g.min() for g in gammas]) if gammas else 0
    vmax_gamma = np.max([g.max() for g in gammas]) if gammas else 1
    vmin_alpha = np.min([a.min() for a in alphas]) if alphas else 0
    vmax_alpha = np.max([a.max() for a in alphas]) if alphas else 1

    # === Plot ===
    fig, axs = plt.subplots(4, n, figsize=(2 * n, 8))
    for i, stim_idx in enumerate(stim_indices):
        axs[0, i].imshow(stimuli_list[stim_idx], cmap='gray', vmin=0, vmax=1)
        axs[0, i].set_title(stimulus_names.get(stim_idx, f"Stim {stim_idx+1}"), fontsize=10)
        axs[0, i].axis('off')

        ersp = ersp_means.get(stim_idx + 1)
        if ersp is not None:
            axs[1, i].imshow(ersp, aspect='auto', origin='lower',
                             extent=[-0.35, 4, 0, 200], cmap='jet',
                             vmin=-0.4, vmax=0.4)
        axs[1, i].axis('off')

        if stim_idx < mean_gamma.shape[1]:
            draw_topoplot(mean_gamma[keep_idx, stim_idx], cmap='inferno',
                          vmin=vmin_gamma_global, vmax=vmax_gamma_global, contour=True, ax=axs[2, i])
        axs[2, i].axis('off')

        if stim_idx < mean_alpha.shape[1]:
            draw_topoplot(mean_alpha[keep_idx, stim_idx], cmap='viridis',
                          vmin=vmin_alpha_global, vmax=vmax_alpha_global, contour=True, ax=axs[3, i])
        axs[3, i].axis('off')

    fig.suptitle(title, fontsize=16)
    plt.tight_layout()
    plt.show()

def plot_orientation_layout(trigger_ids, grating_images, title):
    n = len(trigger_ids)

    # === Collect data for vmin/vmax ===
    ersps, gammas, alphas = [], [], []
    for trigger in trigger_ids:
        ersp = ersp_means.get(trigger)
        stim_idx = trigger_to_index.get(trigger)
        if ersp is not None:
            ersps.append(ersp)
        if stim_idx is not None and stim_idx < mean_gamma.shape[1]:
            gammas.append(mean_gamma[keep_idx, stim_idx])
        if stim_idx is not None and stim_idx < mean_alpha.shape[1]:
            alphas.append(mean_alpha[keep_idx, stim_idx])

    vmin_ersp = np.min([e.min() for e in ersps]) if ersps else -0.5
    vmax_ersp = np.max([e.max() for e in ersps]) if ersps else 0.25
    vmin_gamma = np.min([g.min() for g in gammas]) if gammas else 0
    vmax_gamma = np.max([g.max() for g in gammas]) if gammas else 1
    vmin_alpha = np.min([a.min() for a in alphas]) if alphas else 0
    vmax_alpha = np.max([a.max() for a in alphas]) if alphas else 1

    # === Plot ===
    fig, axs = plt.subplots(4, n, figsize=(2 * n, 8))
    for i, trigger in enumerate(trigger_ids):
        axs[0, i].imshow(grating_images[i], cmap='gray', extent=[-50, 50, -50, 50], vmin=0, vmax=1)
        axs[0, i].set_title(f"Trigger {trigger}\n{rots[i]:.1f}°", fontsize=10)
        axs[0, i].axis('off')
        
        # Compute drift direction (orientation + 180°)
        drift_angle_deg = (rots[i] + 180) % 360
        drift_angle_rad = np.deg2rad(drift_angle_deg)
        
        dx = 15 * np.cos(drift_angle_rad)
        dy = 15 * np.sin(drift_angle_rad)
        
        # Add green arrow at center
        axs[0, i].arrow(0, 0, dx, dy,
                        head_width=5, head_length=7, fc='green', ec='green', alpha=0.6)


        ersp = ersp_means.get(trigger)
        if ersp is not None:
            axs[1, i].imshow(ersp, aspect='auto', origin='lower',
                             extent=[-0.35, 4, 0, 200], cmap='jet',
                             vmin=-0.4, vmax=0.4)
        axs[1, i].axis('off')

        stim_idx = trigger_to_index.get(trigger)
        if stim_idx is not None and stim_idx < mean_gamma.shape[1]:
            topo = draw_topoplot(mean_gamma[keep_idx, stim_idx], cmap='inferno',
                          vmin=vmin_gamma_global, vmax=vmax_gamma_global, contour=True, ax=axs[2, i])
         
        axs[2, i].axis('off')

        if stim_idx is not None and stim_idx < mean_alpha.shape[1]:
            topo = draw_topoplot(mean_alpha[keep_idx, stim_idx], cmap='viridis',
                          vmin=vmin_alpha_global, vmax=vmax_alpha_global, contour=True, ax=axs[3, i])
           
        axs[3, i].axis('off')

    fig.suptitle(title, fontsize=16)
    plt.tight_layout()
    plt.show()



# === Final Plots ===

# Retinotopy batches (index 0-based)
plot_retinotopy_layout([0, 1, 2, 3, 4], stimuli, "Retinotopy: Full & Hemifields")
plot_retinotopy_layout([13, 14, 15, 16], stimuli, "Retinotopy: Quadrants")
plot_retinotopy_layout([5, 6, 7, 8], stimuli, "Retinotopy: Bottom Octants")
plot_retinotopy_layout([9, 10, 11, 12], stimuli, "Retinotopy: Top Octants")
plot_retinotopy_layout([17, 18, 19], stimuli, "Retinotopy: Blank, Periphery, Fovea")

# Orientation stimuli (trigger codes 41–56)
orientation_triggers = list(range(41, 57))
plot_orientation_layout(orientation_triggers, grates, "Orientation Stimuli (Triggers 41–56)")



# === Final Summary Figure: Mean ERSP, Gamma Topo, Alpha Topo (1x3) ===
mean_ersp = np.mean([v for v in ersp_means.values() if v.shape[0] == len(freqs)], axis=0)
mean_gamma_topo = np.nanmean(mean_gamma[keep_idx, :], axis=1)
mean_alpha_topo = np.nanmean(mean_alpha[keep_idx, :], axis=1)

fig, axs = plt.subplots(1, 3, figsize=(18, 6))  # wider layout

# === A) Mean ERSP ===
from mpl_toolkits.axes_grid1 import make_axes_locatable
divider0 = make_axes_locatable(axs[0])
cax0 = divider0.append_axes("right", size="4%", pad=0.05)

im_ersp = axs[0].imshow(mean_ersp, origin='lower',
                        extent=[times[times >= -0.35][0], times[-1], freqs[0], freqs[-1]],
                        cmap='jet', aspect='auto',vmin=-0.4, vmax=0.4)
axs[0].set_title("Mean ERSP across all stimuli")
axs[0].set_ylabel("Frequency (Hz)")
axs[0].set_xlabel("Time (s)")
axs[0].axvline(x=0, color='black', linestyle='--', linewidth=1)
axs[0].axvline(x=3, color='black', linestyle='--', linewidth=1)
cbar_ersp = fig.colorbar(im_ersp, cax=cax0)
cbar_ersp.set_label("Log Power Ratio (logₑ(Task / Baseline))")

# === B) Mean Gamma Topo ===
divider1 = make_axes_locatable(axs[1])
cax1 = divider1.append_axes("right", size="4%", pad=0.05)
im_gamma = draw_topoplot(mean_gamma_topo, cmap='inferno',
                         vmin=vmin_gamma_global, vmax=vmax_gamma_global, contour=True, ax=axs[1])
axs[1].set_title("Mean Gamma (40–80 Hz) Topography")
cbar_gamma = fig.colorbar(im_gamma, cax=cax1)
cbar_gamma.set_label("Task - Rest (µV)")

# === C) Mean Alpha Topo ===
divider2 = make_axes_locatable(axs[2])
cax2 = divider2.append_axes("right", size="4%", pad=0.05)
im_alpha = draw_topoplot(mean_alpha_topo, cmap='viridis',
                         vmin=vmin_alpha_global, vmax=vmax_alpha_global, contour=True, ax=axs[2])
axs[2].set_title("Mean Alpha (8–12 Hz) Topography")
cbar_alpha = fig.colorbar(im_alpha, cax=cax2)
cbar_alpha.set_label("Task - Rest (µV)")

plt.tight_layout()
plt.show()














