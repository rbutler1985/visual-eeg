import numpy as np
import matplotlib.pyplot as plt
import os

# === Load the saved ERSP data ===
data_path = r'C:/shared/sanaz_eeg/raw/all_subject_ersps.npz'
data = np.load(data_path, allow_pickle=True)

# === Parameters ===
freq_range = (80, 100)

# === Initialize storage ===
all_max_vals = []
subject_labels = []
z_index_map = []
ersp_by_trial = []
stim_by_trial = []
colors = plt.cm.get_cmap('tab10')
subject_color_map = {}

# === Iterate over each subject ===
for i, subject in enumerate(data.files):
    d = data[subject].item()
    ersp = d['ersp']              # shape: (n_trials, n_components, n_freqs, n_times)
    stim_ids = d['stim_ids']
    freqs = d['freqs']
    times = d['times']

    # Step 1: Average across components → (n_trials, n_freqs, n_times)
    ersp_avg = ersp.mean(axis=1)

    # Step 2: Extract 80–100 Hz band → (n_trials, n_times)
    freq_mask = (freqs >= 80) & (freqs <= 100)
    band_ts = ersp_avg[:, freq_mask, :].mean(axis=1)

    # Step 3: Max over time for each trial → (n_trials,)
    max_vals = band_ts.max(axis=1)

    all_max_vals.append(max_vals)
    subject_labels.extend([subject] * len(max_vals))
    subject_color_map[subject] = colors(i % 10)

    # Store trial-wise info for filtering and grouping
    for t in range(ersp_avg.shape[0]):
        ersp_by_trial.append(ersp_avg[t])
        stim_by_trial.append(stim_ids[t])
        z_index_map.append((subject, t))

# Step 4: Flatten and z-score
flat_vals = np.concatenate(all_max_vals)
z_vals = (flat_vals - np.mean(flat_vals)) / np.std(flat_vals)

# Step 5: Plot original max values and z-scores
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8), sharex=True)

start = 0
for subject, max_vals in zip(data.files, all_max_vals):
    n = len(max_vals)
    x = np.arange(start, start + n)
    color = subject_color_map[subject]

    ax1.plot(x, max_vals, label=subject, color=color)
    ax2.plot(x, z_vals[start:start + n], label=subject, color=color)

    start += n

ax1.set_title('Max 80–100 Hz Log Power per Trial (All Subjects)')
ax1.set_ylabel('Max Value')
ax1.grid(True)
ax1.legend(fontsize=8, loc='upper right')

ax2.set_title('Z-scored Max 80–100 Hz Log Power per Trial')
ax2.set_ylabel('Z-score')
ax2.set_xlabel('Trial Index')
ax2.grid(True)

plt.tight_layout()
plt.show()

# === Step 6: Filter out high-z-score trials and group by stim
good_trials = [i for i, z in enumerate(z_vals) if abs(z) <= 4]
print(f"\n✅ Retained {len(good_trials)} of {len(z_vals)} trials (z ≤ 4)")

# Group ERSPs by stimulus
unique_stims = sorted(set(stim_by_trial))
stim_ersps = {stim: [] for stim in unique_stims}

for i in good_trials:
    stim = stim_by_trial[i]
    stim_ersps[stim].append(ersp_by_trial[i])  # shape: (freqs, times)

# === Step 7: Compute and plot mean ERSP per stimulus type
n_stims = len(unique_stims)
n_cols = 6
n_rows = int(np.ceil(n_stims / n_cols))

fig, axes = plt.subplots(n_rows, n_cols, figsize=(3 * n_cols, 2.5 * n_rows), sharex=True, sharey=True)
axes = axes.flatten()

# Get shared freq/time info from last subject loaded
freqs = d['freqs']
times = d['times']
extent = [times[0], times[-1], freqs[0], freqs[-1]]

for i, stim in enumerate(unique_stims):
    ax = axes[i]
    stacks = stim_ersps[stim]
    if len(stacks) == 0:
        ax.axis('off')
        continue

    mean_ersp = np.mean(stacks, axis=0)
    im = ax.imshow(mean_ersp, aspect='auto', origin='lower',
                   extent=extent, cmap='jet', vmin=-0.5, vmax=0.5)
    ax.set_title(f"Stim {stim}", fontsize=9)
    ax.axvline(x=0, color='k', linestyle='--', linewidth=0.5)
    ax.axvline(x=3, color='k', linestyle='--', linewidth=0.5)
    ax.set_xticks([]); ax.set_yticks([])

# Hide unused subplots
for j in range(i + 1, len(axes)):
    axes[j].axis('off')

fig.suptitle("Mean ERSP per Stimulus Type (Filtered Trials, All Subjects)", fontsize=14)
fig.colorbar(im, ax=axes, fraction=0.02, pad=0.01, label='Log Power (baseline corrected)')
plt.tight_layout()
plt.show()




from scipy.stats import f_oneway, sem
from scipy.ndimage import gaussian_filter, label
import matplotlib.pyplot as plt
import numpy as np

# === Smooth ERSPs per trial (freq × time) ===
smoothed_stim_ersps = {}
sigma = (2, 4)  # smoothing std: (freq, time)

for stim, trials in stim_ersps.items():
    smoothed_trials = [gaussian_filter(trial, sigma=sigma) for trial in trials]
    smoothed_stim_ersps[stim] = smoothed_trials

# === Step 8: ANOVA across stim 41–56 ===
anova_stims = list(range(41, 57))  # stim types s41–s56
anova_data = {stim: smoothed_stim_ersps[stim] for stim in anova_stims if stim in smoothed_stim_ersps}

# Sanity check: Ensure each group has at least 2 trials
anova_data = {k: v for k, v in anova_data.items() if len(v) >= 2}
print(f"\n🧪 Running ANOVA on {len(anova_data)} stimulus types.")

n_freqs = len(freqs)
n_times = len(times)
f_vals = np.zeros((n_freqs, n_times))
p_vals = np.ones((n_freqs, n_times))

# Perform ANOVA for each time-frequency point
for fi in range(n_freqs):
    for ti in range(n_times):
        groups = [np.array([trial[fi, ti] for trial in trials]) for trials in anova_data.values()]
        if all(len(g) > 1 for g in groups):
            f, p = f_oneway(*groups)
            f_vals[fi, ti] = f
            p_vals[fi, ti] = p

# === Transform p-values ===
log_p = -np.log10(np.clip(p_vals, 1e-10, 1))

# === Identify significant clusters ===
threshold = 2.0  # equivalent to p < 0.01
signif_mask = log_p > threshold
structure = np.ones((3, 3))  # 8-connected neighbors
labeled_clusters, num_clusters = label(signif_mask, structure=structure)

# Create masked map for visualization
cluster_display = np.zeros_like(log_p)
for i in range(1, num_clusters + 1):
    cluster_display[labeled_clusters == i] = log_p[labeled_clusters == i]

# === Step 9: Plot F, –log(p), and cluster map ===
fig, axs = plt.subplots(2, 2, figsize=(14, 10))
extent = [times[0], times[-1], freqs[0], freqs[-1]]

# Flatten the 2D axs array for easier indexing
axs = axs.flatten()

# F-map
im1 = axs[0].imshow(f_vals, aspect='auto', origin='lower', extent=extent, cmap='viridis')
axs[0].set_title("F-statistics (ANOVA: Stim 41–56)")
axs[0].set_xlabel("Time (s)")
axs[0].set_ylabel("Frequency (Hz)")
fig.colorbar(im1, ax=axs[0], fraction=0.046, pad=0.04)

# –log10(p-value)
im2 = axs[1].imshow(log_p, aspect='auto', origin='lower', extent=extent, cmap='magma')
axs[1].set_title("–log10(p-value) (ANOVA: Stim 41–56)")
axs[1].set_xlabel("Time (s)")
axs[1].set_ylabel("Frequency (Hz)")
fig.colorbar(im2, ax=axs[1], fraction=0.046, pad=0.04)

# Significant clusters
im3 = axs[2].imshow(cluster_display, aspect='auto', origin='lower', extent=extent, cmap='plasma')
axs[2].set_title(f"Significant Clusters (p < {10**-threshold:.3f})")
axs[2].set_xlabel("Time (s)")
axs[2].set_ylabel("Frequency (Hz)")
fig.colorbar(im3, ax=axs[2], fraction=0.046, pad=0.04)

# === Step 10: Bar plot of ERSP in clusters per stimulus ===
cluster_mask = labeled_clusters > 0
bars = []
errors = []
labels = []

for stim in anova_stims:
    if stim not in smoothed_stim_ersps:
        continue
    trials = smoothed_stim_ersps[stim]
    values = [trial[cluster_mask].mean() for trial in trials]
    bars.append(np.mean(values))
    errors.append(sem(values))
    labels.append(str(stim))

# Bar plot
axs[3].bar(range(len(bars)), bars, yerr=errors, capsize=5, color='steelblue')
axs[3].set_xticks(range(len(labels)))
axs[3].set_xticklabels(labels, rotation=45)
axs[3].set_title("Mean ERSP in Sig. Clusters (±SEM)")
axs[3].set_xlabel("Stimulus Type")
axs[3].set_ylabel("Mean ERSP")

plt.suptitle("ANOVA Across Stim Types 41–56 (Smoothed, Filtered Trials)", fontsize=14)
plt.tight_layout(rect=[0, 0.03, 1, 0.95])
plt.show()



import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import rotate

# === Create base grating ===
xg, yg = np.meshgrid(np.arange(-50, 50.5, 0.5), np.arange(-50, 50.5, 0.5))
circle = np.sqrt(xg**2 + yg**2) < 50
singrate = np.sin(xg)

# === Orientation and trigger definitions ===
rots = np.arange(0, 360, 22.5)[::-1]    # 337.5° to 0°, CW from vertical
triggers = np.arange(41, 57)
grates = []

# === Generate grating images ===
for angle in rots:
    rotated = rotate(singrate, angle, reshape=False, order=1, mode='nearest')
    masked = rotated * circle
    grates.append(masked)

# === Plot with corrected drift arrows (orthogonal + 45° CCW) ===
fig, axes = plt.subplots(4, 4, figsize=(10, 10))
for i, ax in enumerate(axes.flat):
    ax.imshow(grates[i], cmap='gray', extent=[-50, 50, -50, 50])
    ax.set_title(f"Trigger {triggers[i]}\n{rots[i]:.1f}°")
    ax.axis('off')

    # Drift direction: orientation + 135° (orthogonal + 45° CCW)
    drift_angle_deg = (rots[i] + 180) % 360
    drift_angle_rad = np.deg2rad(drift_angle_deg)

    # Larger arrow
    dx = 15 * np.cos(drift_angle_rad)
    dy = 15 * np.sin(drift_angle_rad)

    ax.arrow(0, 0, dx, dy, head_width=5, head_length=7, fc='green', ec='green', alpha=0.6)

plt.tight_layout()
plt.show()


from scipy.stats import sem, pearsonr
import matplotlib.pyplot as plt
import numpy as np

# === Frequency and time masks ===
gamma_mask = (freqs >= 40) & (freqs <= 80)
alpha_mask = (freqs >= 8) & (freqs <= 15)
time_mask = (times >= 0) & (times <= 3)

# === Stimulus bin definitions ===
stimulus_bins = {
    "cardinal":     [44, 48, 52, 56],
    "oblique (perfect 45)": [42, 46, 50, 54],
    "oblique (vertical +/- 22.5)": [41, 47, 49, 55],
    "oblique (horizontal +/- 22.5)": [43, 45, 51, 53],
    "horizontal":   [44, 52],
    "vertical":     [48, 56],
    "left":         [41, 42, 43, 53, 54, 55, 56],
    "right":        [45, 46, 47, 48, 49, 50, 51],
    "up":           [41, 42, 43, 44, 45, 46, 47],
    "down":         [49, 50, 51, 52, 53, 54, 55],
}

# === Compute mean power per bin ===
gamma_means, gamma_sems = [], []
alpha_means, alpha_sems = [], []
alpha_vals_per_bin = {}
gamma_vals_per_bin = {}
labels = list(stimulus_bins.keys())

for label in labels:
    stim_ids = stimulus_bins[label]
    bin_trials = []
    for stim_id in stim_ids:
        if stim_id in stim_ersps:
            bin_trials.extend(stim_ersps[stim_id])
    if len(bin_trials) == 0:
        gamma_means.append(np.nan)
        gamma_sems.append(np.nan)
        alpha_means.append(np.nan)
        alpha_sems.append(np.nan)
        continue

    bin_array = np.stack(bin_trials)  # shape: (n_trials, n_freqs, n_times)
    gamma_vals = bin_array[:, gamma_mask, :][:, :, time_mask].mean(axis=(1, 2))
    alpha_vals = bin_array[:, alpha_mask, :][:, :, time_mask].mean(axis=(1, 2))

    gamma_means.append(np.mean(gamma_vals))
    gamma_sems.append(sem(gamma_vals))
    alpha_means.append(np.mean(alpha_vals))
    alpha_sems.append(sem(alpha_vals))

    alpha_vals_per_bin[label] = alpha_vals
    gamma_vals_per_bin[label] = gamma_vals

# === Correlation matrix across all frequencies ===
all_stim_ids = list(range(41, 57))
freq_corr = np.full((len(freqs), len(freqs)), np.nan)

all_trials = []
for stim_id in all_stim_ids:
    if stim_id in stim_ersps:
        trials = stim_ersps[stim_id]
        all_trials.append(np.mean(np.stack(trials)[:, :, time_mask], axis=2))  # (n_trials, n_freqs)

if all_trials:
    stim_matrix = np.concatenate(all_trials, axis=0)  # shape: (n_trials_total, n_freqs)
    for i in range(len(freqs)):
        for j in range(i):
            r, _ = pearsonr(stim_matrix[:, i], stim_matrix[:, j])
            freq_corr[i, j] = r

# === Plot 2×2 figure ===
fig, axs = plt.subplots(2, 2, figsize=(14, 10))
x = np.arange(len(labels))

# Bar plot: Gamma
axs[0, 0].bar(x, gamma_means, yerr=gamma_sems, capsize=5, color='tomato')
axs[0, 0].set_title("Gamma Power (40–80 Hz, 0–3s)")
axs[0, 0].set_ylabel("Log Power")
axs[0, 0].set_xticks(x)
axs[0, 0].set_xticklabels(labels, rotation=45, ha='right')

# Bar plot: Alpha
axs[0, 1].bar(x, alpha_means, yerr=alpha_sems, capsize=5, color='skyblue')
axs[0, 1].set_title("Alpha Power (8–15 Hz, 0–3s)")
axs[0, 1].set_ylabel("Log Power")
axs[0, 1].set_xticks(x)
axs[0, 1].set_xticklabels(labels, rotation=45, ha='right')

# Scatter: Alpha vs. Gamma
axs[1, 0].scatter(alpha_means, gamma_means, color='gray')
for i, label in enumerate(labels):
    axs[1, 0].text(alpha_means[i], gamma_means[i], label, fontsize=9)

orientation_idx = [labels.index(k) for k in [
    "cardinal", "oblique (perfect 45)", "oblique (vertical +/- 22.5)", "oblique (horizontal +/- 22.5)", "horizontal", "vertical"
] if k in labels]

direction_idx = [labels.index(k) for k in ["left", "right", "up", "down"] if k in labels]

alpha_o = [alpha_means[i] for i in orientation_idx]
gamma_o = [gamma_means[i] for i in orientation_idx]
coefs_o = np.polyfit(alpha_o, gamma_o, 1)
r_o, p_o = pearsonr(alpha_o, gamma_o)
xfit_o = np.linspace(min(alpha_o), max(alpha_o), 100)
axs[1, 0].plot(xfit_o, np.polyval(coefs_o, xfit_o), 'b--', label=f'Orientation (r={r_o:.2f}, p={p_o:.3f})')

alpha_d = [alpha_means[i] for i in direction_idx]
gamma_d = [gamma_means[i] for i in direction_idx]
coefs_d = np.polyfit(alpha_d, gamma_d, 1)
r_d, p_d = pearsonr(alpha_d, gamma_d)
xfit_d = np.linspace(min(alpha_d), max(alpha_d), 100)
axs[1, 0].plot(xfit_d, np.polyval(coefs_d, xfit_d), 'r--', label=f'Direction (r={r_d:.2f}, p={p_d:.3f})')

axs[1, 0].set_title("Alpha vs. Gamma\n"
                    f"Orientation: r={r_o:.2f}, p={p_o:.3f} | "
                    f"Direction: r={r_d:.2f}, p={p_d:.3f}")
axs[1, 0].set_xlabel("Alpha Power")
axs[1, 0].set_ylabel("Gamma Power")
axs[1, 0].legend()

# Correlation Matrix
masked_corr = np.ma.masked_invalid(freq_corr)
im = axs[1, 1].imshow(masked_corr, cmap='coolwarm', vmin=-0.5, vmax=0.5, origin='lower')
axs[1, 1].set_title("Freq × Freq Correlation (Lower Triangle)")
axs[1, 1].set_xlabel("Frequency (Hz)")
axs[1, 1].set_ylabel("Frequency (Hz)")
axs[1, 1].set_xticks(np.linspace(0, len(freqs)-1, 6))
axs[1, 1].set_yticks(np.linspace(0, len(freqs)-1, 6))
axs[1, 1].set_xticklabels(np.round(np.linspace(freqs[0], freqs[-1], 6), 1))
axs[1, 1].set_yticklabels(np.round(np.linspace(freqs[0], freqs[-1], 6), 1))
fig.colorbar(im, ax=axs[1, 1], fraction=0.046, pad=0.04)

plt.tight_layout()
plt.show()







import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import ttest_ind

def compute_tval_and_pval_matrix(data_dict, labels):
    n = len(labels)
    tval_matrix = np.full((n, n), np.nan)
    pval_matrix = np.full((n, n), np.nan)
    for i in range(n):
        for j in range(i):
            group1 = np.asarray(data_dict[labels[i]])
            group2 = np.asarray(data_dict[labels[j]])
            if group1.size > 0 and group2.size > 0:
                tval, pval = ttest_ind(group1, group2, equal_var=False)
                tval_matrix[i, j] = tval
                pval_matrix[i, j] = pval
    return tval_matrix, pval_matrix

def plot_tmat(ax, tvals, pvals, labels, title):
    n = len(labels)
    im = ax.imshow(tvals, cmap='bwr', vmin=-5, vmax=5)
    ax.set_xticks(np.arange(n))
    ax.set_yticks(np.arange(n))
    ax.set_xticklabels(labels, rotation=45, ha='right')
    ax.set_yticklabels(labels)
    ax.set_title(title)

    # Draw black grid lines around lower triangle cells
    for i in range(n):
        for j in range(i):
            rect = plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, edgecolor='black', linewidth=1)
            ax.add_patch(rect)
            if not np.isnan(pvals[i, j]):
                text = f"{pvals[i, j]:.3f}" + ("*" if pvals[i, j] < 0.05 else "")
                ax.text(j, i, text, ha='center', va='center', fontsize=8, color='black')

    # Hide upper triangle and diagonal
    for i in range(n):
        for j in range(i, n):
            ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, color='white', zorder=3))

    return im

# === Define orientation/direction bins ===
orientation_bins = ["cardinal", "oblique (perfect 45)", "oblique (vertical +/- 22.5)",
                    "oblique (horizontal +/- 22.5)", "horizontal", "vertical"]
direction_bins = ["left", "right", "up", "down"]

# === Compute t- and p-value matrices ===
alpha_orientation_tvals, alpha_orientation_pvals = compute_tval_and_pval_matrix(alpha_vals_per_bin, orientation_bins)
alpha_direction_tvals, alpha_direction_pvals = compute_tval_and_pval_matrix(alpha_vals_per_bin, direction_bins)
gamma_orientation_tvals, gamma_orientation_pvals = compute_tval_and_pval_matrix(gamma_vals_per_bin, orientation_bins)
gamma_direction_tvals, gamma_direction_pvals = compute_tval_and_pval_matrix(gamma_vals_per_bin, direction_bins)

# === Plotting all 4 matrices ===
fig, axs = plt.subplots(2, 2, figsize=(12, 10))

plot_tmat(axs[0, 0], alpha_orientation_tvals, alpha_orientation_pvals, orientation_bins, "Alpha T-values (Orientation)")
plot_tmat(axs[0, 1], alpha_direction_tvals, alpha_direction_pvals, direction_bins, "Alpha T-values (Direction)")
plot_tmat(axs[1, 0], gamma_orientation_tvals, gamma_orientation_pvals, orientation_bins, "Gamma T-values (Orientation)")
plot_tmat(axs[1, 1], gamma_direction_tvals, gamma_direction_pvals, direction_bins, "Gamma T-values (Direction)")

fig.colorbar(axs[0, 0].images[0], ax=axs[0, 0], fraction=0.046, pad=0.04)
fig.colorbar(axs[0, 1].images[0], ax=axs[0, 1], fraction=0.046, pad=0.04)
fig.colorbar(axs[1, 0].images[0], ax=axs[1, 0], fraction=0.046, pad=0.04)
fig.colorbar(axs[1, 1].images[0], ax=axs[1, 1], fraction=0.046, pad=0.04)

plt.tight_layout()
plt.show()





