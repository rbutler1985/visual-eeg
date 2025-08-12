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


# === Step 8: Plot mean ERSP across all stimuli ===
all_filtered_ersps = [ersp_by_trial[i] for i in good_trials]
grand_mean_ersp = np.mean(all_filtered_ersps, axis=0)

plt.figure(figsize=(8, 5))
plt.imshow(grand_mean_ersp, aspect='auto', origin='lower', extent=extent, cmap='jet', vmin=-0.5, vmax=0.15)
plt.axvline(x=0, color='k', linestyle='--', linewidth=0.75)
plt.axvline(x=3, color='k', linestyle='--', linewidth=0.75)
plt.title("Mean ERSP Across All Stimuli (Filtered Trials)")
plt.xlabel("Time (s)")
plt.ylabel("Frequency (Hz)")
plt.colorbar(label='Log Power (baseline corrected)')
plt.tight_layout()
plt.show()



from scipy.stats import sem, linregress
import matplotlib.pyplot as plt
import numpy as np

# Abbreviated stimulus names
stimulus_names = {
    1: "full", 2: "left", 3: "right", 4: "top", 5: "bottom",
    6: "oct_BR1", 7: "oct_BR2", 8: "oct_BL1", 9: "oct_BL2",
    10: "oct_TL1", 11: "oct_TL2", 12: "oct_TR1", 13: "oct_TR2",
    14: "quad_BR", 15: "quad_BL", 16: "quad_TL", 17: "quad_TR",
    18: "blank", 19: "periph", 20: "fovea"
}

# Define frequency and time masks
alpha_mask = (freqs >= 8) & (freqs <= 15)
gamma_mask = (freqs >= 40) & (freqs <= 80)
time_mask = (times >= 0) & (times <= 3)

# Data containers
alpha_means, alpha_sems = [], []
gamma_means, gamma_sems = [], []
stim_labels = []
freqwise_means = []

for stim in range(1, 21):
    trials = stim_ersps.get(stim, [])
    if not trials:
        alpha_means.append(np.nan)
        alpha_sems.append(np.nan)
        gamma_means.append(np.nan)
        gamma_sems.append(np.nan)
        freqwise_means.append(np.full(len(freqs), np.nan))
        stim_labels.append(stimulus_names.get(stim, str(stim)))  # ✅ CORRECT LINE
        continue

    data = np.array(trials)  # (n_trials, n_freqs, n_times)
    mean = data.mean(axis=0)[:, time_mask].mean(axis=1)  # (freqs,)

    alpha_vals = data[:, alpha_mask, :][:, :, time_mask].mean(axis=(1, 2))
    gamma_vals = data[:, gamma_mask, :][:, :, time_mask].mean(axis=(1, 2))

    alpha_means.append(np.mean(alpha_vals))
    alpha_sems.append(sem(alpha_vals))
    gamma_means.append(np.mean(gamma_vals))
    gamma_sems.append(sem(gamma_vals))
    freqwise_means.append(mean)
    stim_labels.append(stimulus_names.get(stim, str(stim)))  # ✅ STILL CORRECT HERE

# Regression and residuals
alpha_array = np.array(alpha_means)
gamma_array = np.array(gamma_means)
slope, intercept, r, p, _ = linregress(alpha_array, gamma_array)
gamma_pred = slope * alpha_array + intercept
residuals = gamma_array - gamma_pred
sorted_indices = np.argsort(np.abs(residuals))[::-1]

# === Plot 2x2 ===
fig, axs = plt.subplots(2, 2, figsize=(14, 10))

# Top-left: Gamma bar chart
axs[0, 0].bar(range(len(stim_labels)), gamma_means, yerr=gamma_sems, capsize=5, color='darkorange')
axs[0, 0].set_title("Gamma Band (40–80 Hz, 0–3s)")
axs[0, 0].set_ylabel("Mean Power")
axs[0, 0].set_xticks(range(len(stim_labels)))
axs[0, 0].set_xticklabels(stim_labels, rotation=45, ha='right')
axs[0, 0].grid(True)

# Top-right: Alpha bar chart
axs[0, 1].bar(range(len(stim_labels)), alpha_means, yerr=alpha_sems, capsize=5, color='cornflowerblue')
axs[0, 1].set_title("Alpha Band (8–15 Hz, 0–3s)")
axs[0, 1].set_ylabel("Mean Power")
axs[0, 1].set_xticks(range(len(stim_labels)))
axs[0, 1].set_xticklabels(stim_labels, rotation=45, ha='right')
axs[0, 1].grid(True)


# Bottom-left: Alpha vs Gamma scatter with regression
axs[1, 0].scatter(alpha_means, gamma_means, color='gray', s=60)
for i in range(20):
    name = stimulus_names.get(i + 1, f"Stim {i+1}")
    axs[1, 0].text(alpha_means[i], gamma_means[i], name, fontsize=8, ha='left', va='center')

xfit = np.linspace(min(alpha_means), max(alpha_means), 100)
axs[1, 0].plot(xfit, slope * xfit + intercept, linestyle='--', color='black')
axs[1, 0].set_xlabel("Alpha Power")
axs[1, 0].set_ylabel("Gamma Power")
axs[1, 0].set_title(f"Alpha vs Gamma (r = {r:.2f}, p = {p:.3f})")
axs[1, 0].grid(True)

# Bottom-right: Residuals
res_ax = axs[1, 1]
bars = res_ax.bar(range(20), residuals[sorted_indices], color='gray')
res_ax.axhline(0, color='black', linestyle='--')

# Label bars with stimulus names
for i, idx in enumerate(sorted_indices):
    label = stimulus_names[idx + 1]
    res_ax.text(i, residuals[idx] + 0.002 * np.sign(residuals[idx]), label,
                ha='center', va='bottom' if residuals[idx] >= 0 else 'top', fontsize=8)

res_ax.set_title("Residuals from Alpha→Gamma Regression")
res_ax.set_ylabel("Residual (Observed – Predicted Gamma)")
res_ax.set_xticks([])
res_ax.grid(True)

plt.suptitle("ERSP Summary: Band Power & Residuals", fontsize=16)
plt.tight_layout()
plt.show()

# === Retinotopic Group Comparisons ===

groupings = {
    "Left vs Right": {
        "Full": [1],
        "Parts": [2, 3],
        "Labels": ["Left", "Right"]
    },
    "Top vs Bottom": {
        "Full": [1],
        "Parts": [4, 5],
        "Labels": ["Top", "Bottom"]
    },
    "Quadrants": {
        "Full": [1],
        "Parts": [14, 15, 16, 17],
        "Labels": ["BR", "BL", "TL", "TR"]
    },
    "Octants": {
        "Full": [1],
        "Parts": [6, 7, 8, 9, 10, 11, 12, 13],
        "Labels": ["BR1", "BR2", "BL1", "BL2", "TL1", "TL2", "TR1", "TR2"]
    },
    "Fovea vs Periphery": {
        "Full": [1],
        "Parts": [19, 20],
        "Labels": ["Periph", "Fovea"]
    }
}

fig, axs = plt.subplots(2, 3, figsize=(18, 10), sharex=False, sharey=False)
axs = axs.flatten()

# === Precompute blank spectrum ===
blank_trials = stim_ersps.get(17, [])
if blank_trials:
    blank_spec = np.mean(np.array(blank_trials), axis=0)[:, time_mask].mean(axis=1)
else:
    blank_spec = np.zeros_like(freqs)

# === Plot 5 standard retinotopic comparisons ===
for idx, (title, group) in enumerate(groupings.items()):
    ax = axs[idx]

    # --- Full field ---
    full_trials = []
    for s in group["Full"]:
        full_trials.extend(stim_ersps.get(s, []))
    full_spec = np.mean(np.array(full_trials), axis=0)[:, time_mask].mean(axis=1) if full_trials else np.zeros_like(freqs)

    # --- Individual parts ---
    part_labels = group["Labels"]
    part_specs = []
    part_specs_minus_blank = []
    for s in group["Parts"]:
        trials = stim_ersps.get(s, [])
        spec = np.mean(np.array(trials), axis=0)[:, time_mask].mean(axis=1) if trials else np.zeros_like(freqs)
        part_specs.append(spec)
        part_specs_minus_blank.append(spec - blank_spec)

    sum_parts = np.sum(part_specs, axis=0)
    sum_parts_minus_blank = np.sum(part_specs_minus_blank, axis=0)

    # --- Plotting ---
    ax.plot(freqs, full_spec, label='Full', color='black', linewidth=2)
    for label, spec in zip(part_labels, part_specs):
        ax.plot(freqs, spec, linestyle='--', label=label)
    ax.plot(freqs, sum_parts, label='Sum(Parts)', color='red', linestyle='-.')

    ax.plot(freqs, sum_parts_minus_blank, label='Sum(Parts − Blank)', color='blue', linestyle='dotted')

    # Scale to plot-local min/max
    all_vals = [full_spec, *part_specs, sum_parts, sum_parts_minus_blank]
    y_min = np.min([v.min() for v in all_vals])
    y_max = np.max([v.max() for v in all_vals])
    ax.set_ylim(y_min, y_max)

    ax.set_title(title)
    ax.set_xlabel("Frequency (Hz)")
    if idx % 3 == 0:
        ax.set_ylabel("Mean Power")
    ax.grid(True)
    ax.legend(fontsize=8)

# === 6th plot: Full, Blank, and Full − Blank ===
ax = axs[-1]
full_trials = stim_ersps.get(1, [])
full_spec = np.mean(np.array(full_trials), axis=0)[:, time_mask].mean(axis=1) if full_trials else np.zeros_like(freqs)
diff_spec = full_spec - blank_spec

ax.plot(freqs, full_spec, label='Full (Stim 1)', color='black', linewidth=2)
ax.plot(freqs, blank_spec, label='Blank (Stim 17)', color='gray', linestyle='--')
ax.plot(freqs, diff_spec, label='Full − Blank', color='green', linestyle='-.')

y_min = np.min([full_spec.min(), blank_spec.min(), diff_spec.min()])
y_max = np.max([full_spec.max(), blank_spec.max(), diff_spec.max()])
ax.set_ylim(y_min, y_max)

ax.set_title("Full vs Blank")
ax.set_xlabel("Frequency (Hz)")
ax.set_ylabel("Mean Power")
ax.grid(True)
ax.legend(fontsize=8)

plt.suptitle("Power Spectrum Comparisons by Retinotopic Grouping (0–3s)", fontsize=16)
plt.tight_layout()
plt.show()



import numpy as np
import matplotlib.pyplot as plt

# === Frequency and time masks ===
alpha_mask = (freqs >= 8) & (freqs <= 15)
gamma_mask = (freqs >= 40) & (freqs <= 80)
time_mask = (times >= 0) & (times <= 3)
fixed_sigma = 0.5

# === Helper to get average band power ===
def get_band_avg(trials, band_mask):
    if not trials:
        return 0.0
    trials = np.array(trials)  # (n_trials, n_freqs, n_times)
    band_power = trials[:, band_mask, :][:, :, time_mask].mean(axis=(1, 2))
    return np.mean(band_power)

# === Core fit function (now optionally subtracting blank alpha) ===
def model_fits_fixed_sigma(part_trials, full_trials, band_mask, label, flip_alpha=False, sigma=0.5, subtract_blank=None):
    full_val = get_band_avg(full_trials, band_mask)
    part_vals = [get_band_avg(stim_ersps.get(s, []), band_mask) for s in part_trials]

    if subtract_blank is not None:
        full_val -= subtract_blank
        part_vals = [v - subtract_blank for v in part_vals]

    if flip_alpha:
        full_val = -full_val
        part_vals = [-v for v in part_vals]

    part_sum = np.sum(part_vals)
    linear_pred = part_sum
    linear_err = np.abs(linear_pred - full_val)
    div_pred = part_sum / (sigma + part_sum)
    div_err = np.abs(div_pred - full_val)

    return [linear_err, div_err]

# === Group definitions ===
groupings = [
    ([2, 3], "Left/Right"),
    ([4, 5], "Top/Bottom"),
    ([14, 15, 16, 17], "Quadrants"),
    ([6, 7, 8, 9, 10, 11, 12, 13], "Octants"),
    ([19, 20], "Fovea/Periphery")
]

labels = [label for _, label in groupings]
model_names = ['Linear', 'DivNorm']

# === Compute mean alpha response to Stim 17 (blank)
blank_trials = stim_ersps.get(17, [])
blank_alpha = get_band_avg(blank_trials, alpha_mask)

# === Collect error matrices ===
def collect_band_errors(mask, flip=False, subtract_blank=None):
    errors = []
    for part_ids, label in groupings:
        err = model_fits_fixed_sigma(
            part_ids,
            stim_ersps.get(1, []),
            mask,
            label,
            flip_alpha=flip,
            sigma=fixed_sigma,
            subtract_blank=subtract_blank
        )
        errors.append(err)
    return np.array(errors)

# === Fit models ===
alpha_errors = collect_band_errors(alpha_mask, flip=True)
gamma_errors = collect_band_errors(gamma_mask, flip=False)
alpha_subtracted_errors = collect_band_errors(alpha_mask, flip=True, subtract_blank=blank_alpha)

# === Plotting function ===
def plot_error_bars(errors, title, ax):
    n_groups = len(labels)
    bar_width = 0.35
    index = np.arange(n_groups)

    linear_vals = errors[:, 0]
    divnorm_vals = errors[:, 1]

    ax.bar(index - bar_width / 2, linear_vals, bar_width, label='Linear', color='#4a90e2')
    ax.bar(index + bar_width / 2, divnorm_vals, bar_width, label='DivNorm', color='#e94e77')
    ax.set_xticks(index)
    ax.set_xticklabels(labels, rotation=30, ha='right')
    ax.set_ylabel("Mean Absolute Error")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, axis='y', linestyle='--', alpha=0.4)

# === Plot all 3 bar charts ===
fig, axs = plt.subplots(1, 3, figsize=(18, 6))

plot_error_bars(alpha_errors, "Alpha Band (Raw)", axs[0])
plot_error_bars(alpha_subtracted_errors, "Alpha – Blank (Stim 17)", axs[1])
plot_error_bars(gamma_errors, "Gamma Band", axs[2])

plt.suptitle("Model Fit Errors by Retinotopic Group (Bar Charts)", fontsize=16)
plt.tight_layout()
plt.show()





