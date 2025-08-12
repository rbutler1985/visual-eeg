import os
import mne
import numpy as np
import matplotlib.pyplot as plt
from glob import glob
from mne.preprocessing import read_ica
from mne.time_frequency import tfr_array_morlet

# === Parameters ===
base_path = r'C:/shared/sanaz_eeg/raw'
trigger_codes = list(range(1, 23)) + list(range(41, 57))
tmin_crop, tmax_crop = -1.0, 4.0
pad_buffer = 0.6
tmin_full = tmin_crop - pad_buffer
tmax_full = tmax_crop + pad_buffer

# === Find all valid subject files ===
goodcomps_files = glob(os.path.join(base_path, 'full_goodcomps_*.npy'))
subject_names = [os.path.basename(f).replace('full_goodcomps_', '').replace('.npy', '') for f in goodcomps_files]
print(f"🧠 Found {len(subject_names)} valid subjects: {subject_names}")

# === Define function to extract ICA epochs ===
def extract_ica_epochs(ica_sources, events, trigger_codes, good_components, tmin, tmax):
    sfreq = ica_sources.info['sfreq']
    start_offset = int(tmin * sfreq)
    stop_offset = int(tmax * sfreq)
    selected_events = [ev for ev in events if ev[2] in trigger_codes]
    data = ica_sources.get_data()[good_components]

    epochs_data = []
    stim_ids = []
    for onset, _, code in selected_events:
        start = onset + start_offset
        stop = onset + stop_offset
        if start >= 0 and stop < data.shape[1]:
            epoch = data[:, start:stop]
            epochs_data.append(epoch)
            stim_ids.append(code)

    return np.array(epochs_data), np.linspace(tmin, tmax, stop_offset - start_offset, endpoint=False), np.array(stim_ids)

# === Compute TFR with crop ===
def compute_tfr_array_morlet_cropped(epochs_array, time_vector, sfreq,
                                     freqs=np.linspace(4, 100, 50),
                                     n_cycles_ratio=0.5, target_timepoints=200):
    n_epochs, n_components, n_times = epochs_array.shape
    decim = max(1, n_times // target_timepoints)
    n_cycles = freqs * n_cycles_ratio

    power = tfr_array_morlet(
        epochs_array, sfreq=sfreq, freqs=freqs,
        n_cycles=n_cycles, output='power',
        decim=decim, n_jobs=1
    )

    time_vector_decim = time_vector[::decim]
    wavelet_lengths = n_cycles / freqs
    max_half_win = wavelet_lengths.max() / 2
    max_half_samples = int((max_half_win * sfreq) // decim)

    power_cropped = power[..., max_half_samples:-max_half_samples]
    times_cropped = time_vector_decim[max_half_samples:-max_half_samples]
    return power_cropped, freqs, times_cropped

# === Storage for all subjects ===
all_subject_ersps = {}
subject_means = []

# === Loop through all subjects ===
for subject_name in subject_names:
    print(f"\n➡️ Processing {subject_name}")

    vhdr_path = os.path.join(base_path, f'{subject_name}.vhdr')
    ica_path = os.path.join(base_path, f'gamma_ica_{subject_name}.fif')
    goodcomps_path = os.path.join(base_path, f'gamma_goodcomps_{subject_name}.npy')

    raw = mne.io.read_raw_brainvision(vhdr_path, preload=True)
    raw.drop_channels(raw.ch_names[-4:])
    raw_for_bad = raw.copy().filter(10., 100., fir_design='firwin')
    ssd = np.sum(np.diff(raw_for_bad.get_data(), axis=1) ** 2, axis=1)
    z = (ssd - np.mean(ssd)) / np.std(ssd)
    bad_indices = np.where(z > 1)[0]
    raw.info['bads'] = [raw.ch_names[i] for i in bad_indices]
    raw.interpolate_bads(reset_bads=True)
    raw.notch_filter(freqs=60., fir_design='firwin')

    ica = read_ica(ica_path)
    ica_sources = ica.get_sources(raw)
    sfreq = ica_sources.info['sfreq']
    good_components = np.load(goodcomps_path).tolist()

    events, _ = mne.events_from_annotations(raw)
    epochs_array, time_vector, stim_ids = extract_ica_epochs(
        ica_sources, events, trigger_codes, good_components, tmin_full, tmax_full
    )

    power, freqs_out, times = compute_tfr_array_morlet_cropped(
        epochs_array, time_vector, sfreq
    )

    crop_mask = np.logical_and(times >= tmin_crop, times <= tmax_crop)
    power = power[..., crop_mask]
    times = times[crop_mask]

    log_power = np.log(power + 1e-10)

    # Baseline correction
    baseline_mask = np.logical_and(times >= -0.5, times < 0)
    baseline_corrected = log_power.copy()
    for trial in range(log_power.shape[0]):
        for comp in range(log_power.shape[1]):
            baseline = log_power[trial, comp][:, baseline_mask].mean(axis=1, keepdims=True)
            baseline_corrected[trial, comp] -= baseline

    all_subject_ersps[subject_name] = {
        'ersp': baseline_corrected.astype(np.float32),
        'stim_ids': stim_ids,
        'times': times,
        'freqs': freqs_out,
        'good_components': good_components,
    }

    # Compute overall mean ERSP (for subplot)
    mean_ersp = baseline_corrected.mean(axis=(0, 1))  # mean over trials and components
    subject_means.append(mean_ersp)

# === Save all subject data ===
np.savez_compressed(os.path.join(base_path, 'all_subject_ersps.npz'), **all_subject_ersps)
print("\n💾 Saved all_subject_ersps.npz")

# === Plot subject-wise mean ERSPs ===
n_subjects = len(subject_means)
n_cols = 6
n_rows = int(np.ceil(n_subjects / n_cols))

fig, axes = plt.subplots(n_rows, n_cols, figsize=(3*n_cols, 2.5*n_rows), sharex=True, sharey=True)
axes = axes.flatten()
extent = [times[0], times[-1], freqs_out[0], freqs_out[-1]]
vmin, vmax = -1, 0.5

for i, mean_ersp in enumerate(subject_means):
    ax = axes[i]
    im = ax.imshow(mean_ersp, aspect='auto', origin='lower',
                   extent=extent, cmap='jet', vmin=vmin, vmax=vmax)
    ax.set_title(subject_names[i], fontsize=9)
    ax.axvline(x=0, color='k', linestyle='--', linewidth=0.5)
    ax.axvline(x=3, color='k', linestyle='--', linewidth=0.5)
    ax.set_xticks([]); ax.set_yticks([])

# Hide unused subplots
for j in range(i+1, len(axes)):
    axes[j].axis('off')

fig.suptitle("Mean ERSP (log power) per Subject", fontsize=14)
fig.colorbar(im, ax=axes, fraction=0.02, pad=0.01, label='Log Power (baseline corrected)')
plt.tight_layout()
plt.show()





# === Compute and Plot Mean ERSP per Stimulus Type Across All Subjects ===
unique_stims = sorted(set(np.concatenate([v['stim_ids'] for v in all_subject_ersps.values()])))
print(f"\n📊 Plotting mean ERSP per stimulus type: {unique_stims}")

# Storage for each stim type
stim_ersp_dict = {stim: [] for stim in unique_stims}

# Aggregate ERSPs by stimulus
for subj_data in all_subject_ersps.values():
    ersp = subj_data['ersp']  # shape: (n_trials, n_components, n_freqs, n_times)
    stim_ids = subj_data['stim_ids']
    for stim in unique_stims:
        stim_mask = (stim_ids == stim)
        if np.any(stim_mask):
            # Mean over trials for this stimulus in this subject, then mean over components
            stim_ersp = ersp[stim_mask].mean(axis=0).mean(axis=0)  # shape: (n_freqs, n_times)
            stim_ersp_dict[stim].append(stim_ersp)

# Compute global mean ERSP for each stimulus type
stim_means = {stim: np.mean(stacks, axis=0) for stim, stacks in stim_ersp_dict.items() if len(stacks) > 0}

# Plot
n_stims = len(stim_means)
n_cols = 6
n_rows = int(np.ceil(n_stims / n_cols))

fig, axes = plt.subplots(n_rows, n_cols, figsize=(3*n_cols, 2.5*n_rows), sharex=True, sharey=True)
axes = axes.flatten()

for i, stim in enumerate(stim_means.keys()):
    ax = axes[i]
    im = ax.imshow(stim_means[stim], aspect='auto', origin='lower',
                   extent=extent, cmap='jet', vmin=-.5, vmax=0.25)
    ax.set_title(f"Stim {stim}", fontsize=9)
    ax.axvline(x=0, color='k', linestyle='--', linewidth=0.5)
    ax.axvline(x=3, color='k', linestyle='--', linewidth=0.5)
    ax.set_xticks([]); ax.set_yticks([])

# Hide unused subplots
for j in range(i+1, len(axes)):
    axes[j].axis('off')

fig.suptitle("Average ERSP per Stimulus Type (All Subjects)", fontsize=14)
fig.colorbar(im, ax=axes, fraction=0.02, pad=0.01, label='Log Power (baseline corrected)')
plt.tight_layout()
plt.show()
