import os
import mne
import numpy as np
import matplotlib.pyplot as plt
from mne.preprocessing import read_ica
from mne.time_frequency import tfr_array_morlet

# === Subject-specific settings ===
subject_name = "shahin.visual"
base_path = fr'C:/shared/sanaz_eeg/raw'
vhdr_path = os.path.join(base_path, f'{subject_name}.vhdr')
ica_path = os.path.join(base_path, f'gamma_ica_{subject_name}.fif')
goodcomps_path = os.path.join(base_path, f'gamma_goodcomps_{subject_name}.npy')

# === Load raw EEG ===
raw = mne.io.read_raw_brainvision(vhdr_path, preload=True)
raw.drop_channels(raw.ch_names[-4:])  # Drop EOG/EMG/etc.

# === Detect and interpolate bad channels ===
raw_for_bad = raw.copy().filter(10., 100., fir_design='firwin')
ssd = np.sum(np.diff(raw_for_bad.get_data(), axis=1) ** 2, axis=1)
z = (ssd - np.mean(ssd)) / np.std(ssd)
bad_indices = np.where(z > 1)[0]
bad_channels = [raw.ch_names[i] for i in bad_indices]
raw.info['bads'] = bad_channels

if bad_channels:
    print(f"Interpolating bad channels (z>1): {bad_channels}")
    raw.interpolate_bads(reset_bads=True)
else:
    print("No bad channels detected.")

# === Apply 60 Hz notch filter ===
raw.notch_filter(freqs=60., fir_design='firwin')

# === Load ICA ===
ica = read_ica(ica_path)
ica_sources = ica.get_sources(raw)
sfreq = ica_sources.info['sfreq']

# === Load good components from file ===
good_components = np.load(goodcomps_path).tolist()
print(f"✅ Loaded good components: {good_components}")

# === Define events and epoch window ===
trigger_codes = list(range(1, 23)) + list(range(41, 57))
tmin_crop, tmax_crop = -1.0, 4.0
pad_buffer = 0.6
tmin_full = tmin_crop - pad_buffer
tmax_full = tmax_crop + pad_buffer

events, _ = mne.events_from_annotations(raw)
selected_events = [ev for ev in events if ev[2] in trigger_codes]

# === Extract epochs from ICA sources — only good components ===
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

    epochs_array = np.array(epochs_data)
    time_vector = np.linspace(tmin, tmax, stop_offset - start_offset, endpoint=False)
    return epochs_array, time_vector, np.array(stim_ids)

epochs_array, time_vector, stim_ids = extract_ica_epochs(
    ica_sources, selected_events, trigger_codes, good_components, tmin_full, tmax_full
)

# === Compute TFR (Time–Frequency) ===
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

    if power.shape[-1] <= 2 * max_half_samples:
        print("⚠️ Skipping wavelet crop (too few timepoints)")
        return power, freqs, time_vector_decim

    power_cropped = power[..., max_half_samples:-max_half_samples]
    times_cropped = time_vector_decim[max_half_samples:-max_half_samples]

    return power_cropped, freqs, times_cropped

power, freqs_out, times = compute_tfr_array_morlet_cropped(
    epochs_array, time_vector, sfreq
)

# === Crop to original target window ===
crop_mask = np.logical_and(times >= tmin_crop + 1e-6, times <= tmax_crop - 1e-6)
power = power[..., crop_mask]
times = times[crop_mask]

# === Log-transform ===
log_power = np.log(power + 1e-10)

# === Baseline correction using only -0.5 to 0.0 seconds ===
baseline_mask = np.logical_and(times >= -0.5 + 1e-6, times < 0 - 1e-6)
baseline_corrected = log_power.copy()

for trial in range(log_power.shape[0]):
    for comp in range(log_power.shape[1]):
        baseline = log_power[trial, comp][:, baseline_mask].mean(axis=1, keepdims=True)
        baseline_corrected[trial, comp] -= baseline

# === Plot all single trials grouped by stimulus code ===
unique_stims = np.unique(stim_ids)
for stim_code in unique_stims:
    stim_mask = stim_ids == stim_code
    if not np.any(stim_mask):
        continue

    trials = baseline_corrected[stim_mask]  # shape: (n_trials, n_comps, freqs, times)
    n_trials = trials.shape[0]
    print(f"📊 Stimulus {stim_code} → {n_trials} trials")

    # === Compute square-ish grid size ===
    n_cols = int(np.ceil(np.sqrt(n_trials)))
    n_rows = int(np.ceil(n_trials / n_cols))

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3 * n_cols, 2.5 * n_rows),
                             sharex=True, sharey=True)
    axes = axes.flatten()

    extent = [times[0], times[-1], freqs_out[0], freqs_out[-1]]
    vmin, vmax = -1.5, 1.5

    for i in range(n_trials):
        ax = axes[i]
        single_ersp = trials[i].mean(axis=0)  # avg over good components
        im = ax.imshow(single_ersp, aspect='auto', origin='lower',
                       extent=extent, cmap='jet', vmin=vmin, vmax=vmax)
        ax.set_title(f"Trial {i+1}", fontsize=8)
        ax.axvline(x=0, color='k', linestyle='--', linewidth=0.8)
        ax.axvline(x=3, color='k', linestyle='--', linewidth=0.8)
        ax.set_xticks([])
        ax.set_yticks([])

    # Hide any unused axes
    for j in range(n_trials, len(axes)):
        axes[j].axis('off')

    fig.suptitle(f"Single-Trial ERSPs for Stimulus {stim_code}", fontsize=14)
    fig.colorbar(im, ax=axes, fraction=0.02, pad=0.01, label='Log Power (baseline corrected)')
    plt.tight_layout()
    plt.show()
