import os
import mne
import numpy as np
import matplotlib.pyplot as plt
from mne.preprocessing import read_ica
from mne.time_frequency import tfr_array_morlet

# === Subject-specific settings ===
subject_name = "aboubakar.visual"
vhdr_path = fr'C:/shared/sanaz_eeg/raw/{subject_name}.vhdr'
ica_path = os.path.join(os.path.dirname(vhdr_path), f"full_ica_{subject_name}.fif")

# === Load raw EEG ===
raw = mne.io.read_raw_brainvision(vhdr_path, preload=True)

# === Drop last 4 channels (EOG, EMG, etc.) ===
raw.drop_channels(raw.ch_names[-4:])
# === Find bad channels using 10–100 Hz filtered SSD z-score ===
raw_for_bad = raw.copy().filter(10., 100., fir_design='firwin')
data = raw_for_bad.get_data()
ssd = np.sum(np.diff(data, axis=1) ** 2, axis=1)
z_ssd = (ssd - np.mean(ssd)) / np.std(ssd)

# Identify bad channels (z > 1)
bad_indices = np.where(z_ssd > 1)[0]
bad_channels = [raw.ch_names[i] for i in bad_indices]
raw.info['bads'] = bad_channels

if bad_channels:
    print(f"Interpolating bad channels (z>1): {bad_channels}")
    raw.interpolate_bads(reset_bads=True)
else:
    print("No bad channels detected.")
# === Apply 60 Hz notch filter ===
raw.notch_filter(freqs=60., fir_design='firwin')

# === Load ICA solution ===
ica = read_ica(ica_path)
ica_sources = ica.get_sources(raw)  # apply ICA to raw
sfreq = ica_sources.info['sfreq']

# === Define triggers and epoch window ===
trigger_codes = list(range(1, 23)) + list(range(41, 57))
tmin, tmax = -1.0, 4.0
start_offset = int(tmin * sfreq)
stop_offset = int(tmax * sfreq)

# === Get events from raw ===
events, _ = mne.events_from_annotations(raw)
selected_events = [ev for ev in events if ev[2] in trigger_codes]

# === Extract epochs from ICA sources ===
def extract_ica_epochs(ica_sources, events, trigger_codes, tmin=-1, tmax=4):
    sfreq = ica_sources.info['sfreq']
    start_offset = int(tmin * sfreq)
    stop_offset = int(tmax * sfreq)
    n_components = len(ica_sources.ch_names)

    selected_events = [ev for ev in events if ev[2] in trigger_codes]
    data = ica_sources.get_data()

    epochs_data = []
    for onset, _, _ in selected_events:
        start = onset + start_offset
        stop = onset + stop_offset
        if start >= 0 and stop < data.shape[1]:
            epoch = data[:, start:stop]
            epochs_data.append(epoch)

    epochs_array = np.array(epochs_data)
    time_vector = np.linspace(tmin, tmax, stop_offset - start_offset, endpoint=False)
    return epochs_array, time_vector

epochs_array, time_vector = extract_ica_epochs(ica_sources, events, trigger_codes, tmin, tmax)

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

    power_cropped = power[..., max_half_samples:-max_half_samples]
    times_cropped = time_vector_decim[max_half_samples:-max_half_samples]

    return power_cropped, freqs, times_cropped

power, freqs_out, times = compute_tfr_array_morlet_cropped(
    epochs_array, time_vector, sfreq
)

# === Trim time and frequency edges to remove wavelet edge artifacts ===
time_mask = np.ones(len(times), dtype=bool)
time_mask[:2] = False
time_mask[-2:] = False
freq_mask = np.ones(len(freqs_out), dtype=bool)

power = power[:, :, freq_mask][:, :, :, time_mask]
times = times[time_mask]
freqs_out = freqs_out[freq_mask]

# === Log-transform ===
log_power = np.log(power + 1e-10)


# === Baseline correction (pre-stim < 0) ===
baseline_mask = times < 0
baseline_corrected = log_power.copy()

for trial in range(log_power.shape[0]):
    for comp in range(log_power.shape[1]):
        current_data = log_power[trial, comp]  # shape: (n_freqs, n_times)
        baseline_segment = current_data[:, baseline_mask]  # (n_freqs, baseline_timepoints)
        baseline_mean = np.mean(baseline_segment, axis=1, keepdims=True)  # (n_freqs, 1)
        baseline_corrected[trial, comp] -= baseline_mean


# === Mean ERSP across trials ===
mean_ersp = baseline_corrected.mean(axis=0)  # shape: (n_components, n_freqs, n_times)

# === Plot ===
dt = times[1] - times[0]
df = freqs_out[1] - freqs_out[0]
extent = [times[0] - dt / 2, times[-1] + dt / 2, freqs_out[0] - df / 2, freqs_out[-1] + df / 2]

# === Plot mean ERSP per component with updated constraints ===
# Trim time and frequency ranges
time_mask = np.ones(len(times), dtype=bool)
time_mask[:2] = False
time_mask[-2:] = False

freq_mask = np.ones(len(freqs_out), dtype=bool)

trimmed_ersp = mean_ersp[:, freq_mask][:, :, time_mask]
trimmed_times = times[time_mask]
trimmed_freqs = freqs_out[freq_mask]

dt = trimmed_times[1] - trimmed_times[0]
df = trimmed_freqs[1] - trimmed_freqs[0]
extent = [
    trimmed_times[0] - dt / 2,
    trimmed_times[-1] + dt / 2,
    trimmed_freqs[0] - df / 2,
    trimmed_freqs[-1] + df / 2,
]

fig, axes = plt.subplots(6, 10, figsize=(20, 12), constrained_layout=True)
xticks = np.linspace(trimmed_times[0], trimmed_times[-1], 5)
yticks = np.round(np.linspace(freqs_out[0], freqs_out[-1], 6)).astype(int)

for i in range(60):
    ax = axes[i // 10, i % 10]
    data = trimmed_ersp[i]
    vmin, vmax = -0.5,0.25
    im = ax.imshow(data, aspect='auto', origin='lower',
                   extent=extent, cmap='jet', vmin=vmin, vmax=vmax)
    ax.set_title(f'Index {i}', fontsize=8)
    ax.set_xticks(xticks)
    ax.set_yticks(yticks)

    ax.axvline(x=0, color='k', linestyle='--', linewidth=0.8)
    ax.axvline(x=3, color='k', linestyle='--', linewidth=0.8)

    if i // 10 == 5:
        ax.set_xlabel("Time (s)", fontsize=7)
    if i % 10 == 0:
        ax.set_ylabel("Freq (Hz)", fontsize=7)

fig.colorbar(im, ax=axes[:, -1], fraction=0.015, pad=0.04, label='log Power (baseline corrected)')
plt.suptitle("ERSP (30–100 Hz, middle time points only) per Component Index", fontsize=14)
plt.show()



from scipy.interpolate import griddata

# === Get ICA weight matrix: shape (n_channels, n_components) ===
ica_weights = ica.get_components()
ica_ch_names = ica.ch_names  # length = 63

print(f"ICA weights shape: {ica_weights.shape}")
print(f"ICA channel count: {len(ica_ch_names)}")

# === Get montage positions ===
montage = raw.get_montage()
pos_dict = montage.get_positions()['ch_pos']

# Get valid channel indices and positions
valid_indices = []
xy = []
for i, ch in enumerate(ica_ch_names):
    if ch in pos_dict:
        valid_indices.append(i)
        xy.append(pos_dict[ch][:2])
    else:
        print(f"❌ No position for: {ch}")

xy = np.array(xy)  # shape: (n_valid_channels, 2)

# Normalize to [0, 1]
x, y = xy[:, 0], xy[:, 1]
x = (x - x.min()) / (x.max() - x.min())
y = (y - y.min()) / (y.max() - y.min())
xy_norm = np.column_stack([x, y])

# Interpolation grid
grid_x, grid_y = np.mgrid[0:1:100j, 0:1:100j]

# === Plot ICA component topoplots ===
fig, axes = plt.subplots(6, 10, figsize=(20, 12), constrained_layout=True)
for i in range(ica_weights.shape[1]):  # 60 components
    ax = axes[i // 10, i % 10]
    weights = ica_weights[valid_indices, i]  # weights for component i
    z = griddata(xy_norm, weights, (grid_x, grid_y), method='cubic', fill_value=np.nan)
    im = ax.imshow(z.T, origin='lower', cmap='RdBu_r', interpolation='bilinear')
    ax.set_title(f'Comp {i}', fontsize=8)
    ax.axis('off')

fig.colorbar(im, ax=axes[:, -1], fraction=0.015, pad=0.04, label='ICA Weight')
plt.suptitle("ICA Component Topographic Maps (custom)", fontsize=14)
plt.show()






















# === Define good components manually ===
good_components = [23,27,39,49]  # 🔧 <-- Set your chosen component indices here

# === Extract event labels for each epoch ===
stim_ids = np.array([ev[2] for ev in selected_events])
unique_stims = sorted(set(stim_ids))
# Adjust subplot grid size
n_stims = len(unique_stims)
n_cols = 6
n_rows = int(np.ceil(n_stims / n_cols))
fig, axes = plt.subplots(n_rows, n_cols, figsize=(18, 3 * n_rows), constrained_layout=True)
axes = axes.flatten()

# Fix extent for correct frequency display
extent = [times[0], times[-1], freqs_out[0], freqs_out[-1]]
vmin, vmax = -1, .5
xticks = np.linspace(times[0], times[-1], 5)
yticks = [5, 10, 20, 40, 80]

for i, stim in enumerate(unique_stims):
    if i >= len(axes):
        print(f"Skipping stim {stim} (not enough subplots)")
        break
    ax = axes[i]
    stim_mask = stim_ids == stim
    if not np.any(stim_mask):
        ax.set_title(f"Stim {stim} (no data)", fontsize=9)
        ax.axis("off")
        continue

    mean_stim_ersp = baseline_corrected[stim_mask][:, good_components].mean(axis=(0, 1))  # shape: (freqs, times)
    im = ax.imshow(mean_stim_ersp, aspect='auto', origin='lower',
                   extent=extent, cmap='jet', vmin=vmin, vmax=vmax)
    ax.set_title(f"Stim {stim}", fontsize=9)
    ax.axvline(x=0, color='k', linestyle='--', linewidth=0.8)
    ax.axvline(x=3, color='k', linestyle='--', linewidth=0.8)
    ax.set_xticks(xticks)
    ax.set_yticks(yticks)
    if i % n_cols == 0:
        ax.set_ylabel("Freq (Hz)", fontsize=8)
    if i >= (n_rows - 1) * n_cols:
        ax.set_xlabel("Time (s)", fontsize=8)

fig.colorbar(im, ax=axes[-1], fraction=0.03, pad=0.04, label='log Power (baseline corrected)')
plt.suptitle(f"Mean ERSP (Good Components: {good_components}) per Stimulus", fontsize=14)
plt.show()


# === Save selected good components ===
goodcomps_path = os.path.join(os.path.dirname(ica_path), f"full_goodcomps_{subject_name}.npy")
np.save(goodcomps_path, np.array(good_components))
print(f"✅ Saved good components to: {goodcomps_path}")













