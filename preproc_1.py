import os
import glob
import mne
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import welch
from mne.time_frequency import tfr_array_morlet
import picard

print("Using Picard version:", picard.__version__)

# === Parameters ===
raw_dir = r'C:/shared/sanaz_eeg/raw'
tmin, tmax = -1.0, 4.0
trigger_codes = list(range(1, 23)) + list(range(41, 57))
sf_triggers = list(range(41, 57))
n_components = 60

# === Helper functions ===
def extract_ica_epochs(ica_sources, events, trigger_codes, tmin=-1, tmax=4):
    sfreq = ica_sources.info['sfreq']
    start_offset = int(tmin * sfreq)
    stop_offset = int(tmax * sfreq)
    selected_events = [ev for ev in events if ev[2] in trigger_codes]
    epochs_data = []
    data = ica_sources.get_data()
    for onset, _, _ in selected_events:
        start = onset + start_offset
        stop = onset + stop_offset
        if start >= 0 and stop < data.shape[1]:
            epoch = data[:, start:stop]
            epochs_data.append(epoch)
    epochs_data = np.array(epochs_data)
    n_times = stop_offset - start_offset
    time_vector = np.linspace(tmin, tmax, n_times, endpoint=False)
    return epochs_data, time_vector

def compute_tfr_array_morlet_cropped(epochs_array, time_vector, sfreq, freqs=np.linspace(4, 100, 50),
                                     n_cycles_ratio=0.5, target_timepoints=200):
    n_epochs, n_components, n_times = epochs_array.shape
    decim = max(1, n_times // target_timepoints)
    n_cycles = freqs * n_cycles_ratio
    power = tfr_array_morlet(epochs_array, sfreq=sfreq, freqs=freqs,
                              n_cycles=n_cycles, output='power',
                              decim=decim, n_jobs=1)
    time_vector_decim = time_vector[::decim]
    wavelet_lengths = n_cycles / freqs
    max_half_samples = int((wavelet_lengths.max() / 2 * sfreq) // decim)
    power_cropped = power[..., max_half_samples:-max_half_samples]
    times_cropped = time_vector_decim[max_half_samples:-max_half_samples]
    return power_cropped, freqs, times_cropped

# === Process all .vhdr files ===
vhdr_files = glob.glob(os.path.join(raw_dir, '*.vhdr'))

for vhdr_path in vhdr_files:
    print(vhdr_path)
    
    try:
        base = os.path.basename(vhdr_path)
        prefix = os.path.splitext(base)[0]
        print(f"\nProcessing: {prefix}")

        # Load raw
        raw = mne.io.read_raw_brainvision(vhdr_path, preload=True)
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

        raw.notch_filter(freqs=60., fir_design='firwin')
        raw_ica = raw.copy().filter(1., 100., fir_design='firwin')
        raw_ica.resample(200, npad="auto")

        # Extract epochs manually
        events, _ = mne.events_from_annotations(raw_ica)
        sfreq = raw_ica.info['sfreq']
        start_offset = int(tmin * sfreq)
        stop_offset = int(tmax * sfreq)
        selected_events = [ev for ev in events if ev[2] in trigger_codes]
        epochs_list = []
        for onset, _, _ in selected_events:
            start = onset + start_offset
            stop = onset + stop_offset
            if start >= 0 and stop < raw_ica.n_times:
                epochs_list.append(raw_ica.get_data(start=start, stop=stop))
        if not epochs_list:
            print("No epochs found. Skipping.")
            continue
        concatenated_data = np.concatenate(epochs_list, axis=1)
        ica_raw = mne.io.RawArray(concatenated_data, raw_ica.info)

        ica = mne.preprocessing.ICA(
            n_components=60,
            method='picard',
            max_iter=500,
            fit_params=dict(extended=True),
            verbose=True  # enables logging output
        )
        ica.fit(ica_raw)        

        # Save ICA weights
        ica_outfile = os.path.join(raw_dir, f'full_ica_{prefix}.fif')
        ica.save(ica_outfile)
        print(f"Saved ICA to {ica_outfile}")

    except Exception as e:
        print(f"Error processing {vhdr_path}: {e}")
