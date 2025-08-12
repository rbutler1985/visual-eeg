import os
import numpy as np
import matplotlib.pyplot as plt
from glob import glob
import mne
from mne.preprocessing import read_ica
from scipy.interpolate import Rbf
import math

# === Parameters ===
base_path = r'C:/shared/sanaz_eeg/raw'
trigger_codes = list(range(1, 23)) + list(range(41, 57))
tmin, tmax = -0.5, 3.5
baseline = (-0.5, 0)
stimulus = (0, 3.0)

# === Find all subjects ===
goodcomps_files = glob(os.path.join(base_path, 'full_goodcomps_*.npy'))
subject_names = [os.path.basename(f).replace('full_goodcomps_', '').replace('.npy', '') for f in goodcomps_files]
print(f"🧠 Found {len(subject_names)} subjects: {subject_names}")

for subject_name in subject_names:
    print(f"\n➡️ Processing {subject_name}")

    vhdr_path = os.path.join(base_path, f'{subject_name}.vhdr')
    ica_path = os.path.join(base_path, f'gamma_ica_{subject_name}.fif')
    goodcomps_path = os.path.join(base_path, f'full_goodcomps_{subject_name}.npy')

    raw = mne.io.read_raw_brainvision(vhdr_path, preload=True)
    raw.drop_channels(raw.ch_names[-4:])

    # Detect and interpolate bad channels
    raw_for_bad = raw.copy().filter(10., 100., fir_design='firwin')
    ssd = np.sum(np.diff(raw_for_bad.get_data(), axis=1) ** 2, axis=1)
    z = (ssd - np.mean(ssd)) / np.std(ssd)
    bad_indices = np.where(z > 1)[0]
    raw.info['bads'] = [raw.ch_names[i] for i in bad_indices]
    raw.interpolate_bads(reset_bads=True)
    raw.notch_filter(freqs=60., fir_design='firwin')

    # Apply ICA
    ica = read_ica(ica_path)
    good_comps = np.load(goodcomps_path).tolist()
    all_comps = list(range(len(ica.mixing_matrix_)))
    ica.exclude = list(set(all_comps) - set(good_comps))
    raw_clean = ica.apply(raw.copy())

    # Set montage
    raw.set_montage(mne.channels.make_standard_montage('standard_1020'))

    # Epoch
    events, _ = mne.events_from_annotations(raw_clean)
    epochs = mne.Epochs(raw_clean, events, event_id=None, tmin=tmin, tmax=tmax,
                        event_repeated='merge', baseline=None, preload=True)

    alpha_epochs = epochs.copy().filter(8., 13., fir_design='firwin')
    gamma_epochs = epochs.copy().filter(40., 80., fir_design='firwin')

    stim_ids = epochs.events[:, 2]
    unique_stims = sorted(np.unique(stim_ids))
    ch_names = epochs.info['ch_names']
    n_channels = len(ch_names)

    alpha_mat = np.zeros((n_channels, len(unique_stims)))
    gamma_mat = np.zeros((n_channels, len(unique_stims)))
    alpha_trials = []
    gamma_trials = []

    sfreq = alpha_epochs.info['sfreq']
    times = alpha_epochs.times
    stim_mask = (times >= stimulus[0]) & (times <= stimulus[1])
    base_mask = (times >= baseline[0]) & (times < baseline[1])

    for i_stim, stim in enumerate(unique_stims):
        mask = stim_ids == stim
        a_data = alpha_epochs.get_data()[mask]
        g_data = gamma_epochs.get_data()[mask]

        a_pow = a_data ** 2
        g_pow = g_data ** 2

        a_diff = a_pow[:, :, stim_mask].mean(axis=2) - a_pow[:, :, base_mask].mean(axis=2)
        g_diff = g_pow[:, :, stim_mask].mean(axis=2) - g_pow[:, :, base_mask].mean(axis=2)

        alpha_mat[:, i_stim] = a_diff.mean(axis=0)
        gamma_mat[:, i_stim] = g_diff.mean(axis=0)

        alpha_trials.append(a_diff.transpose(1, 0))  # (channels x trials)
        gamma_trials.append(g_diff.transpose(1, 0))
        # Ensure object array where each item is an (electrodes x trials) array
        alpha_obj = np.empty(len(alpha_trials), dtype=object)
        gamma_obj = np.empty(len(gamma_trials), dtype=object)
        for i in range(len(alpha_trials)):
            alpha_obj[i] = alpha_trials[i]
            gamma_obj[i] = gamma_trials[i]
        
        np.save(os.path.join(base_path, f'alpha_trials_{subject_name}.npy'), alpha_obj)
        np.save(os.path.join(base_path, f'gamma_trials_{subject_name}.npy'), gamma_obj)

    print(f"✅ Saved alpha and gamma trial data for {subject_name}")

    # === Gamma topoplots ===
    remove_chs = {'TP9', 'TP10', 'Iz', 'T7', 'T8', 'FT9', 'FT10'}
    keep_idx = [i for i, ch in enumerate(ch_names) if ch not in remove_chs]
    gamma_mat_filt = gamma_mat[keep_idx, :]
    ch_names_filt = [ch_names[i] for i in keep_idx]
    locs3d = np.array([raw.info['chs'][i]['loc'][:3] for i in keep_idx])

    x, y, z = locs3d[:, 0], locs3d[:, 1], locs3d[:, 2]
    r = np.linalg.norm(locs3d, axis=1)
    theta = np.arctan2(y, x)
    phi = np.arccos(z / r)
    x_flat = phi * np.cos(theta)
    y_flat = phi * np.sin(theta)
    locs2d = np.stack((x_flat, y_flat), axis=1)
    locs2d /= np.max(np.linalg.norm(locs2d, axis=1))

    grid_extent = 1.2
    gx, gy = np.mgrid[-grid_extent:grid_extent:100j, -grid_extent:grid_extent:100j]
    grid_r = np.sqrt(gx**2 + gy**2)
    circle_mask = grid_r <= 1.0

    n_stims = len(unique_stims)
    n_cols = 6
    n_rows = math.ceil(n_stims / n_cols)

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 3, n_rows * 3))
    axes = axes.flatten()

    vmin = np.nanmin(gamma_mat_filt)
    vmax = np.nanmax(gamma_mat_filt)

    for i_stim, stim in enumerate(unique_stims):
        g_vals = gamma_mat_filt[:, i_stim]
        rbf = Rbf(locs2d[:, 0], locs2d[:, 1], g_vals, function='multiquadric', smooth=0.1)
        interp_vals = rbf(gx, gy)
        interp_vals[~circle_mask] = np.nan
        interp_vals = np.clip(interp_vals, vmin, vmax)

        ax = axes[i_stim]
        im = ax.imshow(interp_vals.T, origin='lower',
                       extent=(-grid_extent, grid_extent, -grid_extent, grid_extent),
                       cmap='plasma', vmin=vmin, vmax=vmax)
        ax.contour(gx, gy, interp_vals, levels=8, colors='k', linewidths=0.5)
        ax.set_title(f'Stim {stim}', fontsize=9)
        ax.axis('off')
        for (xx, yy) in locs2d:
            ax.plot(xx, yy, 'ko', markersize=2)

    for i in range(n_stims, len(axes)):
        axes[i].axis('off')

    fig.suptitle(f'{subject_name} – Gamma Topoplots (Stimulus – Baseline)', fontsize=16)
    cbar = fig.colorbar(im, ax=axes, orientation='vertical', fraction=0.015, pad=0.02)
    cbar.set_label('Gamma Power Δ', fontsize=10)

    plt.tight_layout()
    plt.subplots_adjust(top=0.93)
    plt.show()
