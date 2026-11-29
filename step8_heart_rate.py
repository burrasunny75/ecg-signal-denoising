import wfdb
import matplotlib.pyplot as plt
from scipy.signal import find_peaks
import numpy as np

# Load ECG record
record = wfdb.rdrecord("100", pn_dir="mitdb")
ecg = record.p_signal[:, 0]
fs = record.fs  # Sampling frequency (360 Hz)

# Detect R-peaks
peaks, _ = find_peaks(ecg, height=0.5, distance=150)

# Calculate RR intervals (seconds)
rr_intervals = np.diff(peaks) / fs

# Calculate Heart Rate (BPM)
heart_rate = 60 / rr_intervals
average_hr = np.mean(heart_rate)

print("========== Heart Rate Analysis ==========")
print(f"Total R-Peaks Detected : {len(peaks)}")
print(f"Average Heart Rate     : {average_hr:.2f} BPM")

# Plot ECG with R-peaks
plt.figure(figsize=(14,5))
plt.plot(ecg[:3000], label="ECG Signal")

valid_peaks = peaks[peaks < 3000]
plt.plot(valid_peaks, ecg[valid_peaks], "ro", label="R-Peaks")

plt.title("ECG Signal with Detected R-Peaks")
plt.xlabel("Samples")
plt.ylabel("Amplitude (mV)")
plt.legend()
plt.grid(True)

plt.show()