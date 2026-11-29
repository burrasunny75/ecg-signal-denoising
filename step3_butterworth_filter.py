import wfdb
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt

# Load ECG record
record = wfdb.rdrecord("100", pn_dir="mitdb")
ecg = record.p_signal[:, 0]

# Sampling frequency
fs = 360

# Butterworth Low-pass Filter
cutoff = 40  # Hz
order = 4

b, a = butter(order, cutoff / (fs / 2), btype='low')
filtered_ecg = filtfilt(b, a, ecg)

# Plot original and filtered ECG
plt.figure(figsize=(12, 6))

plt.subplot(2, 1, 1)
plt.plot(ecg[:2000])
plt.title("Original ECG Signal")
plt.xlabel("Samples")
plt.ylabel("Amplitude (mV)")
plt.grid(True)

plt.subplot(2, 1, 2)
plt.plot(filtered_ecg[:2000])
plt.title("Butterworth Filtered ECG Signal")
plt.xlabel("Samples")
plt.ylabel("Amplitude (mV)")
plt.grid(True)

plt.tight_layout()
plt.show()