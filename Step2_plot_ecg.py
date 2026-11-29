import wfdb
import matplotlib.pyplot as plt

# Load ECG record
record = wfdb.rdrecord("100", pn_dir="mitdb")

# Get first ECG channel
ecg = record.p_signal[:, 0]

# Plot first 2000 samples
plt.figure(figsize=(12,4))
plt.plot(ecg[:2000])
plt.title("Original ECG Signal")
plt.xlabel("Samples")
plt.ylabel("Amplitude (mV)")
plt.grid(True)

plt.show()