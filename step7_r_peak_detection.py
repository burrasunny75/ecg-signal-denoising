import wfdb
import matplotlib.pyplot as plt
from scipy.signal import find_peaks

# Load ECG record
record = wfdb.rdrecord('100', pn_dir='mitdb')
ecg = record.p_signal[:, 0]

# Detect R-peaks
peaks, properties = find_peaks(
    ecg,
    height=0.5,      # Minimum peak height
    distance=150     # Minimum distance between peaks
)

# Plot ECG with detected R-peaks
plt.figure(figsize=(14,5))
plt.plot(ecg[:3000], label='ECG Signal')

# Show only peaks within first 3000 samples
valid_peaks = peaks[peaks < 3000]

plt.plot(
    valid_peaks,
    ecg[valid_peaks],
    'ro',
    label='R-Peaks'
)

plt.title('ECG Signal with Detected R-Peaks')
plt.xlabel('Samples')
plt.ylabel('Amplitude (mV)')
plt.legend()
plt.grid(True)

plt.show()

print('Total R-Peaks detected:', len(peaks))