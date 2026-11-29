import wfdb
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt
import pywt
import numpy as np

# Load ECG record
record = wfdb.rdrecord("100", pn_dir="mitdb")
ecg = record.p_signal[:, 0]

# Butterworth Low-pass Filter
fs = 360
cutoff = 40

b, a = butter(4, cutoff/(fs/2), btype='low')
filtered_ecg = filtfilt(b, a, ecg)

# Wavelet Denoising
coeffs = pywt.wavedec(filtered_ecg, 'db4', level=5)

threshold = np.sqrt(2 * np.log(len(filtered_ecg)))

coeffs[1:] = [pywt.threshold(c, threshold, mode='soft') for c in coeffs[1:]]

denoised_ecg = pywt.waverec(coeffs, 'db4')

# Plot Results
plt.figure(figsize=(12,8))

plt.subplot(3,1,1)
plt.plot(ecg[:2000])
plt.title("Original ECG Signal")
plt.grid(True)

plt.subplot(3,1,2)
plt.plot(filtered_ecg[:2000])
plt.title("Butterworth Filtered ECG")
plt.grid(True)

plt.subplot(3,1,3)
plt.plot(denoised_ecg[:2000])
plt.title("Wavelet Denoised ECG")
plt.grid(True)

plt.tight_layout()
plt.show()