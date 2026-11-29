import wfdb
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt
import pywt
import numpy as np
from filterpy.kalman import KalmanFilter

# Load ECG
record = wfdb.rdrecord("100", pn_dir="mitdb")
ecg = record.p_signal[:, 0]

# Butterworth Filter
fs = 360
b, a = butter(4, 40/(fs/2), btype='low')
filtered = filtfilt(b, a, ecg)

# Wavelet Denoising
coeffs = pywt.wavedec(filtered, 'db4', level=5)
threshold = np.sqrt(2 * np.log(len(filtered)))
coeffs[1:] = [pywt.threshold(c, threshold, mode='soft') for c in coeffs[1:]]
wavelet = pywt.waverec(coeffs, 'db4')

# Kalman Filter
kf = KalmanFilter(dim_x=1, dim_z=1)

kf.x = np.array([[0.]])
kf.F = np.array([[1.]])
kf.H = np.array([[1.]])
kf.P *= 1000
kf.R = 5
kf.Q = 0.01

kalman_output = []

for value in wavelet:
    kf.predict()
    kf.update(value)
    kalman_output.append(kf.x[0, 0])

# Plot
plt.figure(figsize=(12,10))

plt.subplot(4,1,1)
plt.plot(ecg[:2000])
plt.title("Original ECG")

plt.subplot(4,1,2)
plt.plot(filtered[:2000])
plt.title("Butterworth Filter")

plt.subplot(4,1,3)
plt.plot(wavelet[:2000])
plt.title("Wavelet Denoising")

plt.subplot(4,1,4)
plt.plot(kalman_output[:2000])
plt.title("Kalman Filter Output")

plt.tight_layout()
plt.show()