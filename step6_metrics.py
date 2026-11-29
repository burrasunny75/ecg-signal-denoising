import wfdb
import numpy as np
import pywt
from scipy.signal import butter, filtfilt
from filterpy.kalman import KalmanFilter
from sklearn.metrics import mean_squared_error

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

kalman = []

for value in wavelet:
    kf.predict()
    kf.update(value)
    kalman.append(kf.x[0,0])

kalman = np.array(kalman)

# Metrics
mse = mean_squared_error(ecg[:len(kalman)], kalman)
rmse = np.sqrt(mse)

signal_power = np.mean(ecg**2)
noise_power = np.mean((ecg[:len(kalman)] - kalman)**2)
snr = 10 * np.log10(signal_power / noise_power)

print("========== Performance Metrics ==========")
print(f"MSE  : {mse:.6f}")
print(f"RMSE : {rmse:.6f}")
print(f"SNR  : {snr:.2f} dB")