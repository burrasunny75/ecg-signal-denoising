import wfdb
import numpy as np
import matplotlib.pyplot as plt
import pywt

from config import RECORD_PATH

from scipy.signal import butter, filtfilt, find_peaks
from filterpy.kalman import KalmanFilter
from sklearn.metrics import mean_squared_error

# =====================================================
# STEP 1: Load ECG Signal
# =====================================================
print("Loading ECG Signal...")
print("Reading ECG from:", RECORD_PATH)
record = wfdb.rdrecord(RECORD_PATH)
ecg = record.p_signal[:, 0]
fs = record.fs

print("Sampling Frequency:", fs)

# =====================================================
# STEP 2: Butterworth Low-Pass Filter
# =====================================================
b, a = butter(4, 40 / (fs / 2), btype="low")
filtered = filtfilt(b, a, ecg)

# =====================================================
# STEP 3: Wavelet Denoising
# =====================================================
coeffs = pywt.wavedec(filtered, "db4", level=5)

threshold = np.sqrt(2 * np.log(len(filtered)))

coeffs[1:] = [
    pywt.threshold(c, threshold, mode="soft")
    for c in coeffs[1:]
]

wavelet = pywt.waverec(coeffs, "db4")

# Make output length equal to input length
wavelet = wavelet[:len(filtered)]

# =====================================================
# STEP 4: Kalman Filter
# =====================================================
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
    kalman.append(kf.x[0, 0])

kalman = np.array(kalman)

# =====================================================
# STEP 5: R-Peak Detection
# =====================================================
peaks, properties = find_peaks(
    kalman,
    prominence=0.10,
    distance=120
)

# =====================================================
# STEP 6: Heart Rate Calculation
# =====================================================
if len(peaks) > 1:

    rr_intervals = np.diff(peaks) / fs

    heart_rate = 60 / rr_intervals

    average_hr = np.mean(heart_rate)

else:

    average_hr = 0

# =====================================================
# STEP 7: Performance Metrics
# =====================================================
mse = mean_squared_error(ecg, kalman)

rmse = np.sqrt(mse)

signal_power = np.mean(ecg ** 2)

noise_power = np.mean((ecg - kalman) ** 2)

snr = 10 * np.log10(signal_power / noise_power)

# =====================================================
# FINAL RESULTS
# =====================================================
print("\n========== FINAL RESULTS ==========")

print(f"Detected R Peaks : {len(peaks)}")
print(f"Average Heart Rate : {average_hr:.2f} BPM")

print(f"MSE  : {mse:.6f}")
print(f"RMSE : {rmse:.6f}")
print(f"SNR  : {snr:.2f} dB")

# =====================================================
# Plot Results
# =====================================================
plt.figure(figsize=(14, 10))

plt.subplot(5, 1, 1)
plt.plot(ecg[:3000])
plt.title("Original ECG")
plt.grid(True)

plt.subplot(5, 1, 2)
plt.plot(filtered[:3000])
plt.title("Butterworth Filter Output")
plt.grid(True)

plt.subplot(5, 1, 3)
plt.plot(wavelet[:3000])
plt.title("Wavelet Denoised ECG")
plt.grid(True)

plt.subplot(5, 1, 4)
plt.plot(kalman[:3000])
plt.title("Kalman Filter Output")
plt.grid(True)

plt.subplot(5, 1, 5)
plt.plot(kalman[:3000], label="Final ECG")

valid_peaks = peaks[peaks < 3000]

plt.plot(
    valid_peaks,
    kalman[valid_peaks],
    "ro",
    label="R Peaks"
)

plt.title("Final ECG with R Peaks")
plt.xlabel("Samples")
plt.ylabel("Amplitude")
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()