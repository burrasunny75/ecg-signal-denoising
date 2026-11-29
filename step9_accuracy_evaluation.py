import wfdb
import numpy as np
import pywt

from config import RECORD_PATH
from scipy.signal import butter, filtfilt, find_peaks
from filterpy.kalman import KalmanFilter

# =====================================================
# Load Original ECG and Annotation
# =====================================================
print("Loading Original PhysioNet ECG...")

record = wfdb.rdrecord(RECORD_PATH)
annotation = wfdb.rdann(RECORD_PATH, "atr")

ecg = record.p_signal[:, 0]
fs = record.fs

# =====================================================
# Butterworth Filter
# =====================================================
b, a = butter(4, 40/(fs/2), btype="low")
filtered = filtfilt(b, a, ecg)

# =====================================================
# Wavelet Denoising
# =====================================================
coeffs = pywt.wavedec(filtered, "db4", level=5)

threshold = np.sqrt(2*np.log(len(filtered)))

coeffs[1:] = [
    pywt.threshold(c, threshold, mode="soft")
    for c in coeffs[1:]
]

wavelet = pywt.waverec(coeffs, "db4")
wavelet = wavelet[:len(filtered)]

# =====================================================
# Kalman Filter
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
# Detect R Peaks
# =====================================================
detected_peaks, _ = find_peaks(
    kalman,
    prominence=0.10,
    distance=120
)

# =====================================================
# Load True R Peaks
# =====================================================
true_peaks = annotation.sample

# =====================================================
# Accuracy Evaluation
# =====================================================
tolerance = int(0.10 * fs)      # ±100 ms

TP = 0
FP = 0
matched = np.zeros(len(true_peaks), dtype=bool)

for peak in detected_peaks:

    idx = np.where(np.abs(true_peaks - peak) <= tolerance)[0]

    if len(idx) > 0:

        for i in idx:
            if not matched[i]:
                matched[i] = True
                TP += 1
                break
        else:
            FP += 1
    else:
        FP += 1

FN = len(true_peaks) - TP

Sensitivity = TP / (TP + FN) * 100 if (TP + FN) > 0 else 0
PPV = TP / (TP + FP) * 100 if (TP + FP) > 0 else 0
Accuracy = TP / (TP + FP + FN) * 100 if (TP + FP + FN) > 0 else 0

# =====================================================
# Results
# =====================================================
print("\n========== ACCURACY EVALUATION ==========")

print(f"Total True R Peaks     : {len(true_peaks)}")
print(f"Detected R Peaks       : {len(detected_peaks)}")

print(f"\nTrue Positives         : {TP}")
print(f"False Positives        : {FP}")
print(f"False Negatives        : {FN}")

print("\n========== PERFORMANCE ==========")

print(f"Sensitivity            : {Sensitivity:.2f}%")
print(f"PPV (Precision)        : {PPV:.2f}%")
print(f"Detection Accuracy     : {Accuracy:.2f}%")