import wfdb

print("Downloading ECG record...")

record = wfdb.rdrecord("100", pn_dir="mitdb")

print("Download successful!")
print("Signal Shape:", record.p_signal.shape)
print("Sampling Frequency:", record.fs)