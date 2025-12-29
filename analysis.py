import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import find_peaks

#Load and prepare the data
data = pd.read_csv("Sample_Data.csv")
print(data.head())

data["Timestamp"] = pd.to_datetime(
    data["Timestamp"],
    format="mixed",
    dayfirst=True,
    errors="coerce"
)

print(data.dtypes)

data.set_index("Timestamp", inplace=True)

#Moing averages

data["ma_1000"] = data["Values"].rolling(window=1000, min_periods=1).mean()
data["ma_5000"] = data["Values"].rolling(window=5000, min_periods=1).mean()


peaks_idx, _ = find_peaks(data["Values"], distance=50, prominence=1)
lows_idx, _ = find_peaks(-data["Values"], distance=50, prominence=1)

peaks_df = pd.DataFrame({
    "Timestamp": data.index[peaks_idx],
    "Values": data["Values"].iloc[peaks_idx],
    "Type": "Peak"
})

lows_df = pd.DataFrame({
    "Timestamp": data.index[lows_idx],
    "Values": data["Values"].iloc[lows_idx],
    "Type": "Low"
})

peaks_and_lows = (
    pd.concat([peaks_df, lows_df])
    .sort_index()
    .reset_index(drop=True)
)

print("\nLocal Peaks and Lows:")
if peaks_and_lows.empty:
    print("No strict local peaks or lows detected (possibly flat plateaus).")
else:
    print(peaks_and_lows.head(15))

below_20 = data[data["Values"] < 20].reset_index()

print("\nInstances where Values went below 20:")
if below_20.empty:
    print("No instances where Values dropped below 20.")
else:
    print(below_20.head(20))


#First derivative
data["slope"] = data["Values"].diff()

#Second derivative
data["accel"] = data["slope"].diff()

downward_accel = data[
    (data["slope"] < 0) & (data["accel"] < 0)
].reset_index()

print("\nTimestamps where downward slope accelerates:")
if downward_accel.empty:
    print("No downward acceleration events detected.")
else:
    print(downward_accel[["Timestamp", "Values"]].head(20))


#Chart plotting

fig, ax = plt.subplots(figsize=(12, 6))

ax.plot(data.index, data["Values"], label="Original Value", linewidth=1)
ax.plot(data.index, data["ma_1000"], label="1000 Value MA", linewidth=2)
ax.plot(data.index, data["ma_5000"], label="5000 Value MA", linewidth=2)

ax.set_xlabel("Timestamp")
ax.set_ylabel("Values")
ax.set_title("Values with 1000 and 5000 Value Moving Averages")
ax.set_ylim(bottom=10)

ax.legend()

plt.tight_layout()
plt.show()
