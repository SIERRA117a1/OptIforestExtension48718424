import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
import os

print("Generating synthetic Gaussian cluster dataset...")

# --- Parameters ---
N_NORMAL_POINTS = 200  # Total number of normal points
N_ANOMALIES = 20       # Total number of anomalies
CLUSTER_STD_DEV = 0.4  # How spread out the clusters are

# --- Generate Normal Data ---
# Create two distinct clusters for the normal data points.
centers = [[0, 0], [3, 3]]
X_normal, y_normal_clusters = make_blobs(n_samples=N_NORMAL_POINTS,
                                         centers=centers,
                                         cluster_std=CLUSTER_STD_DEV,
                                         random_state=42)
# Label all these points as normal (0)
y_normal = np.zeros(N_NORMAL_POINTS)

# --- Generate Anomalous Data ---
# Create anomalies by scattering them uniformly in a wider area.
rng = np.random.RandomState(42)
X_anomalies = rng.uniform(low=-1.5, high=6.5, size=(N_ANOMALIES, 2))
# Label all these points as anomalous (1)
y_anomalies = np.ones(N_ANOMALIES)

# --- Combine Data and Labels ---
# Stack the normal and anomalous data together
X = np.vstack([X_normal, X_anomalies])
y = np.concatenate([y_normal, y_anomalies])

# The demo script expects the label as the last column, so we combine them
# The label '1' will now represent an anomaly in the CSV file
full_dataset = np.hstack([X, y.reshape(-1, 1)])

# --- Save to CSV ---
# Ensure the 'data' directory exists
if not os.path.exists('data'):
    os.makedirs('data')

# Define the output file path
file_path = os.path.join('data', 'synthetic_gaussian.csv')
np.savetxt(file_path, full_dataset, delimiter=',', fmt='%.8f')

print(f"Dataset saved successfully to '{file_path}'")
print(f"Total points: {len(full_dataset)} ({N_NORMAL_POINTS} normal, {N_ANOMALIES} anomalies)")


# --- Visualize the Dataset (Optional) ---
plt.figure(figsize=(8, 8))
# Plot normal points (where y is 0)
plt.scatter(X[y == 0, 0], X[y == 0, 1], c='blue', label='Normal Points', marker='x')
# Plot anomalous points (where y is 1)
plt.scatter(X[y == 1, 0], X[y == 1, 1], c='red', label='Anomalies', marker='o', s=80,
            edgecolor='k', linewidth=1.5)
plt.title("Synthetic Gaussian Clusters with Anomalies")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.legend()
plt.grid(True, linestyle='--', alpha=0.6)
plt.show()

print("Visualization complete.")