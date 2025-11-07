import numpy as np
import matplotlib.pyplot as plt
import os

print("Generating synthetic credit card fraud dataset...")

# --- Parameters ---
N_NORMAL = 2950     # Number of normal transactions
N_FRAUD = 50        # Number of fraudulent transactions (anomalies)
RANDOM_STATE = 42
rng = np.random.RandomState(RANDOM_STATE)

# --- Generate Normal Transactions ---
# Normal transactions usually have small amounts. A log-normal distribution is a good fit.
normal_amounts = rng.lognormal(mean=2.5, sigma=1, size=N_NORMAL)
# Other features for normal transactions, centered around a mean
normal_features = rng.multivariate_normal(mean=[0, 0], cov=[[1, 0.1], [0.1, 1]], size=N_NORMAL)
# Combine amounts and features
X_normal = np.hstack([normal_amounts.reshape(-1, 1), normal_features])
# Label all these as normal (0)
y_normal = np.zeros(N_NORMAL)

# --- Generate Fraudulent Transactions ---
# Fraudulent transactions can have a wider range of amounts
fraud_amounts = rng.uniform(low=10, high=1000, size=N_FRAUD)
# Other features are drawn from a different distribution, making them outliers
fraud_features = rng.multivariate_normal(mean=[5, -5], cov=[[3, -0.5], [-0.5, 3]], size=N_FRAUD)
# Combine amounts and features
X_fraud = np.hstack([fraud_amounts.reshape(-1, 1), fraud_features])
# Label all these as fraudulent (1)
y_fraud = np.ones(N_FRAUD)

# --- Combine Data and Shuffle ---
X = np.vstack([X_normal, X_fraud])
y = np.concatenate([y_normal, y_fraud])

# The demo script expects the label as the last column
full_dataset = np.hstack([X, y.reshape(-1, 1)])

# Shuffle the rows so that fraudulent transactions are not all at the end
rng.shuffle(full_dataset)

# --- Save to CSV ---
# Ensure the 'data' directory exists
if not os.path.exists('data'):
    os.makedirs('data')

file_path = os.path.join('data', 'credit_fraud_data.csv')
np.savetxt(file_path, full_dataset, delimiter=',', fmt='%.8f')

total_points = N_NORMAL + N_FRAUD
fraud_percentage = (N_FRAUD / total_points) * 100
print(f"Dataset saved successfully to '{file_path}'")
print(f"Total transactions: {total_points} ({N_NORMAL} normal, {N_FRAUD} fraudulent)")
print(f"Fraud constitutes {fraud_percentage:.2f}% of the data.")

# --- Visualize the Dataset ---
plt.figure(figsize=(10, 6))
plt.hist(full_dataset[full_dataset[:, -1] == 0][:, 0], bins=100, label='Normal Transactions', alpha=0.7)
plt.hist(full_dataset[full_dataset[:, -1] == 1][:, 0], bins=100, label='Fraudulent Transactions', alpha=0.9)
plt.title("Distribution of Transaction Amounts")
plt.xlabel("Transaction Amount ($)")
plt.ylabel("Frequency")
plt.legend()
plt.yscale('log') # Use a log scale to better see the distribution
plt.grid(True, linestyle='--', alpha=0.6)
plt.show()

print("Visualization complete.")