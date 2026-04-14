import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.datasets import load_breast_cancer

# Step 1: Load Data (Using built-in dataset to avoid 404 error)
data = load_breast_cancer()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = data.target

# Step 2: Data Preprocessing
# (No dropna needed for this built-in dataset)

# Step 3: Feature Scaling (Crucial for Regularization)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Step 4: Generate 20 values for C
cs = np.logspace(-3, 2, 20)

print("Step 1, 2, & 3 completed successfully.")
print(f"Features count: {X_scaled.shape[1]}")
print(f"Values of C: {cs}")
# Lists to store coefficients for each C
coefs_l1 = []
coefs_l2 = []

for c in cs:
    # Train L1 (Lasso)
    # solver='saga' is required for L1
    model_l1 = LogisticRegression(penalty='l1', C=c, solver='saga', max_iter=5000)
    model_l1.fit(X_scaled, y)
    coefs_l1.append(model_l1.coef_.ravel())
    
    # Train L2 (Ridge)
    model_l2 = LogisticRegression(penalty='l2', C=c, solver='saga', max_iter=5000)
    model_l2.fit(X_scaled, y)
    coefs_l2.append(model_l2.coef_.ravel())

# Convert lists to numpy arrays for plotting
coefs_l1 = np.array(coefs_l1)
coefs_l2 = np.array(coefs_l2)
# --- Copy from here to the end of the file ---
import matplotlib.pyplot as plt

# Create the figure
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

# Plot L1 (Lasso)
for i in range(coefs_l1.shape[1]):
    ax1.plot(cs, coefs_l1[:, i])
ax1.set_xscale('log')
ax1.set_title('L1 Path (Lasso) - Features go to zero')
ax1.set_ylabel('Coefficients')
ax1.grid(True)

# Plot L2 (Ridge)
for i in range(coefs_l2.shape[1]):
    ax2.plot(cs, coefs_l2[:, i])
ax2.set_xscale('log')
ax2.set_title('L2 Path (Ridge) - Coefficients shrink')
ax2.set_xlabel('C (Regularization strength)')
ax2.set_ylabel('Coefficients')
ax2.grid(True)

plt.tight_layout()
plt.savefig('regularization_path_plot.png') # This creates the file
plt.show() # This opens the window

print("Step 4: Model training for L1 and L2 completed!")