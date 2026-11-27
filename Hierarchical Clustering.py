
# Practical 12: Hierarchical Clustering

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score

from scipy.cluster.hierarchy import dendrogram, linkage

# Load dataset
data = pd.read_csv("maize_japan.csv")

# Convert long format into wide format
data = data.pivot_table(
    index='Year',
    columns='Element Code',
    values='Value'
).reset_index()

# Rename columns
data.columns = ['Year', 'Area', 'Yield', 'Production']

# Display dataset
print(data.head())

# Select input features
X = data[['Area', 'Yield', 'Production']]

# Normalize data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ---------------- DENDROGRAM ----------------

Z = linkage(X_scaled, method='ward')

plt.figure(figsize=(12, 6))

dendrogram(Z)

plt.title("Hierarchical Clustering Dendrogram")
plt.xlabel("Years")
plt.ylabel("Distance")

plt.show()

# ---------------- AGGLOMERATIVE CLUSTERING ----------------

model = AgglomerativeClustering(
    n_clusters=3,
    linkage='ward'
)

# Fit and predict clusters
labels = model.fit_predict(X_scaled)

# Display cluster labels
print("\nCluster Labels:")
print(labels)

# Silhouette Score
score = silhouette_score(X_scaled, labels)

print("\nSilhouette Score:", score)

# Count observations in each cluster
for i in range(3):

    print(
        "Cluster", i,
        ":", sum(labels == i),
        "samples"
    )

# Visualize clusters
plt.scatter(
    X_scaled[:, 0],
    X_scaled[:, 1],
    c=labels,
    cmap='viridis'
)

plt.xlabel("Area (Scaled)")
plt.ylabel("Yield (Scaled)")
plt.title("Hierarchical Clustering")

plt.show()
