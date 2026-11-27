
# Practical 11: K-Means Clustering

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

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

# ---------------- ELBOW METHOD ----------------

wcss = []

for k in range(1, 11):

    model = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    model.fit(X_scaled)

    wcss.append(model.inertia_)

# Plot Elbow Graph
plt.plot(range(1, 11), wcss, marker='o')

plt.xlabel("Number of Clusters")
plt.ylabel("WCSS")
plt.title("Elbow Method")

plt.show()

# ---------------- K-MEANS CLUSTERING ----------------

kmeans = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

# Fit and predict clusters
labels = kmeans.fit_predict(X_scaled)

# Display cluster labels
print("\nCluster Labels:")
print(labels)

# Display centroids
print("\nCluster Centroids:")
print(kmeans.cluster_centers_)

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
plt.title("K-Means Clustering")

plt.show()
