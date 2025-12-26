import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial.distance import cdist

def initialize_medoids(data, k):
    indices = np.random.choice(len(data), size=k, replace=False)
    medoids = data[indices]
    return medoids

def assign_points_to_medoids(data, medoids):
    distances = cdist(data, medoids, metric='euclidean')
    clusters = np.argmin(distances, axis=1)
    return clusters

def compute_total_cost(data, clusters, medoids):
    total_cost = 0
    for i in range(len(medoids)):
        cluster_points = data[clusters == i]
        total_cost += np.sum(cdist(cluster_points, [medoids[i]], metric='euclidean'))
    return total_cost

def update_medoids(data, clusters, medoids):
    for i in range(len(medoids)):
        cluster_points = data[clusters == i]
        min_cost = compute_total_cost(data, clusters, medoids)
        best_medoid = medoids[i]

        for point in cluster_points:
            new_medoids = medoids.copy()
            new_medoids[i] = point
            new_cost = compute_total_cost(data, clusters, new_medoids)
            if new_cost < min_cost:
                best_medoid = point
                min_cost = new_cost

        medoids[i] = best_medoid

    return medoids

def k_medoids(data, k, max_iter=100):
    medoids = initialize_medoids(data, k)
    for _ in range(max_iter):
        clusters = assign_points_to_medoids(data, medoids)
        old_medoids = medoids.copy()
        medoids = update_medoids(data, clusters, medoids)
        if np.all(old_medoids == medoids):
            break
    return medoids, clusters

data = pd.read_csv('GM_players_statistics.csv')

clustering_data = data[['fide', 'blitz_win']].copy()
clustering_data.fillna(clustering_data.mean(), inplace=True)
clustering_data = clustering_data.values

k = 3
medoids, clusters = k_medoids(clustering_data, k)

data['kmedoids_cluster'] = clusters

plt.scatter(clustering_data[:, 0], clustering_data[:, 1], c=clusters, cmap='viridis')
plt.scatter([medoid[0] for medoid in medoids], [medoid[1] for medoid in medoids], c='red', marker='X', s=200, label='Medoids')
plt.title('K-Medoids: Clustering by FIDE Rating and Blitz Wins')
plt.xlabel('FIDE Rating')
plt.ylabel('Blitz Wins')
plt.legend()
plt.show()

print(data[['name', 'fide', 'blitz_win', 'kmedoids_cluster']].head())
