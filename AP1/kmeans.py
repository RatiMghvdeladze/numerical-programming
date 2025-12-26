import pandas as pd
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt

data = pd.read_csv('GM_players_statistics.csv')

clustering_data = data[['fide', 'blitz_win']].copy()

clustering_data.fillna(clustering_data.mean(), inplace=True)


kmeans = KMeans(n_clusters=3, random_state=42)
kmeans.fit(clustering_data)


data['kmeans_cluster'] = kmeans.labels_

plt.scatter(clustering_data['fide'], clustering_data['blitz_win'], c=kmeans.labels_, cmap='viridis')
plt.scatter(kmeans.cluster_centers_[:, 0], kmeans.cluster_centers_[:, 1], c='red', marker='X', s=200, label='Centroids')
plt.title('K-Means: Clustering by FIDE Rating and Blitz Wins')
plt.xlabel('FIDE Rating')
plt.ylabel('Blitz Wins')
plt.legend()
plt.show()
