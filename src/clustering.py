# clustering.py
import numpy as np

def kmeans_manual(points, k=1, iterations=10):
    points = np.array(points, dtype=np.float32)

    # Initialize: pick k random points as cluster centers
    centers = points[np.random.choice(len(points), k, replace=False)].astype(np.float32)

    for _ in range(iterations):
        # Assign each point to nearest center
        distances = np.sqrt(((points[:, None] - centers[None, :])**2).sum(axis=2))
        labels = np.argmin(distances, axis=1)

        # Update centers
        for i in range(k):
            if np.any(labels == i):
                centers[i] = points[labels == i].mean(axis=0)

    return labels, centers
