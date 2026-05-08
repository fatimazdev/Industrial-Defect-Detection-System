"""
Memory bank implementation for PatchCore anomaly detection.

The memory bank stores feature embeddings from normal (defect-free) training
images. During inference, each patch's features are compared against this
bank using nearest-neighbor search to detect anomalies.

Uses KD-Tree for efficient approximate nearest neighbor search,
reducing complexity from O(n) to O(log n).
"""

from typing import Optional, Tuple

import numpy as np
import torch
from sklearn.neighbors import NearestNeighbors
from sklearn.utils import resample

from src.config import config


class MemoryBank:
    """
    Memory bank storing normal feature embeddings with KD-Tree indexing.

    This is the core data structure of PatchCore. It stores feature vectors
    extracted from normal training images and provides efficient nearest
    neighbor search for anomaly scoring.

    Attributes:
        features: NumPy array of shape (N, D) where N is number of patches
                 and D is feature dimension.
        n_neighbors: Number of nearest neighbors to retrieve.
        nn_model: NearestNeighbors model with KD-Tree algorithm.
        is_fitted: Whether the KD-Tree has been built.
    """

    def __init__(
        self,
        n_neighbors: Optional[int] = None,
        leaf_size: Optional[int] = None,
    ):
        """
        Initialize the memory bank.

        Args:
            n_neighbors: Number of nearest neighbors to retrieve.
                        Defaults to config value.
            leaf_size: Leaf size for KD-Tree. Defaults to config value.
        """
        self.features: Optional[np.ndarray] = None
        self.n_neighbors = n_neighbors or config.memory_bank.n_neighbors
        self.leaf_size = leaf_size or config.memory_bank.kd_tree_leaf_size
        self.nn_model: Optional[NearestNeighbors] = None
        self.is_fitted = False

    @property
    def size(self) -> int:
        """Number of feature vectors stored in the memory bank."""
        if self.features is None:
            return 0
        return self.features.shape[0]

    @property
    def feature_dim(self) -> int:
        """Dimensionality of stored feature vectors."""
        if self.features is None:
            return 0
        return self.features.shape[1]

    def add_features(self, features: np.ndarray) -> None:
        """
        Add feature vectors to the memory bank.

        Args:
            features: NumPy array of shape (N, D) where N is number of
                     patches and D is feature dimension.
        """
        if self.features is None:
            self.features = features
        else:
            self.features = np.vstack([self.features, features])

        # Reset fitted state since features changed
        self.is_fitted = False

    def build_index(self) -> None:
        """
        Build KD-Tree index for fast nearest neighbor search.

        Must be called after all features have been added and before
        performing any searches.
        """
        if self.features is None or len(self.features) == 0:
            raise ValueError("Cannot build index: memory bank is empty.")

        self.nn_model = NearestNeighbors(
            n_neighbors=min(self.n_neighbors, len(self.features)),
            algorithm="kd_tree",
            leaf_size=self.leaf_size,
            metric="euclidean",
        )
        self.nn_model.fit(self.features)
        self.is_fitted = True

    def search(
        self,
        query_features: np.ndarray,
        k: Optional[int] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Search for nearest neighbors of query features.

        Args:
            query_features: Query feature vectors of shape (M, D).
            k: Number of nearest neighbors to return. Defaults to n_neighbors.

        Returns:
            Tuple of (distances, indices):
                - distances: Array of shape (M, k) with Euclidean distances.
                - indices: Array of shape (M, k) with indices in memory bank.
        """
        if not self.is_fitted:
            raise RuntimeError(
                "KD-Tree index not built. Call build_index() first."
            )

        if k is None:
            k = self.n_neighbors

        k = min(k, len(self.features))

        distances, indices = self.nn_model.kneighbors(
            query_features,
            n_neighbors=k,
        )

        return distances, indices

    def coreset_subsample(self, ratio: Optional[float] = None) -> None:
        """
        Reduce memory bank size using random coreset subsampling.

        This is a key optimization in PatchCore. Instead of storing ALL
        patch features from training images (which can be millions), we
        randomly subsample a small percentage. This dramatically speeds up
        inference with minimal accuracy loss.

        Args:
            ratio: Fraction of features to keep (0.0 to 1.0).
                  Defaults to config.memory_bank.coreset_sampling_ratio.
        """
        if ratio is None:
            ratio = config.memory_bank.coreset_sampling_ratio

        if self.features is None or len(self.features) == 0:
            return

        n_samples = max(1, int(len(self.features) * ratio))

        if n_samples >= len(self.features):
            return  # Already small enough

        # Random subsample
        self.features = resample(
            self.features,
            n_samples=n_samples,
            random_state=config.seed,
        )

        # Reset index since features changed
        self.is_fitted = False

    def save(self, path: str) -> None:
        """
        Save memory bank to disk.

        Args:
            path: File path to save to.
        """
        import joblib

        data = {
            "features": self.features,
            "n_neighbors": self.n_neighbors,
            "leaf_size": self.leaf_size,
            "is_fitted": self.is_fitted,
        }
        joblib.dump(data, path)

    @classmethod
    def load(cls, path: str) -> "MemoryBank":
        """
        Load memory bank from disk.

        Args:
            path: File path to load from.

        Returns:
            Loaded MemoryBank instance.
        """
        import joblib

        data = joblib.load(path)

        bank = cls(
            n_neighbors=data["n_neighbors"],
            leaf_size=data["leaf_size"],
        )
        bank.features = data["features"]
        bank.is_fitted = data["is_fitted"]

        # Rebuild index if it was fitted before saving
        if bank.is_fitted and bank.features is not None:
            bank.build_index()

        return bank

    def clear(self) -> None:
        """Clear all features and reset the memory bank."""
        self.features = None
        self.nn_model = None
        self.is_fitted = False
