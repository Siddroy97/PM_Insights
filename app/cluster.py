"""
Clustering module for the Insight Orchestrator.

This module converts customer feedback into embeddings using TF-IDF vectorization
and groups similar items using cosine similarity and KMeans clustering.
"""

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import cosine_similarity
from typing import List, Tuple
import pandas as pd


class FeedbackClusterer:
    """
    Handles clustering of customer feedback using TF-IDF and KMeans.
    
    Attributes:
        vectorizer (TfidfVectorizer): TF-IDF vectorizer for text preprocessing
        kmeans (KMeans): KMeans clustering model
        embeddings (np.ndarray): TF-IDF embeddings of feedback texts
        cluster_labels (np.ndarray): Cluster assignments for each feedback
    """
    
    def __init__(self, n_clusters: int = 5, max_features: int = 1000):
        """
        Initialize the FeedbackClusterer.
        
        Args:
            n_clusters (int): Number of clusters to create
            max_features (int): Maximum features for TF-IDF vectorizer
        """
        self.n_clusters = n_clusters
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            stop_words='english',
            ngram_range=(1, 2),
            min_df=1
        )
        self.kmeans = KMeans(
            n_clusters=n_clusters,
            random_state=42,
            n_init=10
        )
        self.embeddings = None
        self.cluster_labels = None
    
    def fit_transform(self, feedback_texts: List[str]) -> np.ndarray:
        """
        Convert feedback texts to TF-IDF embeddings.
        
        Args:
            feedback_texts (List[str]): List of feedback text strings
        
        Returns:
            np.ndarray: TF-IDF embeddings matrix
        """
        print("Generating TF-IDF embeddings...")
        self.embeddings = self.vectorizer.fit_transform(feedback_texts).toarray()
        print(f"Created embeddings with shape: {self.embeddings.shape}")
        
        return self.embeddings
    
    def cluster(self) -> np.ndarray:
        """
        Perform KMeans clustering on the embeddings.
        
        Returns:
            np.ndarray: Cluster labels for each feedback entry
        
        Raises:
            ValueError: If embeddings not yet created
        """
        if self.embeddings is None:
            raise ValueError("Embeddings not created. Call fit_transform() first.")
        
        print(f"Clustering feedback into {self.n_clusters} groups...")
        self.cluster_labels = self.kmeans.fit_predict(self.embeddings)
        print("Clustering completed")
        
        return self.cluster_labels
    
    def fit_and_cluster(self, feedback_texts: List[str]) -> np.ndarray:
        """
        Convenience method to fit embeddings and perform clustering in one call.
        
        Args:
            feedback_texts (List[str]): List of feedback text strings
        
        Returns:
            np.ndarray: Cluster labels for each feedback entry
        """
        self.fit_transform(feedback_texts)
        return self.cluster()
    
    def get_cluster_centers(self) -> np.ndarray:
        """
        Get the centroids of each cluster.
        
        Returns:
            np.ndarray: Cluster centroids
        
        Raises:
            ValueError: If clustering not yet performed
        """
        if self.kmeans.cluster_centers_ is None:
            raise ValueError("Clustering not performed. Call cluster() first.")
        
        return self.kmeans.cluster_centers_
    
    def get_cluster_size(self, cluster_id: int) -> int:
        """
        Get the number of items in a specific cluster.
        
        Args:
            cluster_id (int): ID of the cluster
        
        Returns:
            int: Number of items in the cluster
        
        Raises:
            ValueError: If clustering not yet performed
        """
        if self.cluster_labels is None:
            raise ValueError("Clustering not performed. Call cluster() first.")
        
        return np.sum(self.cluster_labels == cluster_id)
    
    def get_cluster_feedback_indices(self, cluster_id: int) -> np.ndarray:
        """
        Get the indices of feedback entries belonging to a specific cluster.
        
        Args:
            cluster_id (int): ID of the cluster
        
        Returns:
            np.ndarray: Indices of feedback entries in the cluster
        
        Raises:
            ValueError: If clustering not yet performed
        """
        if self.cluster_labels is None:
            raise ValueError("Clustering not performed. Call cluster() first.")
        
        return np.where(self.cluster_labels == cluster_id)[0]
    
    def compute_cosine_similarity(self, texts1: List[str], texts2: List[str]) -> np.ndarray:
        """
        Compute cosine similarity between two sets of texts.
        
        Args:
            texts1 (List[str]): First set of texts
            texts2 (List[str]): Second set of texts
        
        Returns:
            np.ndarray: Similarity matrix between texts1 and texts2
        """
        vectors1 = self.vectorizer.transform(texts1).toarray()
        vectors2 = self.vectorizer.transform(texts2).toarray()
        
        similarity = cosine_similarity(vectors1, vectors2)
        return similarity


def add_clusters_to_dataframe(df: pd.DataFrame, cluster_labels: np.ndarray) -> pd.DataFrame:
    """
    Add cluster labels to a pandas DataFrame.
    
    Args:
        df (pd.DataFrame): DataFrame containing feedback data
        cluster_labels (np.ndarray): Cluster labels for each row
    
    Returns:
        pd.DataFrame: DataFrame with added 'cluster' column
    """
    df_clustered = df.copy()
    df_clustered['cluster'] = cluster_labels
    return df_clustered


if __name__ == "__main__":
    # Example usage
    from ingest import DataIngestor
    
    # Load data
    ingestor = DataIngestor()
    feedback_df, _, _ = ingestor.load_all()
    
    # Extract feedback texts
    feedback_texts = ingestor.get_feedback_texts()
    
    # Perform clustering
    clusterer = FeedbackClusterer(n_clusters=5)
    cluster_labels = clusterer.fit_and_cluster(feedback_texts)
    
    # Add clusters to dataframe
    feedback_clustered = add_clusters_to_dataframe(feedback_df, cluster_labels)
    
    # Display results
    print("\nClustering Results:")
    print(feedback_clustered[['feedback_text', 'cluster']].head(10))
    
    print("\nCluster Sizes:")
    for i in range(clusterer.n_clusters):
        size = clusterer.get_cluster_size(i)
        print(f"Cluster {i}: {size} items")

