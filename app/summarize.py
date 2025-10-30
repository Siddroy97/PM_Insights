"""
Summarization module for the Insight Orchestrator.

This module generates concise natural-language summaries for each cluster
of customer feedback using templated logic and pattern extraction.
"""

import pandas as pd
import numpy as np
from typing import Dict, List
from collections import Counter


class ClusterSummarizer:
    """
    Generates summaries for clusters of customer feedback.
    
    Attributes:
        feedback_df (pd.DataFrame): DataFrame containing feedback data with clusters
    """
    
    def __init__(self, feedback_df: pd.DataFrame):
        """
        Initialize the ClusterSummarizer.
        
        Args:
            feedback_df (pd.DataFrame): DataFrame with feedback and cluster assignments
        """
        self.feedback_df = feedback_df
    
    def extract_key_terms(self, texts: List[str], top_n: int = 3) -> List[str]:
        """
        Extract key terms from a list of texts.
        
        Args:
            texts (List[str]): List of text strings
            top_n (int): Number of top terms to return
        
        Returns:
            List[str]: Most frequent terms
        """
        # Simple word extraction (in production, use proper NLP techniques)
        all_words = []
        for text in texts:
            words = text.lower().split()
            # Filter out common stop words
            stop_words = {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 
                         'to', 'for', 'of', 'with', 'is', 'are', 'was', 'were', 
                         'be', 'been', 'being', 'have', 'has', 'had', 'i', 'my', 'me'}
            words = [w.strip('.,!?;:') for w in words if w not in stop_words and len(w) > 2]
            all_words.extend(words)
        
        # Count frequency
        word_freq = Counter(all_words)
        top_terms = [word for word, _ in word_freq.most_common(top_n)]
        
        return top_terms
    
    def compute_sentiment_summary(self, sentiment_scores: List[float]) -> Dict[str, float]:
        """
        Compute sentiment statistics for a cluster.
        
        Args:
            sentiment_scores (List[float]): List of sentiment scores
        
        Returns:
            Dict[str, float]: Dictionary with mean, median, and distribution stats
        """
        if not sentiment_scores:
            return {'mean': 0.0, 'median': 0.0, 'negative_pct': 0.0, 'positive_pct': 0.0}
        
        scores = np.array(sentiment_scores)
        
        return {
            'mean': float(np.mean(scores)),
            'median': float(np.median(scores)),
            'negative_pct': float(np.sum(scores < 3) / len(scores)) * 100,
            'positive_pct': float(np.sum(scores > 3) / len(scores)) * 100
        }
    
    def generate_summary(self, cluster_id: int) -> Dict[str, any]:
        """
        Generate a summary for a specific cluster.
        
        Args:
            cluster_id (int): ID of the cluster to summarize
        
        Returns:
            Dict[str, any]: Summary containing theme, key terms, sentiment, and sample feedback
        """
        # Get all feedback in this cluster
        cluster_feedback = self.feedback_df[self.feedback_df['cluster'] == cluster_id]
        
        if len(cluster_feedback) == 0:
            return {
                'cluster': cluster_id,
                'theme': 'Empty Cluster',
                'key_terms': [],
                'frequency': 0,
                'sentiment': {'mean': 0.0, 'negative_pct': 0.0, 'positive_pct': 0.0},
                'sample_feedback': []
            }
        
        # Extract feedback texts
        texts = cluster_feedback['feedback_text'].tolist()
        
        # Extract key terms
        key_terms = self.extract_key_terms(texts, top_n=5)
        
        # Generate theme based on key terms and content
        theme = self._generate_theme(key_terms, texts)
        
        # Compute sentiment
        sentiment_scores = cluster_feedback['sentiment'].tolist()
        sentiment = self.compute_sentiment_summary(sentiment_scores)
        
        # Get sample feedback (most representative)
        sample_size = min(3, len(cluster_feedback))
        sample_feedback = cluster_feedback.head(sample_size)['feedback_text'].tolist()
        
        # Get sources distribution
        sources = cluster_feedback['source'].tolist()
        source_dist = dict(Counter(sources))
        
        return {
            'cluster': cluster_id,
            'theme': theme,
            'key_terms': key_terms,
            'frequency': len(cluster_feedback),
            'sentiment': sentiment,
            'sample_feedback': sample_feedback,
            'source_distribution': source_dist
        }
    
    def _generate_theme(self, key_terms: List[str], texts: List[str]) -> str:
        """
        Generate a theme name from key terms and texts.
        
        Args:
            key_terms (List[str]): List of key terms
            texts (List[str]): List of feedback texts
        
        Returns:
            str: Generated theme name
        """
        # Combine texts to analyze
        combined_text = ' '.join(texts).lower()
        
        # Theme patterns based on keywords
        if any(term in combined_text for term in ['crash', 'freeze', 'error', 'broken']):
            return 'Application Crashes and Errors'
        elif any(term in combined_text for term in ['upload', 'photo', 'image']):
            return 'Photo Upload Issues'
        elif any(term in combined_text for term in ['checkout', 'purchase', 'payment', 'cart']):
            return 'Checkout and Payment Issues'
        elif any(term in combined_text for term in ['search', 'find']):
            return 'Search Functionality Problems'
        elif any(term in combined_text for term in ['notification', 'email', 'message']):
            return 'Notification and Communication Issues'
        elif any(term in combined_text for term in ['password', 'login', 'account']):
            return 'Authentication and Account Access'
        elif any(term in combined_text for term in ['dark mode', 'interface', 'design']):
            return 'User Interface and Design Feedback'
        elif any(term in combined_text for term in ['slow', 'performance', 'load']):
            return 'Performance and Speed Concerns'
        else:
            # Fallback: use key terms
            return f"{' '.join(key_terms[:2]).title()} Issues"
    
    def generate_all_summaries(self) -> List[Dict[str, any]]:
        """
        Generate summaries for all clusters.
        
        Returns:
            List[Dict[str, any]]: List of cluster summaries
        """
        unique_clusters = sorted(self.feedback_df['cluster'].unique())
        summaries = []
        
        for cluster_id in unique_clusters:
            summary = self.generate_summary(cluster_id)
            summaries.append(summary)
        
        return summaries
    
    def get_priority_clusters(self, top_n: int = 5) -> List[Dict[str, any]]:
        """
        Get clusters prioritized by negative sentiment and frequency.
        
        Args:
            top_n (int): Number of top clusters to return
        
        Returns:
            List[Dict[str, any]]: List of priority summaries
        """
        summaries = self.generate_all_summaries()
        
        # Sort by negative sentiment percentage and frequency
        summaries.sort(
            key=lambda x: (x['sentiment']['negative_pct'], x['frequency']),
            reverse=True
        )
        
        return summaries[:top_n]


def format_summary_text(summary: Dict[str, any]) -> str:
    """
    Format a summary dictionary as a readable text string.
    
    Args:
        summary (Dict[str, any]): Summary dictionary
    
    Returns:
        str: Formatted summary text
    """
    theme = summary['theme']
    frequency = summary['frequency']
    sentiment = summary['sentiment']
    
    text = f"Theme: {theme}\n"
    text += f"Frequency: {frequency} feedback items\n"
    text += f"Sentiment: {sentiment['mean']:.2f} average rating "
    text += f"({sentiment['negative_pct']:.1f}% negative, {sentiment['positive_pct']:.1f}% positive)\n"
    text += f"Key Terms: {', '.join(summary['key_terms'])}\n"
    
    if summary['sample_feedback']:
        text += "\nSample Feedback:\n"
        for i, feedback in enumerate(summary['sample_feedback'], 1):
            text += f"{i}. {feedback[:100]}...\n"
    
    return text


if __name__ == "__main__":
    # Example usage
    from ingest import DataIngestor
    from cluster import FeedbackClusterer, add_clusters_to_dataframe
    
    # Load data
    ingestor = DataIngestor()
    feedback_df, _, _ = ingestor.load_all()
    
    # Perform clustering
    feedback_texts = ingestor.get_feedback_texts()
    clusterer = FeedbackClusterer(n_clusters=5)
    cluster_labels = clusterer.fit_and_cluster(feedback_texts)
    feedback_clustered = add_clusters_to_dataframe(feedback_df, cluster_labels)
    
    # Generate summaries
    summarizer = ClusterSummarizer(feedback_clustered)
    summaries = summarizer.generate_all_summaries()
    
    print("\nCluster Summaries:\n")
    for summary in summaries:
        print(format_summary_text(summary))
        print("-" * 80)

