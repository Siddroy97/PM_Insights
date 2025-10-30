"""
Insight Orchestrator Application Package.

This package provides modules for ingesting, clustering, summarizing,
recommending, and visualizing customer insights from multiple data sources.
"""

__version__ = "1.0.0"

from .ingest import DataIngestor
from .cluster import FeedbackClusterer, add_clusters_to_dataframe
from .summarize import ClusterSummarizer, format_summary_text
from .suggest import RecommendationEngine

__all__ = [
    'DataIngestor',
    'FeedbackClusterer',
    'add_clusters_to_dataframe',
    'ClusterSummarizer',
    'format_summary_text',
    'RecommendationEngine',
]

