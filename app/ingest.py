"""
Data ingestion module for the Insight Orchestrator.

This module handles loading and preprocessing data from multiple sources including
customer feedback, analytics metrics, and experimentation data.
"""

import pandas as pd
import os
from pathlib import Path
from typing import Dict, Tuple, Optional


class DataIngestor:
    """
    Handles data ingestion from multiple CSV sources.
    
    Attributes:
        data_dir (Path): Directory path containing data files
        feedback_df (pd.DataFrame): Customer feedback data
        analytics_df (pd.DataFrame): Analytics metrics data
        experiments_df (pd.DataFrame): Experiment data
    """
    
    def __init__(self, data_dir: str = "data"):
        """
        Initialize the DataIngestor with a data directory.
        
        Args:
            data_dir (str): Path to the directory containing CSV files
        """
        # Resolve data directory relative to the app directory
        app_dir = Path(__file__).parent.parent
        self.data_dir = app_dir / data_dir
        
        # Initialize dataframes
        self.feedback_df: Optional[pd.DataFrame] = None
        self.analytics_df: Optional[pd.DataFrame] = None
        self.experiments_df: Optional[pd.DataFrame] = None
    
    def load_feedback(self) -> pd.DataFrame:
        """
        Load customer feedback data from CSV.
        
        Returns:
            pd.DataFrame: Feedback data with columns for text, sentiment, source, etc.
        
        Raises:
            FileNotFoundError: If feedback_sample.csv is not found
        """
        feedback_path = self.data_dir / "feedback_sample.csv"
        
        if not feedback_path.exists():
            raise FileNotFoundError(f"Feedback data not found at {feedback_path}")
        
        self.feedback_df = pd.read_csv(feedback_path)
        
        # Convert sentiment to numeric if it exists
        if 'sentiment' in self.feedback_df.columns:
            self.feedback_df['sentiment'] = pd.to_numeric(self.feedback_df['sentiment'], errors='coerce')
        
        print(f"Loaded {len(self.feedback_df)} feedback entries")
        
        return self.feedback_df
    
    def load_analytics(self) -> pd.DataFrame:
        """
        Load analytics metrics data from CSV.
        
        Returns:
            pd.DataFrame: Analytics data with metrics, values, dates, and segments
        
        Raises:
            FileNotFoundError: If analytics_sample.csv is not found
        """
        analytics_path = self.data_dir / "analytics_sample.csv"
        
        if not analytics_path.exists():
            raise FileNotFoundError(f"Analytics data not found at {analytics_path}")
        
        self.analytics_df = pd.read_csv(analytics_path)
        
        # Convert date column to datetime
        if 'date' in self.analytics_df.columns:
            self.analytics_df['date'] = pd.to_datetime(self.analytics_df['date'])
        
        print(f"Loaded {len(self.analytics_df)} analytics records")
        
        return self.analytics_df
    
    def load_experiments(self) -> pd.DataFrame:
        """
        Load experiment data from CSV.
        
        Returns:
            pd.DataFrame: Experiment data with hypotheses, status, metrics, etc.
        
        Raises:
            FileNotFoundError: If experiments_sample.csv is not found
        """
        experiments_path = self.data_dir / "experiments_sample.csv"
        
        if not experiments_path.exists():
            raise FileNotFoundError(f"Experiment data not found at {experiments_path}")
        
        self.experiments_df = pd.read_csv(experiments_path)
        
        # Convert date columns to datetime
        if 'start_date' in self.experiments_df.columns:
            self.experiments_df['start_date'] = pd.to_datetime(self.experiments_df['start_date'])
        if 'end_date' in self.experiments_df.columns:
            self.experiments_df['end_date'] = pd.to_datetime(self.experiments_df['end_date'])
        
        print(f"Loaded {len(self.experiments_df)} experiments")
        
        return self.experiments_df
    
    def load_all(self) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Load all data sources in one call.
        
        Returns:
            Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]: Feedback, analytics, and experiments data
        """
        feedback = self.load_feedback()
        analytics = self.load_analytics()
        experiments = self.load_experiments()
        
        return feedback, analytics, experiments
    
    def get_feedback_texts(self) -> list:
        """
        Extract feedback text as a list for processing.
        
        Returns:
            list: List of feedback text strings
        """
        if self.feedback_df is None:
            raise ValueError("Feedback data not loaded. Call load_feedback() first.")
        
        return self.feedback_df['feedback_text'].tolist()


if __name__ == "__main__":
    # Example usage
    ingestor = DataIngestor()
    feedback, analytics, experiments = ingestor.load_all()
    
    print("\nFeedback Summary:")
    print(feedback.head())
    
    print("\nAnalytics Summary:")
    print(analytics.head())
    
    print("\nExperiments Summary:")
    print(experiments.head())

