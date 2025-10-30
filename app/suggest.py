"""
Recommendation generation module for the Insight Orchestrator.

This module ranks recommendations by impact, sentiment, and frequency,
combining clustered insights with analytics data to generate actionable
product recommendations in structured JSON format.
"""

import pandas as pd
import numpy as np
import json
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from datetime import datetime


class RecommendationEngine:
    """
    Generates ranked recommendations based on feedback clusters, analytics, and experiments.
    
    Attributes:
        feedback_df (pd.DataFrame): Feedback data with clusters
        analytics_df (pd.DataFrame): Analytics metrics data
        experiments_df (pd.DataFrame): Experiment data
        summaries (List[Dict]): Cluster summaries from the summarizer
    """
    
    def __init__(self, 
                 feedback_df: pd.DataFrame,
                 analytics_df: pd.DataFrame,
                 experiments_df: pd.DataFrame,
                 summaries: List[Dict]):
        """
        Initialize the RecommendationEngine.
        
        Args:
            feedback_df (pd.DataFrame): Feedback data with clusters
            analytics_df (pd.DataFrame): Analytics data
            experiments_df (pd.DataFrame): Experiment data
            summaries (List[Dict]): Cluster summaries
        """
        self.feedback_df = feedback_df
        self.analytics_df = analytics_df
        self.experiments_df = experiments_df
        self.summaries = summaries
    
    def compute_impact_metric(self, theme: str) -> float:
        """
        Compute impact metric for a theme based on analytics data.
        
        Args:
            theme (str): Theme name to compute impact for
        
        Returns:
            float: Impact metric score (0-100)
        """
        # Map themes to relevant analytics metrics
        theme_metric_map = {
            'Application Crashes and Errors': ('crash_rate', 'inverse'),
            'Photo Upload Issues': ('photo_upload_success_rate', 'inverse'),
            'Checkout and Payment Issues': ('checkout_completion_rate', 'inverse'),
            'Search Functionality Problems': ('search_success_rate', 'inverse'),
            'Notification and Communication Issues': ('session_duration_avg', 'inverse'),
            'Authentication and Account Access': ('bounce_rate', 'normal'),
            'Performance and Speed Concerns': ('session_duration_avg', 'normal'),
        }
        
        # Try to get metric for theme
        if theme in theme_metric_map:
            metric_name, metric_type = theme_metric_map[theme]
            metric_data = self.analytics_df[self.analytics_df['metric'] == metric_name]
            
            if len(metric_data) > 0:
                avg_value = metric_data['value'].mean()
                
                # Normalize based on metric type
                if metric_type == 'inverse':
                    # For inverse metrics (lower is better), return the value itself
                    impact = float(avg_value) * 10  # Scale to 0-100 range
                else:
                    # For normal metrics, use as-is or scale
                    impact = float(avg_value) / 10  # Scale appropriately
                
                return min(100.0, max(0.0, impact))
        
        # Default impact for unknown themes
        return 50.0
    
    def suggest_experiment(self, theme: str) -> Optional[Dict[str, str]]:
        """
        Suggest a related experiment for a theme.
        
        Args:
            theme (str): Theme name
        
        Returns:
            Optional[Dict[str, str]]: Suggested experiment info or None
        """
        # Map themes to experiment types
        theme_experiment_map = {
            'Application Crashes and Errors': 'crash_rate',
            'Photo Upload Issues': 'photo_upload',
            'Checkout and Payment Issues': 'checkout',
            'Search Functionality Problems': 'search',
            'Notification and Communication Issues': 'notification',
            'Authentication and Account Access': 'authentication',
            'Performance and Speed Concerns': 'performance',
        }
        
        # Try to find matching experiment
        if theme in theme_experiment_map:
            keyword = theme_experiment_map[theme]
            
            # Look for active or recently completed experiments
            matching_experiments = self.experiments_df[
                self.experiments_df['experiment_name'].str.contains(keyword, case=False, na=False)
            ]
            
            if len(matching_experiments) > 0:
                # Get the most relevant experiment
                exp = matching_experiments.iloc[0]
                return {
                    'experiment_name': exp['experiment_name'],
                    'status': exp['status'],
                    'hypothesis': exp['hypothesis']
                }
            
            # Return a suggested experiment format
            return {
                'experiment_name': f"Address {theme}",
                'status': 'suggested',
                'hypothesis': f'Implementing improvements for {theme} will increase user satisfaction and engagement'
            }
        
        return None
    
    def generate_recommendation(self, summary: Dict[str, any]) -> Dict[str, any]:
        """
        Generate a recommendation from a cluster summary.
        
        Args:
            summary (Dict[str, any]): Cluster summary dictionary
        
        Returns:
            Dict[str, any]: Recommendation dictionary
        """
        theme = summary['theme']
        frequency = summary['frequency']
        impact = self.compute_impact_metric(theme)
        sentiment = summary['sentiment']
        
        # Generate recommendation text
        recommendation = self._generate_recommendation_text(theme, summary)
        
        # Get suggested experiment
        experiment = self.suggest_experiment(theme)
        suggested_experiment = experiment['experiment_name'] if experiment else f"Explore {theme}"
        
        return {
            'theme': theme,
            'frequency': frequency,
            'impact_metric': round(impact, 2),
            'recommendation': recommendation,
            'suggested_experiment': suggested_experiment
        }
    
    def _generate_recommendation_text(self, theme: str, summary: Dict) -> str:
        """
        Generate recommendation text based on theme and summary.
        
        Args:
            theme (str): Theme name
            summary (Dict): Cluster summary
        
        Returns:
            str: Recommendation text
        """
        frequency = summary['frequency']
        sentiment = summary['sentiment']
        
        # Base recommendation templates
        if sentiment['negative_pct'] > 60:
            urgency = "Critical priority: "
            action = "immediately address"
        elif sentiment['negative_pct'] > 40:
            urgency = "High priority: "
            action = "prioritize improvements for"
        elif sentiment['negative_pct'] > 20:
            urgency = "Moderate priority: "
            action = "consider enhancements to"
        else:
            urgency = ""
            action = "monitor and optimize"
        
        # Context-specific recommendations
        if 'crash' in theme.lower() or 'error' in theme.lower():
            rec_text = f"{urgency}Implement robust error handling and debugging infrastructure to reduce {theme.lower()} occurrences. "
            rec_text += f"With {frequency} reports of related issues, this significantly impacts user experience and retention."
        
        elif 'upload' in theme.lower():
            rec_text = f"{urgency}Optimize file processing pipeline and implement progressive upload features to improve {theme.lower()}. "
            rec_text += f"Current user frustration with {frequency} complaints requires immediate attention to maintain user trust."
        
        elif 'checkout' in theme.lower() or 'payment' in theme.lower():
            rec_text = f"{urgency}Streamline {theme.lower()} workflow by reducing steps and improving payment gateway reliability. "
            rec_text += f"Conversion rates are directly impacted by {frequency} reported obstacles in the purchase flow."
        
        elif 'search' in theme.lower():
            rec_text = f"{urgency}Enhance search algorithm and relevance scoring to address {theme.lower()}. "
            rec_text += f"{frequency} users report difficulty finding desired content, indicating a fundamental usability issue."
        
        elif 'notification' in theme.lower():
            rec_text = f"{urgency}Implement granular notification preferences and smarter scheduling to address {theme.lower()}. "
            rec_text += f"User annoyance with {frequency} complaints suggests over-communication is negatively affecting engagement."
        
        elif 'authentication' in theme.lower() or 'password' in theme.lower():
            rec_text = f"{urgency}Improve {theme.lower()} reliability and alternative login methods to reduce user friction. "
            rec_text += f"Security and access issues reported by {frequency} users risk account abandonment and support ticket volume."
        
        else:
            rec_text = f"{urgency}Review and optimize {theme.lower()} based on user feedback patterns. "
            rec_text += f"{frequency} feedback items indicate this area requires attention to improve overall satisfaction."
        
        return rec_text
    
    def rank_recommendations(self) -> List[Dict[str, any]]:
        """
        Generate and rank all recommendations.
        
        Returns:
            List[Dict[str, any]]: Sorted list of recommendations by priority
        """
        recommendations = []
        
        for summary in self.summaries:
            rec = self.generate_recommendation(summary)
            recommendations.append(rec)
        
        # Rank by combined score: impact * negative_sentiment * log(frequency)
        def compute_score(rec):
            summary = next(s for s in self.summaries if s['theme'] == rec['theme'])
            sentiment_weight = summary['sentiment']['negative_pct'] / 100.0
            frequency_weight = np.log10(rec['frequency'] + 1)  # Add 1 to avoid log(0)
            impact_weight = rec['impact_metric'] / 100.0
            
            return impact_weight * sentiment_weight * frequency_weight
        
        recommendations.sort(key=compute_score, reverse=True)
        
        return recommendations
    
    def export_to_json(self, 
                       recommendations: List[Dict[str, any]],
                       output_path: str = "outputs/recommendations.json") -> str:
        """
        Export recommendations to a JSON file.
        
        Args:
            recommendations (List[Dict[str, any]]): List of recommendations
            output_path (str): Path to output file
        
        Returns:
            str: Absolute path to the created file
        """
        # Resolve output path
        app_dir = Path(__file__).parent.parent
        output_file = app_dir / output_path
        output_file.parent.mkdir(parents=True, exist_ok=True)
        
        # Create export data
        export_data = {
            'generated_at': datetime.now().isoformat(),
            'total_recommendations': len(recommendations),
            'recommendations': recommendations
        }
        
        # Write to JSON
        with open(output_file, 'w') as f:
            json.dump(export_data, f, indent=2)
        
        print(f"Exported {len(recommendations)} recommendations to {output_file}")
        
        return str(output_file.absolute())


if __name__ == "__main__":
    # Example usage
    from ingest import DataIngestor
    from cluster import FeedbackClusterer, add_clusters_to_dataframe
    from summarize import ClusterSummarizer
    
    # Load data
    ingestor = DataIngestor()
    feedback_df, analytics_df, experiments_df = ingestor.load_all()
    
    # Perform clustering
    feedback_texts = ingestor.get_feedback_texts()
    clusterer = FeedbackClusterer(n_clusters=5)
    cluster_labels = clusterer.fit_and_cluster(feedback_texts)
    feedback_clustered = add_clusters_to_dataframe(feedback_df, cluster_labels)
    
    # Generate summaries
    summarizer = ClusterSummarizer(feedback_clustered)
    summaries = summarizer.generate_all_summaries()
    
    # Generate recommendations
    engine = RecommendationEngine(feedback_clustered, analytics_df, experiments_df, summaries)
    recommendations = engine.rank_recommendations()
    
    print("\nTop Recommendations:\n")
    for i, rec in enumerate(recommendations, 1):
        print(f"{i}. Theme: {rec['theme']}")
        print(f"   Frequency: {rec['frequency']}, Impact: {rec['impact_metric']}")
        print(f"   Recommendation: {rec['recommendation'][:150]}...")
        print(f"   Suggested Experiment: {rec['suggested_experiment']}")
        print()
    
    # Export to JSON
    engine.export_to_json(recommendations)

