"""
Visualization module for the Insight Orchestrator.

This module builds a Streamlit dashboard displaying clusters, summaries,
and top recommendations with interactive charts and visualizations.
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
from typing import List, Dict
import json

# Import project modules
from ingest import DataIngestor
from cluster import FeedbackClusterer, add_clusters_to_dataframe
from summarize import ClusterSummarizer
from suggest import RecommendationEngine


def setup_page():
    """Configure Streamlit page settings."""
    st.set_page_config(
        page_title="Insight Orchestrator",
        page_icon="📊",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    st.title("Insight Orchestrator")
    st.markdown("AI-Powered Product Insights and Roadmap Recommendations")


def load_data():
    """
    Load all data sources using the ingest module.
    
    Returns:
        Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]: Feedback, analytics, and experiments data
    """
    try:
        ingestor = DataIngestor()
        feedback_df, analytics_df, experiments_df = ingestor.load_all()
        return feedback_df, analytics_df, experiments_df
    except Exception as e:
        st.error(f"Error loading data: {str(e)}")
        return None, None, None


def perform_analysis(feedback_df, analytics_df, experiments_df, n_clusters=5):
    """
    Perform complete analysis pipeline.
    
    Args:
        feedback_df (pd.DataFrame): Feedback data
        analytics_df (pd.DataFrame): Analytics data
        experiments_df (pd.DataFrame): Experiments data
        n_clusters (int): Number of clusters
    
    Returns:
        Tuple: Clustered feedback, summaries, and recommendations
    """
    try:
        # Perform clustering
        ingestor = DataIngestor()
        feedback_texts = feedback_df['feedback_text'].tolist()
        clusterer = FeedbackClusterer(n_clusters=n_clusters)
        cluster_labels = clusterer.fit_and_cluster(feedback_texts)
        feedback_clustered = add_clusters_to_dataframe(feedback_df, cluster_labels)
        
        # Generate summaries
        summarizer = ClusterSummarizer(feedback_clustered)
        summaries = summarizer.generate_all_summaries()
        
        # Generate recommendations
        engine = RecommendationEngine(feedback_clustered, analytics_df, experiments_df, summaries)
        recommendations = engine.rank_recommendations()
        
        return feedback_clustered, summaries, recommendations
    except Exception as e:
        st.error(f"Error performing analysis: {str(e)}")
        return None, None, None


def display_cluster_summaries(summaries: List[Dict]):
    """
    Display cluster summaries in an expandable section.
    
    Args:
        summaries (List[Dict]): List of cluster summaries
    """
    st.header("Feedback Clusters")
    st.markdown("Customer feedback grouped by similarity into actionable themes")
    
    # Create dataframe for display
    summary_data = []
    for summary in summaries:
        summary_data.append({
            'Cluster': summary['cluster'],
            'Theme': summary['theme'],
            'Frequency': summary['frequency'],
            'Avg Sentiment': f"{summary['sentiment']['mean']:.2f}",
            'Negative %': f"{summary['sentiment']['negative_pct']:.1f}%",
            'Positive %': f"{summary['sentiment']['positive_pct']:.1f}%"
        })
    
    summary_df = pd.DataFrame(summary_data)
    st.dataframe(summary_df, use_container_width=True, hide_index=True)
    
    # Expandable details for each cluster
    for summary in summaries:
        with st.expander(f"Cluster {summary['cluster']}: {summary['theme']}"):
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("**Key Terms:**")
                st.write(', '.join(summary['key_terms']))
                
                st.markdown("**Sources:**")
                for source, count in summary['source_distribution'].items():
                    st.write(f"- {source}: {count}")
            
            with col2:
                st.markdown("**Sample Feedback:**")
                for i, feedback in enumerate(summary['sample_feedback'], 1):
                    st.write(f"{i}. {feedback}")


def display_top_recommendations(recommendations: List[Dict], top_n=5):
    """
    Display top recommendations with rankings.
    
    Args:
        recommendations (List[Dict]): List of ranked recommendations
        top_n (int): Number of top recommendations to display
    """
    st.header(f"Top {top_n} Recommendations")
    st.markdown("Prioritized by impact, sentiment, and frequency")
    
    # Display top recommendations
    top_recs = recommendations[:top_n]
    
    for i, rec in enumerate(top_recs, 1):
        with st.container():
            col1, col2, col3 = st.columns([1, 1, 1])
            
            with col1:
                st.metric("Priority", f"#{i}", "")
            with col2:
                st.metric("Frequency", rec['frequency'], "")
            with col3:
                st.metric("Impact Score", f"{rec['impact_metric']:.1f}", "")
            
            st.markdown(f"**Theme:** {rec['theme']}")
            st.markdown(f"**Recommendation:** {rec['recommendation']}")
            st.markdown(f"**Suggested Experiment:** {rec['suggested_experiment']}")
            
            st.divider()


def create_recommendations_chart(recommendations: List[Dict]):
    """
    Create bar chart comparing frequency and impact metrics.
    
    Args:
        recommendations (List[Dict]): List of recommendations
    """
    st.header("Recommendations Analysis")
    
    # Prepare data
    chart_data = {
        'Theme': [rec['theme'] for rec in recommendations],
        'Frequency': [rec['frequency'] for rec in recommendations],
        'Impact': [rec['impact_metric'] for rec in recommendations]
    }
    chart_df = pd.DataFrame(chart_data)
    
    # Create grouped bar chart
    fig = go.Figure()
    
    fig.add_trace(go.Bar(
        name='Frequency',
        x=chart_df['Theme'],
        y=chart_df['Frequency'],
        marker_color='#1f77b4'
    ))
    
    fig.add_trace(go.Bar(
        name='Impact Score',
        x=chart_df['Theme'],
        y=chart_df['Impact'],
        marker_color='#ff7f0e'
    ))
    
    fig.update_layout(
        barmode='group',
        height=500,
        xaxis_title="Theme",
        yaxis_title="Value",
        xaxis={'tickangle': -45},
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        hovermode='x unified'
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    # Additional scatter plot
    st.subheader("Impact vs Frequency Analysis")
    
    fig_scatter = px.scatter(
        chart_df,
        x='Frequency',
        y='Impact',
        size='Frequency',
        color='Impact',
        hover_name='Theme',
        size_max=60,
        color_continuous_scale='Viridis',
        labels={'Frequency': 'Feedback Frequency', 'Impact': 'Impact Score'}
    )
    
    fig_scatter.update_layout(height=400)
    st.plotly_chart(fig_scatter, use_container_width=True)


def display_analytics_insights(analytics_df: pd.DataFrame):
    """
    Display key analytics metrics and trends.
    
    Args:
        analytics_df (pd.DataFrame): Analytics data
    """
    st.header("Key Metrics")
    
    # Calculate latest values for key metrics
    metrics_to_show = ['crash_rate', 'photo_upload_success_rate', 
                       'checkout_completion_rate', 'search_success_rate']
    
    metric_values = {}
    for metric in metrics_to_show:
        metric_data = analytics_df[analytics_df['metric'] == metric]
        if len(metric_data) > 0:
            latest = metric_data.iloc[-1]['value']
            metric_values[metric] = latest
    
    # Display as metrics
    if metric_values:
        cols = st.columns(len(metric_values))
        for i, (metric, value) in enumerate(metric_values.items()):
            with cols[i]:
                st.metric(metric.replace('_', ' ').title(), f"{value:.2f}")
    
    # Trend analysis for crash rate
    crash_data = analytics_df[analytics_df['metric'] == 'crash_rate']
    if len(crash_data) > 0:
        st.subheader("Crash Rate Trend")
        fig = px.line(
            crash_data,
            x='date',
            y='value',
            markers=True,
            labels={'value': 'Crash Rate', 'date': 'Date'}
        )
        fig.update_layout(height=300)
        st.plotly_chart(fig, use_container_width=True)


def export_data(recommendations: List[Dict]):
    """
    Provide export functionality for recommendations.
    
    Args:
        recommendations (List[Dict]): List of recommendations
    """
    st.sidebar.header("Export")
    
    # Convert to JSON
    export_json = json.dumps(recommendations, indent=2)
    
    st.sidebar.download_button(
        label="Download Recommendations (JSON)",
        data=export_json,
        file_name="recommendations.json",
        mime="application/json"
    )


def main():
    """Main function to run the Streamlit dashboard."""
    setup_page()
    
    # Sidebar controls
    st.sidebar.header("Configuration")
    n_clusters = st.sidebar.slider("Number of Clusters", 3, 10, 5)
    
    # Load data button
    if st.sidebar.button("🔍 Load & Analyze Data"):
        with st.spinner("Loading data and performing analysis..."):
            # Load data
            feedback_df, analytics_df, experiments_df = load_data()
            
            if feedback_df is not None:
                # Store in session state
                st.session_state['feedback_df'] = feedback_df
                st.session_state['analytics_df'] = analytics_df
                st.session_state['experiments_df'] = experiments_df
                
                # Perform analysis
                feedback_clustered, summaries, recommendations = perform_analysis(
                    feedback_df, analytics_df, experiments_df, n_clusters
                )
                
                st.session_state['feedback_clustered'] = feedback_clustered
                st.session_state['summaries'] = summaries
                st.session_state['recommendations'] = recommendations
                
                st.success("Analysis complete!")
    
    # Display results if available
    if 'recommendations' in st.session_state and st.session_state['recommendations']:
        summaries = st.session_state['summaries']
        recommendations = st.session_state['recommendations']
        analytics_df = st.session_state['analytics_df']
        
        # Create tabs
        tab1, tab2, tab3 = st.tabs(["Overview", "Recommendations", "Analytics"])
        
        with tab1:
            display_cluster_summaries(summaries)
        
        with tab2:
            display_top_recommendations(recommendations, top_n=5)
            create_recommendations_chart(recommendations)
        
        with tab3:
            display_analytics_insights(analytics_df)
        
        # Export
        export_data(recommendations)
    else:
        st.info("👈 Click 'Load & Analyze Data' in the sidebar to begin")


if __name__ == "__main__":
    main()

