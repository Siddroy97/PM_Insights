# Insight Orchestrator

Insight Orchestrator is an AI-powered workflow system that aggregates customer feedback, analytics metrics, and experiment data to produce actionable product insights and roadmap recommendations. The system integrates natural language processing, clustering algorithms, and data visualization to transform unstructured feedback into prioritized strategic recommendations.

## Problem Statement

Product teams face the challenge of synthesizing information from multiple data sources to make informed decisions about product development and roadmap prioritization. Customer feedback arrives in unstructured formats across various channels, analytics data provides quantitative metrics without context, and experiment results offer isolated insights. Without a systematic approach to integrate and analyze these disparate sources, organizations risk misalignment between user needs and product direction.

## Solution

Insight Orchestrator addresses this challenge through a modular analytical pipeline that:

1. **Ingests** multi-source data including unstructured feedback, structured analytics, and experiment metadata
2. **Clusters** similar feedback items using TF-IDF vectorization and KMeans algorithms
3. **Summarizes** clusters into thematic insights with sentiment analysis
4. **Recommends** prioritized actions by combining cluster insights with quantitative metrics
5. **Visualizes** results through an interactive dashboard for stakeholders

The system produces ranked recommendations with specific themes, frequency metrics, impact scores, suggested experiments, and actionable guidance.

## Features

### Data Integration

- Unified ingestion pipeline for CSV-based data sources
- Support for customer feedback with sentiment scoring
- Analytics metrics tracking (session duration, crash rates, completion rates)
- Experiment metadata including hypotheses and status

### Natural Language Processing

- TF-IDF vectorization for text feature extraction
- KMeans clustering to identify thematic patterns
- Cosine similarity for feedback grouping
- Configurable clustering parameters

### Insight Generation

- Automatic theme extraction from clustered feedback
- Sentiment analysis and distribution metrics
- Key term identification
- Source distribution tracking

### Recommendation Engine

- Multi-factor ranking by impact, sentiment, and frequency
- Context-aware recommendation text generation
- Experiment suggestion based on thematic analysis
- Structured JSON export for integration

### Interactive Dashboard

- Real-time analysis workflow
- Cluster visualization and exploration
- Top recommendations display
- Comparative charts (frequency vs impact)
- Analytics trends and key metrics
- Export functionality

## Technology Stack

- **Python 3.8+**: Core programming language
- **pandas**: Data manipulation and analysis
- **numpy**: Numerical computing
- **scikit-learn**: Machine learning (TF-IDF, KMeans, cosine similarity)
- **Streamlit**: Interactive web dashboard
- **Plotly**: Data visualization and charting

## Installation

1. Clone the repository:

```bash
git clone <repository-url>
cd Insight-Orchestrator
```

2. Create a virtual environment (recommended):

```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

## Usage

### Command Line Interface

Run the complete analysis pipeline from the command line:

```bash
cd app
python ingest.py
python cluster.py
python summarize.py
python suggest.py
```

This will process sample data and generate recommendations in the `outputs/` directory.

### Interactive Dashboard

Launch the Streamlit dashboard for interactive exploration:

```bash
streamlit run app/visualize.py
```

The dashboard provides:

- Configuration controls for clustering parameters
- Real-time data loading and analysis
- Tabbed interface for clusters, recommendations, and analytics
- Export functionality for sharing results

### Programmatic Usage

Import modules for custom workflows:

```python
from ingest import DataIngestor
from cluster import FeedbackClusterer, add_clusters_to_dataframe
from summarize import ClusterSummarizer
from suggest import RecommendationEngine

# Load data
ingestor = DataIngestor()
feedback_df, analytics_df, experiments_df = ingestor.load_all()

# Perform clustering
clusterer = FeedbackClusterer(n_clusters=5)
feedback_clustered = add_clusters_to_dataframe(feedback_df, cluster_labels)

# Generate summaries
summarizer = ClusterSummarizer(feedback_clustered)
summaries = summarizer.generate_all_summaries()

# Generate recommendations
engine = RecommendationEngine(feedback_clustered, analytics_df, experiments_df, summaries)
recommendations = engine.rank_recommendations()

# Export results
engine.export_to_json(recommendations)
```

## Project Structure

```
Insight-Orchestrator/
├── app/
│   ├── ingest.py          # Data loading and preprocessing
│   ├── cluster.py         # TF-IDF and KMeans clustering
│   ├── summarize.py       # Cluster summarization
│   ├── suggest.py         # Recommendation generation
│   └── visualize.py       # Streamlit dashboard
├── data/
│   ├── feedback_sample.csv      # Customer feedback samples
│   ├── analytics_sample.csv     # Analytics metrics
│   └── experiments_sample.csv   # Experiment metadata
├── outputs/
│   └── recommendations.json     # Example output
├── requirements.txt             # Python dependencies
└── README.md                    # This file
```

## Data Format

### Feedback Data

Expected columns: `id`, `timestamp`, `user_id`, `feedback_text`, `sentiment`, `source`

- `feedback_text`: Natural language customer feedback
- `sentiment`: Numeric rating (1-5)
- `source`: Origin channel (mobile_app, web_app, email, etc.)

### Analytics Data

Expected columns: `metric`, `value`, `date`, `segment`

- `metric`: Metric name (crash_rate, checkout_completion_rate, etc.)
- `value`: Numeric value
- `date`: Date of measurement
- `segment`: User segment or platform

### Experiments Data

Expected columns: `experiment_id`, `experiment_name`, `start_date`, `end_date`, `hypothesis`, `status`, `primary_metric`, `impact_score`

- `hypothesis`: Experiment hypothesis
- `status`: Experiment state (completed, active, planned)
- `primary_metric`: Success metric
- `impact_score`: Expected or measured impact

## Configuration

Adjust clustering parameters in the dashboard or programmatically:

```python
clusterer = FeedbackClusterer(n_clusters=5, max_features=1000)
```

Modify theme detection and recommendations in `summarize.py` and `suggest.py`.

## Output Format

Recommendations are exported as JSON with the following structure:

```json
{
  "generated_at": "2024-01-22T10:30:00",
  "total_recommendations": 5,
  "recommendations": [
    {
      "theme": "Photo Upload Issues",
      "frequency": 6,
      "impact_metric": 68.5,
      "recommendation": "Critical priority: Optimize file processing...",
      "suggested_experiment": "Photo Upload Optimization"
    }
  ]
}
```

## Performance Considerations

- TF-IDF vectorization scales with vocabulary size and document count
- KMeans clustering is efficient for typical feedback volumes (hundreds to thousands)
- Dashboard supports real-time analysis for sample datasets
- For production use with larger datasets, consider batch processing and caching

## Future Enhancements

- Integration with live APIs for real-time data ingestion
- Advanced NLP techniques (BERT embeddings, topic modeling)
- Custom experiment impact prediction models
- Multi-language support for international feedback
- Automated recommendation validation workflows
- Integration with project management and ticketing systems

## License

This project is provided as-is for demonstration and portfolio purposes.

## Contributing

For questions, suggestions, or contributions, please refer to the project repository.

