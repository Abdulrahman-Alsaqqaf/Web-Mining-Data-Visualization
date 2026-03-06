import streamlit as pd
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

# --- Page Configuration ---
st.set_page_config(
    page_title="Game Sentiment Dashboard",
    page_icon="🎮",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Tableau-Style CSS ---
st.markdown("""
<style>
    /* Main Background */
    .stApp {
        background-color: #f4f4f4;
    }
    
    /* Card Container Style */
    div.css-1r6slb0.e1tzin5v2 {
        background-color: #ffffff;
        padding: 1.5rem;
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        margin-bottom: 1rem;
    }
    
    /* Metric Card Style */
    [data-testid="stMetric"] {
        background-color: #ffffff;
        padding: 15px;
        border-radius: 8px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.05);
        text-align: center;
    }
    
    /* Headers */
    h1, h2, h3 {
        color: #2c3e50;
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
    }
    
    /* Sidebar */
    [data-testid="stSidebar"] {
        background-color: #ffffff;
        border-right: 1px solid #e0e0e0;
    }
    
    /* Charts */
    .js-plotly-plot {
        border-radius: 8px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.05);
    }
</style>
""", unsafe_allow_html=True)

# --- Data Loading ---
@st.cache_data
def load_data():
    try:
        games_df = pd.read_csv('data/processed/games_clean.csv')
        sentiment_df = pd.read_csv('data/processed/sentiment_scores.csv')
        
        # Merge datasets if needed, or use separately. Assuming 'game_id' is the common key.
        # Check if column names match exactly. Based on previous output:
        # games_clean: game_id, name, description, genre, rating ...
        # sentiment_scores: game_id, name, pos_pct, neg_pct, neu_pct, sentiment_label
        
        merged_df = pd.merge(games_df, sentiment_df[['game_id', 'pos_pct', 'neg_pct', 'neu_pct', 'sentiment_label']], on='game_id', how='inner')
        
        # Process Genre (explode list if comma-separated)
        merged_df['genre'] = merged_df['genre'].fillna('Unknown').astype(str)
        # Create a separate exploded dataframe for genre analysis to avoid duplicating game stats
        genre_df = merged_df.assign(genre=merged_df['genre'].str.split(',')).explode('genre')
        genre_df['genre'] = genre_df['genre'].str.strip()
        
        return merged_df, genre_df
    except FileNotFoundError:
        st.error("Data files not found. Please ensure 'data/processed/games_clean.csv' and 'data/processed/sentiment_scores.csv' exist.")
        return pd.DataFrame(), pd.DataFrame()

df, genre_df = load_data()

# --- Sidebar Filters ---
st.sidebar.header("Filters 🔍")

if not df.empty:
    # Genre Filter
    all_genres = sorted(genre_df['genre'].unique())
    selected_genres = st.sidebar.multiselect("Select Genre(s)", all_genres, default=all_genres[:5] if len(all_genres) > 5 else all_genres)
    
    # Sentiment Filter
    all_sentiments = sorted(df['sentiment_label'].astype(str).unique())
    selected_sentiment = st.sidebar.multiselect("Select Sentiment Class", all_sentiments, default=all_sentiments)
    
    # Rating Slider (if rating exists)
    if 'rating' in df.columns:
        min_rating = int(df['rating'].min()) if not df['rating'].isnull().all() else 0
        max_rating = int(df['rating'].max()) if not df['rating'].isnull().all() else 100
        rating_range = st.sidebar.slider("Rating Range", min_rating, max_rating, (min_rating, max_rating))
    
    # Apply Filters
    filtered_df = df[df['sentiment_label'].isin(selected_sentiment)]
    if 'rating' in df.columns:
        filtered_df = filtered_df[(filtered_df['rating'] >= rating_range[0]) & (filtered_df['rating'] <= rating_range[1])]
    
    # Filter genre_df based on selected genres AND the previously filtered games
    filtered_genre_df = genre_df[genre_df['game_id'].isin(filtered_df['game_id'])]
    filtered_genre_df = filtered_genre_df[filtered_genre_df['genre'].isin(selected_genres)]
    
    # Update main df to only include games present in the filtered genre view (if we want strict filtering)
    # Alternatively, just show games that match the criteria.
    # Let's keep filtered_df as the main game list filtered by sentiment/rating, 
    # and use filtered_genre_df for genre-specific charts.
    
else:
    st.stop()

# --- Main Dashboard ---
st.title("🎮 Game Sentiment Analysis Dashboard")
st.markdown("### Overview of Game Reviews & Sentiment")

# Row 1: KPIs
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("Total Games", f"{len(filtered_df):,}")
with col2:
    avg_pos = filtered_df['pos_pct'].mean() * 100
    st.metric("Avg Positive Sentiment", f"{avg_pos:.1f}%", delta_color="normal")
with col3:
    avg_neg = filtered_df['neg_pct'].mean() * 100
    st.metric("Avg Negative Sentiment", f"{avg_neg:.1f}%", delta_color="inverse") # Red is bad usually?
with col4:
    top_genre = filtered_genre_df['genre'].mode()[0] if not filtered_genre_df.empty else "N/A"
    st.metric("Top Genre", top_genre)

st.markdown("---")

# Row 2: Charts
col_left, col_right = st.columns([2, 1])

with col_left:
    st.subheader("Sentiment Distribution by Genre")
    # Group by genre and calculate mean sentiment
    genre_sentiment = filtered_genre_df.groupby('genre')[['pos_pct', 'neg_pct', 'neu_pct']].mean().reset_index()
    # Melt for stacked bar
    genre_melt = genre_sentiment.melt(id_vars='genre', var_name='Sentiment', value_name='Score')
    
    fig_bar = px.bar(
        genre_melt, 
        x='genre', 
        y='Score', 
        color='Sentiment',
        title="Average Sentiment per Genre",
        color_discrete_map={'pos_pct': '#2ecc71', 'neg_pct': '#e74c3c', 'neu_pct': '#95a5a6'},
        labels={'Score': 'Average Proportion', 'genre': 'Genre'},
        template="plotly_white"
    )
    fig_bar.update_layout(plot_bgcolor="rgba(0,0,0,0)", xaxis={'categoryorder':'total descending'})
    st.plotly_chart(fig_bar, use_container_width=True)

with col_right:
    st.subheader("Overall Sentiment")
    sentiment_counts = filtered_df['sentiment_label'].value_counts().reset_index()
    sentiment_counts.columns = ['Label', 'Count']
    
    fig_pie = px.donut(
        sentiment_counts, 
        values='Count', 
        names='Label', 
        title="Sentiment Classification",
        color='Label',
        color_discrete_map={'Positive': '#2ecc71', 'Negative': '#e74c3c', 'Neutral': '#95a5a6'},
        hole=0.4,
        template="plotly_white"
    )
    fig_pie.update_traces(textposition='inside', textinfo='percent+label')
    st.plotly_chart(fig_pie, use_container_width=True)

# Row 3: Scatter & Box
col_scat, col_box = st.columns(2)

with col_scat:
    st.subheader("Sentiment vs. Rating")
    if 'rating' in filtered_df.columns:
        # Ensure ratings are numeric
        filtered_df['rating'] = pd.to_numeric(filtered_df['rating'], errors='coerce')
        fig_scat = px.scatter(
            filtered_df, 
            x='rating', 
            y='pos_pct', 
            size='neu_pct', # Just to add a dimension, or maybe simple scatter
            color='sentiment_label',
            hover_name='name',
            title="Positive Sentiment vs. Game Rating",
            color_discrete_map={'Positive': '#2ecc71', 'Negative': '#e74c3c', 'Neutral': '#95a5a6'},
            template="plotly_white"
        )
        st.plotly_chart(fig_scat, use_container_width=True)
    else:
        st.info("Rating data not available for scatter plot.")

with col_box:
    st.subheader("Sentiment Spread by Genre")
    fig_box = px.box(
        filtered_genre_df, 
        x='genre', 
        y='pos_pct',
        color='genre',
        title="Positive Sentiment Distribution per Genre",
        template="plotly_white"
    )
    fig_box.update_layout(showlegend=False, xaxis={'categoryorder':'total descending'})
    st.plotly_chart(fig_box, use_container_width=True)

# Row 4: Data Table
st.subheader("Detailed Game Data")
st.dataframe(
    filtered_df[['name', 'genre', 'rating', 'pos_pct', 'neg_pct', 'sentiment_label']].sort_values(by='pos_pct', ascending=False),
    use_container_width=True,
    column_config={
        "pos_pct": st.column_config.ProgressColumn("Positive %", format="%.2f", min_value=0, max_value=1),
        "neg_pct": st.column_config.ProgressColumn("Negative %", format="%.2f", min_value=0, max_value=1),
        "rating": st.column_config.NumberColumn("Rating", format="%.1f")
    }
)
