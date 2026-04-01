import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import time

# Set page config
st.set_page_config(
    page_title="Air Quality Index Classifier",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for styling
st.markdown("""
    <style>
    .main-header {
        font-size: 3em;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 0.5em;
        font-weight: bold;
    }
    .sub-header {
        text-align: center;
        color: #555;
        margin-bottom: 2em;
        font-size: 1.2em;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 20px;
        border-radius: 10px;
        margin: 10px 0;
        border-left: 5px solid #1f77b4;
    }
    </style>
""", unsafe_allow_html=True)

# Display header
st.markdown('<div class="main-header">🌍 Air Quality Index Classification</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Using Random Forest to Predict AQI Categories</div>', unsafe_allow_html=True)

# Sidebar
st.sidebar.title("⚙️ Settings")
st.sidebar.write("Configure the model training parameters")

n_estimators = st.sidebar.slider(
    "Number of Trees in Random Forest",
    min_value=10,
    max_value=200,
    value=100,
    step=10
)

test_size = st.sidebar.slider(
    "Test Set Size (%)",
    min_value=10,
    max_value=40,
    value=20,
    step=5
)

test_size = test_size / 100

# Main content
st.write("---")

# Step 1: Load Data
st.header("📊 Step 1: Loading and Cleaning Data")
with st.spinner("Loading data..."):
    time.sleep(0.5)
    try:
        df = pd.read_csv('data/city_day.csv')
        original_shape = df.shape
        
        # Clean data
        df = df.dropna(subset=['AQI_Bucket'])
        numeric_cols = ['PM2.5', 'PM10', 'NO', 'NO2', 'NOx', 'CO', 'SO2', 'O3']
        for col in numeric_cols:
            if col in df.columns:
                df[col].fillna(df[col].mean(), inplace=True)
        
        cleaned_shape = df.shape
        
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Original Rows", f"{original_shape[0]:,}")
        with col2:
            st.metric("After Cleaning", f"{cleaned_shape[0]:,}")
        with col3:
            st.metric("Features", original_shape[1])
        with col4:
            st.metric("Removed Rows", f"{original_shape[0] - cleaned_shape[0]:,}")
        
        # Display class distribution
        st.subheader("📈 AQI Category Distribution")
        col1, col2 = st.columns(2)
        
        with col1:
            class_dist = pd.Series(df['AQI_Bucket']).value_counts().sort_index()
            fig, ax = plt.subplots(figsize=(8, 5))
            colors = ['#FF6B6B', '#FFA500', '#FFD700', '#90EE90', '#32CD32']
            ax.bar(class_dist.index, class_dist.values, color=colors[:len(class_dist)])
            ax.set_xlabel('AQI Category', fontsize=12, fontweight='bold')
            ax.set_ylabel('Count', fontsize=12, fontweight='bold')
            ax.set_title('Class Distribution', fontsize=14, fontweight='bold')
            plt.xticks(rotation=45)
            st.pyplot(fig, use_container_width=True)
        
        with col2:
            st.write("### Dataset Overview")
            st.dataframe(df.head(10), use_container_width=True)
        
    except Exception as e:
        st.error(f"Error loading data: {e}")
        st.stop()

st.write("---")

# Step 2: Prepare Features
st.header("🔧 Step 2: Feature Engineering & Preparation")
with st.spinner("Preparing features..."):
    time.sleep(0.5)
    features = ['PM2.5', 'PM10', 'NO', 'NO2', 'NOx', 'CO', 'SO2', 'O3']
    X = df[features].copy()
    y = df['AQI_Bucket'].copy()
    
    # Encode target
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Number of Features", len(features))
    with col2:
        st.metric("Number of Classes", len(le.classes_))
    
    st.write("### Selected Features (Pollutants)")
    feature_cols = st.columns(4)
    for i, feature in enumerate(features):
        with feature_cols[i % 4]:
            st.write(f"✓ {feature}")
    
    st.write("### Target Classes")
    for i, cls in enumerate(le.classes_, 1):
        st.write(f"{i}. {cls}")

st.write("---")

# Step 3: Train-Test Split
st.header("✂️ Step 3: Train-Test Split")
with st.spinner("Splitting data..."):
    time.sleep(0.5)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=test_size, random_state=42, stratify=y_encoded
    )
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Training Samples", len(X_train))
    with col2:
        st.metric("Testing Samples", len(X_test))
    with col3:
        st.metric("Test Split Ratio", f"{test_size:.0%}")

st.write("---")

# Step 4: Train Model
st.header("🤖 Step 4: Training Random Forest Model")
progress_bar = st.progress(0)
status_text = st.empty()

with st.spinner("Training model..."):
    status_text.text("🔄 Initializing model...")
    time.sleep(0.5)
    
    status_text.text("⚙️ Fitting model on training data...")
    progress_bar.progress(30)
    time.sleep(1)
    
    rf_model = RandomForestClassifier(
        n_estimators=n_estimators,
        random_state=42,
        n_jobs=-1,
        verbose=0
    )
    rf_model.fit(X_train, y_train)
    
    progress_bar.progress(70)
    status_text.text("📊 Making predictions...")
    time.sleep(0.5)
    
    y_pred = rf_model.predict(X_test)
    progress_bar.progress(100)
    status_text.text("✅ Training complete!")
    time.sleep(0.3)

st.write("---")

# Step 5: Model Results
st.header("📈 Step 5: Model Performance Evaluation")

# Accuracy and metrics
accuracy = accuracy_score(y_test, y_pred)

col1, col2 = st.columns(2)

with col1:
    st.metric(
        "🎯 Accuracy",
        f"{accuracy:.2%}",
        delta=None,
        delta_color="normal"
    )

# Classification Report
with col2:
    st.subheader("📋 Classification Report")
    report = classification_report(y_test, y_pred, target_names=le.classes_, output_dict=True)
    
    report_df = pd.DataFrame(report).transpose()
    st.dataframe(report_df.round(3), use_container_width=True)

# Confusion Matrix
st.subheader("🔍 Confusion Matrix")
col1, col2 = st.columns([2, 1])

with col1:
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(
        cm, 
        annot=True, 
        fmt='d', 
        cmap='Blues', 
        xticklabels=le.classes_, 
        yticklabels=le.classes_,
        cbar_kws={'label': 'Count'},
        ax=ax
    )
    ax.set_title('Confusion Matrix - Random Forest', fontsize=14, fontweight='bold')
    ax.set_ylabel('True Label', fontsize=12, fontweight='bold')
    ax.set_xlabel('Predicted Label', fontsize=12, fontweight='bold')
    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)

st.write("---")

# Step 6: Feature Importance
st.header("⭐ Step 6: Feature Importance Analysis")

importances = rf_model.feature_importances_
feature_importance_df = pd.DataFrame({
    'Feature': features,
    'Importance': importances
}).sort_values('Importance', ascending=True)

col1, col2 = st.columns(2)

with col1:
    st.subheader("📊 Feature Importance Chart")
    fig, ax = plt.subplots(figsize=(8, 6))
    colors = plt.cm.viridis(np.linspace(0, 1, len(feature_importance_df)))
    ax.barh(feature_importance_df['Feature'], feature_importance_df['Importance'], color=colors)
    ax.set_xlabel('Importance Score', fontsize=12, fontweight='bold')
    ax.set_title('Feature Importance - Random Forest', fontsize=14, fontweight='bold')
    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)

with col2:
    st.subheader("🏆 Top Features")
    top_features = feature_importance_df.tail(5).iloc[::-1]
    for idx, (_, row) in enumerate(top_features.iterrows(), 1):
        st.write(f"**{idx}. {row['Feature']}** - {row['Importance']:.4f}")
    
    st.write("---")
    st.write("### Model Parameters")
    st.write(f"- **Number of Trees:** {n_estimators}")
    st.write(f"- **Test Size:** {test_size:.0%}")
    st.write(f"- **Random State:** 42")
    st.write(f"- **Total Accuracy:** {accuracy:.2%}")

st.write("---")

# Step 7: Make Predictions
st.header("🔮 Step 7: Make Predictions")
st.write("Enter pollutant values to predict the AQI Category")

col1, col2, col3, col4 = st.columns(4)

with col1:
    pm25 = st.number_input("PM2.5", min_value=0.0, value=50.0, step=1.0)
with col2:
    pm10 = st.number_input("PM10", min_value=0.0, value=100.0, step=1.0)
with col3:
    no = st.number_input("NO", min_value=0.0, value=20.0, step=1.0)
with col4:
    no2 = st.number_input("NO2", min_value=0.0, value=30.0, step=1.0)

col1, col2, col3, col4 = st.columns(4)

with col1:
    nox = st.number_input("NOx", min_value=0.0, value=50.0, step=1.0)
with col2:
    co = st.number_input("CO", min_value=0.0, value=0.5, step=0.1)
with col3:
    so2 = st.number_input("SO2", min_value=0.0, value=10.0, step=1.0)
with col4:
    o3 = st.number_input("O3", min_value=0.0, value=30.0, step=1.0)

if st.button("🎯 Predict AQI Category", use_container_width=True, type="primary"):
    input_data = np.array([[pm25, pm10, no, no2, nox, co, so2, o3]])
    prediction = rf_model.predict(input_data)[0]
    prediction_proba = rf_model.predict_proba(input_data)[0]
    
    st.write("---")
    st.subheader("🎯 Prediction Result")
    
    predicted_class = le.classes_[prediction]
    col1, col2 = st.columns(2)
    
    with col1:
        st.success(f"### Predicted AQI Category: **{predicted_class}**")
    
    with col2:
        st.write("### Confidence Scores")
        confidence_df = pd.DataFrame({
            'Category': le.classes_,
            'Probability': prediction_proba
        }).sort_values('Probability', ascending=False)
        
        fig, ax = plt.subplots(figsize=(8, 5))
        colors = ['#1f77b4' if cat == predicted_class else '#d3d3d3' for cat in confidence_df['Category']]
        ax.barh(confidence_df['Category'], confidence_df['Probability'], color=colors)
        ax.set_xlabel('Probability', fontsize=12, fontweight='bold')
        ax.set_title('Prediction Confidence', fontsize=14, fontweight='bold')
        ax.set_xlim([0, 1])
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)

# Footer
st.write("---")
st.markdown("""
    <div style='text-align: center; color: #666; margin-top: 2em;'>
    <p>🌍 Air Quality Index Classification System</p>
    <p><small>Built with Streamlit | Powered by Random Forest Algorithm</small></p>
    </div>
""", unsafe_allow_html=True)
