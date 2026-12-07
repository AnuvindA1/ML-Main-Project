import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.figure_factory as ff
import joblib


# Load saved model and preprocessing objects
saved_objects = joblib.load("model/random_forest_model.pkl")

model = saved_objects["model"]
encoder = saved_objects["encoder"]
scaler = saved_objects["scaler"]

# Load dataset
@st.cache_data
def load_data():
    df = pd.read_csv("Gaming_Academic_Performance.csv")
    return df

df = load_data()

# Page configuration
st.set_page_config(
    page_title="Gaming & Academic Performance",
    page_icon="🎮",
    layout="wide"
)
st.markdown("""
<style>

    /* Main application background */
    .stApp {
        background-color: #F4F7FB;
    }

    /* Sidebar styling */
    [data-testid="stSidebar"] {
        background-color: #172554;
    }

    [data-testid="stSidebar"] * {
        color: white;
    }

    /* Main headings */
    h1 {
        color: #172554;
        font-weight: 700;
    }

    h2, h3 {
        color: #1E3A8A;
    }

    /* Metric cards */
    [data-testid="stMetric"] {
        background-color: white;
        padding: 18px;
        border-radius: 12px;
        border: 1px solid #E2E8F0;
        box-shadow: 0 2px 6px rgba(0,0,0,0.05);
    }

    /* Buttons */
    .stButton > button {
        background-color: #2563EB;
        color: white;
        border-radius: 8px;
        border: none;
        padding: 8px 18px;
    }

    .stButton > button:hover {
        background-color: #1D4ED8;
        color: white;
    }

    /* Dataframe and chart containers */
    [data-testid="stDataFrame"],
    [data-testid="stPlotlyChart"] {
        background-color: white;
        border-radius: 10px;
        padding: 5px;
    }
    /* Reduce metric value font size */
    [data-testid="stMetricValue"] {
    font-size: 28px !important;
    white-space: nowrap;
    }
</style>
""", unsafe_allow_html=True)
page_title="Gaming & Academic Performance",
page_icon="🎮",
layout="wide"

# Main heading
st.title("🎮 Gaming & Academic Performance Prediction")

# Subheading
st.subheader("Machine Learning Based Prediction System")

# Introduction
st.write("""
Welcome to the Gaming and Academic Performance Prediction System.

This application uses Machine Learning algorithms
to analyse gaming habits and predict students' academic grades.
""")

# Sidebar
st.sidebar.title("Navigation")
st.sidebar.title("🎮 Gaming Analytics")

st.sidebar.caption("Machine Learning Dashboard")

st.sidebar.divider()
page = st.sidebar.radio(
    "Go to",
    ["Home", "Data Analysis", "Grade Prediction", "Model Comparison", "About"]
)

# Home page
if page == "Home":

    # Hero Banner
    st.markdown("""
    <div style="
        background: linear-gradient(120deg, #172554, #2563EB);
        padding: 35px;
        border-radius: 15px;
        color: white;
        margin-bottom: 25px;
    ">
        <h1 style="color:white; font-size:32px;">
            🎮 Gaming & Academic Performance
        </h1>
        <p style="font-size:17px; color:#DBEAFE;">
            Understanding the relationship between gaming habits
            and students' academic performance using Machine Learning.
        </p>
        <p style="font-size:14px; color:#BFDBFE;">
            Machine Learning | Data Analysis | Performance Prediction
        </p>
    </div>
    """, unsafe_allow_html=True)

    # Performance Highlights
    st.subheader("📊 Model Performance Highlights")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Best Algorithm", "Random Forest")
    col2.metric("R² Score", "92.42%")
    col3.metric("MAE", "4.78")
    col4.metric("Models Evaluated", "4")

    st.divider()

    # Project Features
    st.subheader("🚀 Explore Project Features")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        <div style="
            background:white;
            padding:22px;
            border-radius:12px;
            border-left:5px solid #2563EB;
            min-height:145px;
        ">
            <h3>📊 Data Analysis</h3>
            <p style="color:#475569;">
                Explore student data, gaming patterns,
                academic performance and interactive visualizations.
            </p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div style="
            background:white;
            padding:22px;
            border-radius:12px;
            border-left:5px solid #16A34A;
            min-height:145px;
        ">
            <h3>🎯 Grade Prediction</h3>
            <p style="color:#475569;">
                Enter student details and predict academic
                performance using the trained Random Forest model.
            </p>
        </div>
        """, unsafe_allow_html=True)

    col3, col4 = st.columns(2)

    with col3:
        st.markdown("""
        <div style="
            background:white;
            padding:22px;
            border-radius:12px;
            border-left:5px solid #9333EA;
            min-height:145px;
        ">
            <h3>🤖 Model Comparison</h3>
            <p style="color:#475569;">
                Compare KNN, Linear Regression, Decision Tree
                and Random Forest using evaluation metrics.
            </p>
        </div>
        """, unsafe_allow_html=True)

    with col4:
        st.markdown("""
        <div style="
            background:white;
            padding:22px;
            border-radius:12px;
            border-left:5px solid #EA580C;
            min-height:145px;
        ">
            <h3>ℹ️ About Project</h3>
            <p style="color:#475569;">
                Learn about the project objectives, algorithms,
                technologies and implementation.
            </p>
        </div>
        """, unsafe_allow_html=True)

    st.divider()

    # Best Model Information
    st.subheader("🏆 Best Performing Algorithm")

    st.markdown("""
    Random Forest Regression achieved the best results among
    the four evaluated machine learning algorithms.
    """)

    st.progress(0.9242)

    st.caption("Random Forest R² Score: 92.42%")

    st.divider()

    st.markdown("""
    <div style="text-align:center; color:#64748B; padding:10px;">
        Gaming & Academic Performance Prediction<br>
        Machine Learning Project
    </div>
    """, unsafe_allow_html=True)
# Data Analysis page
elif page == "Data Analysis":

    st.title("📊 Data Analysis Dashboard")

    st.write("Explore the Gaming and Academic Performance dataset.")

    # Dataset information
    col1, col2, col3 = st.columns(3)

    col1.metric("Total Students", len(df))

    col2.metric("Total Features", len(df.columns))

    col3.metric("Missing Values", int(df.isnull().sum().sum()))

    st.divider()

    # Display dataset
    st.subheader("Dataset Preview")

    st.dataframe(df.head(10), use_container_width=True)

    st.divider()

    st.subheader("Categorical Data Analysis")

    col1, col2 = st.columns(2)

    # Gender Distribution
    with col1:

        gender_count = df["gender"].value_counts().reset_index()

        gender_count.columns = ["Gender", "Count"]

        fig1 = px.pie(
            gender_count,
            names="Gender",
            values="Count",
            title="Gender Distribution",
            hole=0.4
        )

        st.plotly_chart(fig1, use_container_width=True)


    # Gaming Genre Distribution
    with col2:

        genre_count = df["gaming_genre"].value_counts().reset_index()

        genre_count.columns = ["Gaming Genre", "Count"]

        fig2 = px.bar(
            genre_count,
            x="Gaming Genre",
            y="Count",
            title="Gaming Genre Distribution",
            color="Gaming Genre"
        )

        st.plotly_chart(fig2, use_container_width=True)


    # Stress Level Distribution

    stress_count = df["stress_level"].value_counts().reset_index()

    stress_count.columns = ["Stress Level", "Count"]

    fig3 = px.bar(
        stress_count,
        x="Stress Level",
        y="Count",
        title="Stress Level Distribution",
        color="Stress Level"
    )

    st.plotly_chart(fig3, use_container_width=True)

    st.divider()

    st.subheader("Gaming Behaviour vs Academic Performance")

    fig4 = px.scatter(
        df,
        x="gaming_hours",
        y="grades",
        title="Gaming Hours vs Academic Grades",
        trendline="ols",
        labels={
            "gaming_hours": "Gaming Hours",
            "grades": "Academic Grades"
        }
    )

    st.plotly_chart(fig4, use_container_width=True)

    fig5 = px.scatter(
        df,
        x="study_hours",
        y="grades",
        title="Study Hours vs Academic Grades",
        trendline="ols"
    )

    st.plotly_chart(fig5, use_container_width=True)

    fig6 = px.scatter(
        df,
        x="sleep_hours",
        y="grades",
        title="Sleep Hours vs Academic Grades"
    )

    st.plotly_chart(fig6, use_container_width=True)

    fig7 = px.box(
        df,
        x="gaming_genre",
        y="grades",
        color="gaming_genre",
        title="Gaming Genre vs Academic Grades"
    )

    st.plotly_chart(fig7, use_container_width=True)

    st.divider()

    st.subheader("Academic Grade Distribution")

    fig8 = px.histogram(
        df,
        x="grades",
        nbins=30,
        title="Distribution of Academic Grades"
    )

    st.plotly_chart(fig8, use_container_width=True)

    st.divider()

    st.subheader("Feature Correlation Heatmap")

    numeric_df = df.select_dtypes(include="number")

    # Remove student_id if present
    numeric_df = numeric_df.drop(
        columns=["student_id"],
        errors="ignore"
    )

    corr = numeric_df.corr()

    fig9 = px.imshow(
        corr,
        text_auto=".2f",
        color_continuous_scale="RdBu_r",
        title="Correlation Between Numerical Features"
    )

    st.plotly_chart(fig9, use_container_width=True)

# Grade Prediction page
elif page == "Grade Prediction":

    st.title("🎓 Academic Performance Prediction")

    st.markdown("""
    Enter the student's information below to predict
    their academic performance using our trained
    Random Forest Regression model.
    """)

    st.divider()

    # Input Form
    with st.form("prediction_form"):

        # 1. Personal Information
        st.subheader("👤 Personal Information")

        col1, col2 = st.columns(2)

        with col1:
            age = st.number_input(
                "Age",
                min_value=0,
                value=20
            )

        with col2:
            gender = st.selectbox(
                "Gender",
                ["Female", "Male", "Other"]
            )

        st.divider()

        # 2. Gaming Information
        st.subheader("🎮 Gaming Information")

        col1, col2 = st.columns(2)

        with col1:
            gaming_hours = st.number_input(
                "Gaming Hours",
                min_value=0.0,
                value=2.0,
                step=0.5
            )

            gaming_genre = st.selectbox(
                "Gaming Genre",
                ["Casual", "FPS", "RPG"]
            )

            device_usage = st.number_input(
                "Device Usage",
                min_value=0.0,
                value=5.0
            )

        with col2:
            reaction_time_ms = st.number_input(
                "Reaction Time (ms)",
                min_value=0.0,
                value=250.0
            )

            addiction_score = st.number_input(
                "Addiction Score",
                min_value=0.0,
                value=5.0
            )

        st.divider()

        # 3. Academic and Lifestyle Information
        st.subheader("📚 Academic & Lifestyle Information")

        col1, col2 = st.columns(2)

        with col1:
            study_hours = st.number_input(
                "Study Hours",
                min_value=0.0,
                value=3.0,
                step=0.5
            )

            attendance = st.number_input(
                "Attendance (%)",
                min_value=0.0,
                max_value=100.0,
                value=85.0
            )

            social_activity = st.number_input(
                "Social Activity",
                min_value=0.0,
                value=5.0
            )

        with col2:
            sleep_hours = st.number_input(
                "Sleep Hours",
                min_value=0.0,
                value=7.0,
                step=0.5
            )

            stress_level = st.selectbox(
                "Stress Level",
                ["Low", "Medium", "High"]
            )

        st.divider()

        # Submit Button
        submit = st.form_submit_button(
            "🔮 Predict Academic Performance",
            use_container_width=True
        )

    # Prediction Section
    if submit:

        # Convert stress level into numerical value
        stress_mapping = {
            "Low": 0,
            "Medium": 1,
            "High": 2
        }

        stress_level_numeric = stress_mapping[stress_level]

        # Create input dataframe
        input_data = pd.DataFrame({
            "age": [age],
            "gender": [gender],
            "gaming_hours": [gaming_hours],
            "study_hours": [study_hours],
            "sleep_hours": [sleep_hours],
            "attendance": [attendance],
            "gaming_genre": [gaming_genre],
            "social_activity": [social_activity],
            "device_usage": [device_usage],
            "reaction_time_ms": [reaction_time_ms],
            "addiction_score": [addiction_score],
            "stress_level": [stress_level_numeric]
        })

        # Apply preprocessing
        encoded_data = encoder.transform(input_data)

        scaled_data = scaler.transform(encoded_data)

        # Generate prediction
        prediction = model.predict(scaled_data)

        # Display Result
        st.divider()

        st.subheader("📊 Prediction Result")

        st.success("Academic performance prediction completed!")

        st.markdown("""
        <div style="
            background: linear-gradient(120deg, #172554, #2563EB);
            padding: 25px;
            border-radius: 15px;
            text-align: center;
        ">
            <h3 style="color:#DBEAFE;">
                Predicted Academic Grade
            </h3>
        </div>
        """, unsafe_allow_html=True)

        st.metric(
            label="Predicted Grade",
            value=f"{prediction[0]:.2f}"
        )

        st.info(
            "This prediction is generated by the trained "
            "Random Forest Regression model. It is an estimate "
            "based on the information provided."
        )

# Model Comparison page
elif page == "Model Comparison":

    st.title("📊 Machine Learning Model Comparison")

    st.write(
        "Compare the performance of four regression algorithms "
        "used to predict academic performance."
    )

    # Model evaluation results from Jupyter Notebook
    results = pd.DataFrame({
        "Model": [
            "KNN",
            "Linear Regression",
            "Decision Tree",
            "Random Forest"
        ],

        "MAE": [
            7.126788,
            5.447819,
            6.965797,
            4.779677
        ],

        "MAPE": [
            0.142607,
            0.100629,
            0.134732,
            0.091202
        ],

        "MSE": [
            82.640819,
            47.392487,
            77.684210,
            37.705741
        ],

        "R2 Score": [
            83.387233,
            90.472985,
            84.383629,
            92.420251
        ]
    })

    # Convert MAPE into percentage
    results["MAPE"] = results["MAPE"] * 100

    # Display evaluation table
    st.subheader("Model Performance Results")

    st.dataframe(
        results.style.format({
            "MAE": "{:.2f}",
            "MAPE": "{:.2f}%",
            "MSE": "{:.2f}",
            "R2 Score": "{:.2f}%"
        }),
        use_container_width=True
    )

    # Best model
    st.subheader("🏆 Best Performing Model")

    best_model = results.loc[
        results["R2 Score"].idxmax()
    ]

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Best Model",
        best_model["Model"]
    )

    col2.metric(
        "R² Score",
        f'{best_model["R2 Score"]:.2f}%'
    )

    col3.metric(
        "Lowest MAE",
        f'{best_model["MAE"]:.2f}'
    )

    # R2 Score comparison
    st.subheader("R² Score Comparison")

    fig1 = px.bar(
        results,
        x="Model",
        y="R2 Score",
        color="Model",
        text_auto=".2f",
        title="R² Score of Different Models"
    )

    st.plotly_chart(fig1, use_container_width=True)

    # MAE comparison
    st.subheader("Mean Absolute Error Comparison")

    fig2 = px.bar(
        results,
        x="Model",
        y="MAE",
        color="Model",
        text_auto=".2f",
        title="MAE of Different Models"
    )

    st.plotly_chart(fig2, use_container_width=True)

    # MSE comparison
    st.subheader("Mean Squared Error Comparison")

    fig3 = px.bar(
        results,
        x="Model",
        y="MSE",
        color="Model",
        text_auto=".2f",
        title="MSE of Different Models"
    )

    st.plotly_chart(fig3, use_container_width=True)

    # MAPE comparison
    st.subheader("Mean Absolute Percentage Error Comparison")

    fig4 = px.bar(
        results,
        x="Model",
        y="MAPE",
        color="Model",
        text_auto=".2f",
        title="MAPE of Different Models"
    )

    st.plotly_chart(fig4, use_container_width=True)

    # Conclusion
    st.subheader("Conclusion")

    st.success(
        "Random Forest achieved the best performance with an "
        "R² score of 92.42%, the lowest MAE of 4.78, "
        "the lowest MSE of 37.71, and the lowest MAPE of 9.12%."
    )

# About page
elif page == "About":

    st.title("ℹ️ About the Project")

    st.markdown("""
    ## 🎮 Gaming & Academic Performance Prediction

    This project uses Machine Learning to study the relationship
    between students' gaming habits and their academic performance.

    The system analyzes different factors such as gaming hours,
    study hours, sleep hours, attendance, gaming genre and stress level
    to predict academic performance.
    """)

    st.divider()

    # Project Objectives
    st.subheader("🎯 Project Objectives")

    st.markdown("""
    - Analyze the relationship between gaming habits and academic performance.
    - Understand how different lifestyle factors influence student grades.
    - Build machine learning regression models for grade prediction.
    - Compare different algorithms to identify the best-performing model.
    """)

    st.divider()

    # Machine Learning Algorithms
    st.subheader("🤖 Machine Learning Algorithms")

    st.markdown("""
    The project uses four regression algorithms:

    **1. K-Nearest Neighbors (KNN)**
    - Predicts values based on nearby data points.

    **2. Linear Regression**
    - Models the relationship between input features and academic grades.

    **3. Decision Tree Regression**
    - Uses decision rules to predict academic performance.

    **4. Random Forest Regression**
    - Combines multiple decision trees to produce predictions.
    """)

    st.divider()

    # Technologies
    st.subheader("🛠️ Technologies Used")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        **Programming & Data Analysis**
        - Python
        - Pandas
        - NumPy
        - Matplotlib
        - Seaborn
        """)

    with col2:
        st.markdown("""
        **Machine Learning & Deployment**
        - Scikit-learn
        - Random Forest
        - Plotly
        - Streamlit
        - Joblib
        """)

    st.divider()

    # Best Model
    st.subheader("🏆 Best Model")

    st.success("""
    Random Forest Regression achieved the best performance
    among the four evaluated models.
    """)

    col1, col2, col3 = st.columns(3)

    col1.metric("Best Model", "Random Forest")
    col2.metric("R² Score", "92.42%")
    col3.metric("MAE", "4.78")

    st.divider()

    # Disclaimer
    st.subheader("⚠️ Disclaimer")

    st.info("""
    This application is developed for educational and analytical purposes.
    Predictions are estimates generated by a trained machine learning model
    and should not be treated as definitive academic outcomes.
    """)

    st.divider()

    st.caption("Gaming & Academic Performance Prediction | Machine Learning Project")

