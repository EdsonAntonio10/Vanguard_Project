import pandas as pd
import sys
import os
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from Notebooks.Clean_Data import get_cleaned_vanguard_data
import streamlit as st

st.set_page_config(page_title="Age New UI Analysis", layout="wide")

st.markdown(
    """
    <style>
    .stApp {
        background-color: #F0F2F5;
    }
    [data-testid="stMetric"] {
        background-color: white;
        padding: 15px;
        border-radius: 8px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    [data-testid="stMetricLabel"] p {
        color: black !important;
    }
    [data-testid="stMetricValue"] div {
        color: black !important;
    }
    [data-testid="stMetricDelta"] p {
        color: black !important;
    }
    [data-testid="stMetricDelta"] > div {
        padding: 4px 8px !important;
        border-radius: 6px !important;
    }
    </style>
    """,
    unsafe_allow_html=True
)

@st.cache_data(show_spinner=False)
def load_data():
    df = get_cleaned_vanguard_data(True)
    
    def check_successful_path(x):
        return x in ['perfect_path', 'successful_with_repeats']

    client_level = df.groupby('client_id').agg({
        'variation': 'first',
        'age': 'first',
        'path_category': lambda x: check_successful_path(x.iloc[0])
    }).rename(columns={'path_category': 'is_completed'}).reset_index()

    client_level = client_level.dropna(subset=['variation', 'age'])

    bins = [0, 25, 40, 60, 120]
    labels = ['Gen Z (Under 25)', 'Millennials (26-40)', 'Gen X (41-60)', 'Boomers/Retirees (60+)']
    client_level['age_group'] = pd.cut(client_level['age'], bins=bins, labels=labels)
    
    return client_level

loading_placeholder = st.empty()
loading_placeholder.markdown("""
    <style>
    .loader {
        border: 6px solid #f3f3f3;
        border-top: 6px solid #81191A;
        border-radius: 50%;
        width: 50px;
        height: 50px;
        animation: spin 1s linear infinite;
        margin: auto;
    }
    @keyframes spin {
        0% { transform: rotate(0deg); }
        100% { transform: rotate(360deg); }
    }
    .loader-container {
        display: flex;
        justify-content: center;
        align-items: center;
        height: 500px;
    }
    </style>
    <div class="loader-container">
        <div class="loader"></div>
    </div>
""", unsafe_allow_html=True)

df = load_data()
loading_placeholder.empty()

test_rate = df[df['variation'] == 'Test']['is_completed'].mean() * 100
control_rate = df[df['variation'] == 'Control']['is_completed'].mean() * 100

test_df = df[df['variation'] == 'Test']
avg_age_completed = test_df[test_df['is_completed'] == True]['age'].mean()
avg_age_failed = test_df[test_df['is_completed'] == False]['age'].mean()

with st.sidebar:
    logo_path = os.path.join(os.path.dirname(__file__), 'vanguard.jpg')
    if os.path.exists(logo_path):
        st.image(logo_path, width=80)
    st.markdown("<h2 style='color: #81191A; margin-top: -10px; padding-bottom: 0;'>Vanguard Age Demographics Dashboard</h2>", unsafe_allow_html=True)
    st.markdown("<p style='color: #FFFFFF;'>This dashboard visualizes the impact of the new UI across different age demographics.</p>", unsafe_allow_html=True)
    
    st.markdown("---")
    menu_options = [
        "Completion Rate by Age Group & Variation",
        "Age Differences in the New UI",
        "Density of User Ages"
    ]
    menu_selection = st.radio("Select Chart to View:", menu_options)

col_k1, col_k2 = st.columns(2)

with col_k1:
    st.metric("Overall Test Completion Rate", f"{test_rate:.1f}%", f"{(test_rate - control_rate):.1f}% vs Control")

with col_k2:
    st.metric("Avg Age of Successful Users", f"{avg_age_completed:.1f} yrs", f"{(avg_age_completed - avg_age_failed):.1f} yrs vs Drop-offs", delta_color="inverse")

st.divider()

if menu_selection == menu_options[0]:
    st.markdown("<h2 style='color: #81191A;'>Completion Rate by Age Group & Variation</h2>", unsafe_allow_html=True)
    st.markdown("<p style='color: #000000;'>Shows that the <b>Test UI outperformed the Control UI</b> across all age categories.</p>", unsafe_allow_html=True)
    
    completion_rates = df.groupby(['age_group', 'variation'], observed=False)['is_completed'].mean().reset_index()
    completion_rates['is_completed'] = completion_rates['is_completed'] * 100
    
    fig1, ax1 = plt.subplots(figsize=(10, 5))
    sns.barplot(data=completion_rates, x='age_group', y='is_completed', hue='variation', palette={'Control': '#B0B0B0', 'Test': '#81191A'}, ax=ax1)
    ax1.set_title('Process Completion Rate by Age Group')
    ax1.set_ylabel('Completion Rate (%)')
    ax1.set_xlabel('Age Group')
    ax1.set_ylim(0, 100)
    
    for p in ax1.patches:
        if p.get_width() > 0:
            ax1.annotate(format(p.get_height(), '.1f') + '%', 
                           (p.get_x() + p.get_width() / 2., p.get_height()), 
                           ha = 'center', va = 'center', 
                           xytext = (0, 9), 
                           textcoords = 'offset points')
    
    st.pyplot(fig1)

elif menu_selection == menu_options[1]:
    st.markdown("<h2 style='color: #81191A;'>Age Differences in the New UI</h2>", unsafe_allow_html=True)
    st.markdown("<p style='color: #000000;'>Comparing age distributions for task completion across Test and Control groups.</p>", unsafe_allow_html=True)
    
    fig2, ax2 = plt.subplots(figsize=(8, 5))
    sns.boxplot(data=df, x='is_completed', y='age', hue='variation', palette={'Control': '#B0B0B0', 'Test': '#81191A'}, ax=ax2)
    ax2.set_xticklabels(['Dropped Off', 'Completed'])
    ax2.set_xlabel('Task Completion')
    ax2.set_ylabel('Age')
    ax2.set_title('Age Spread: Success vs Drop-off by Group')
    st.pyplot(fig2)

elif menu_selection == menu_options[2]:
    st.markdown("<h2 style='color: #81191A;'>Density of User Ages</h2>", unsafe_allow_html=True)
    st.markdown("<p style='color: #000000;'>Shows the density of ages for users who completed the process vs those who dropped off (Test UI).</p>", unsafe_allow_html=True)
    
    fig3, ax3 = plt.subplots(figsize=(8, 5))
    sns.kdeplot(data=test_df[test_df['is_completed'] == True], x='age', label='Completed', fill=True, color='#81191A', alpha=0.5, ax=ax3)
    sns.kdeplot(data=test_df[test_df['is_completed'] == False], x='age', label='Dropped Off', fill=True, color='#B0B0B0', alpha=0.5, ax=ax3)
    ax3.set_xlabel('Age')
    ax3.set_title('Density of User Ages')
    ax3.legend()
    st.pyplot(fig3)