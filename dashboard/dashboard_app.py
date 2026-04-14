import streamlit as st
import requests
import pandas as pd
import plotly.express as px
import time
from PIL import Image
from io import BytesIO

# Configuration
API_URL = "http://127.0.0.1:8000"

st.set_page_config(page_title="RiverWaste-AI Dashboard", layout="wide")
st.title("🚯 RiverWaste-AI Dashboard")

st.markdown("""
Monitor and track waste flowing in water bodies in real-time.
""")

# Sidebar controls
st.sidebar.header("Controls")
video_source = st.sidebar.text_input("Video Source (0 for webcam, or file path)", value="0")

col1, col2 = st.sidebar.columns(2)
with col1:
    if st.button("Start Detection"):
        res = requests.post(f"{API_URL}/start_detection", params={"source": video_source})
        if res.status_code == 200:
            st.toast("Detection Started!")

with col2:
    if st.button("Stop Detection"):
        res = requests.post(f"{API_URL}/stop_detection")
        if res.status_code == 200:
            st.toast("Detection Stopped!")

# Layout
col_video, col_stats = st.columns([2, 1])

# Placeholders
with col_video:
    st.subheader("Live Feed")
    video_placeholder = st.empty()

with col_stats:
    st.subheader("Real-time Statistics")
    total_stat = st.empty()
    chart_placeholder1 = st.empty()
    chart_placeholder2 = st.empty()

# Polling loop
while True:
    try:
        # Fetch stats
        stats_resp = requests.get(f"{API_URL}/get_statistics")
        if stats_resp.status_code == 200:
            stats = stats_resp.json()
            
            with col_stats:
                total_stat.metric("Total Waste Count", stats["total_detected"])
                
                if stats["by_category"]:
                    df_category = pd.DataFrame(list(stats["by_category"].items()), columns=['Category', 'Count'])
                    fig1 = px.pie(df_category, names='Category', values='Count', title="Waste by Category", hole=0.3)
                    chart_placeholder1.plotly_chart(fig1, use_container_width=True)
                
                if stats["by_direction"]:
                    df_direction = pd.DataFrame(list(stats["by_direction"].items()), columns=['Direction', 'Count'])
                    fig2 = px.bar(df_direction, x='Direction', y='Count', title="Flow Direction", color='Direction')
                    chart_placeholder2.plotly_chart(fig2, use_container_width=True)
        
        # Fetch latest frame ONLY if running
        if stats.get("is_running"):
            frame_resp = requests.get(f"{API_URL}/get_latest_frame")
            if frame_resp.status_code == 200:
                image = Image.open(BytesIO(frame_resp.content))
                video_placeholder.image(image, channels="BGR", use_container_width=True)
            else:
                video_placeholder.text("Waiting for video stream...")
        else:
            video_placeholder.text("Detection is stopped. Press 'Start Detection' to begin.")

    except requests.exceptions.ConnectionError:
        st.error("Cannot connect to API Server. Ensure FastAPI is running.")
        time.sleep(2)
        
    time.sleep(0.1) # polling interval, ~10 FPS
