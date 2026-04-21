import streamlit as st
import cv2
import tempfile
import os
from ultralytics import YOLO
from cap_from_youtube import cap_from_youtube

# --- Enhanced Custom CSS for Modern, Interactive Dark Theme ---
st.markdown(
    """
    <style>
    html, body, .main {
        background: linear-gradient(135deg, #181c24 0%, #232a36 100%) !important;
        color: #e5e7eb !important;
    }
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        border-radius: 18px;
        box-shadow: 0 4px 24px 0 rgba(0,0,0,0.18);
        background: #232a36 !important;
        animation: fadeIn 1.2s;
        color: #e5e7eb !important;
    }
    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(30px); }
        to { opacity: 1; transform: translateY(0); }
    }
    .stButton>button {
        border-radius: 8px;
        background: linear-gradient(90deg, #2563eb 60%, #60a5fa 100%);
        color: #fff;
        font-weight: 600;
        padding: 0.5em 1.5em;
        margin-top: 0.5em;
        box-shadow: 0 2px 8px 0 rgba(37,99,235,0.18);
        transition: background 0.2s, transform 0.2s;
        border: none;
    }
    .stButton>button:hover {
        background: linear-gradient(90deg, #1e40af 60%, #2563eb 100%);
        transform: scale(1.04);
    }
    .stSlider>div>div>div>div {
        background: #2563eb !important;
    }
    .stSidebar {
        background: #1a202c !important;
        border-right: 2px solid #232a36;
        box-shadow: 2px 0 12px 0 rgba(0,0,0,0.10);
        color: #e5e7eb !important;
    }
    .stImage>img {
        border-radius: 16px;
        box-shadow: 0 2px 16px 0 rgba(37,99,235,0.18);
        transition: box-shadow 0.2s, transform 0.2s;
    }
    .stImage>img:hover {
        box-shadow: 0 4px 32px 0 rgba(37,99,235,0.28);
        transform: scale(1.01);
    }
    .sidebar-content ul {
        padding-left: 1.2em;
    }
    .sidebar-content li {
        margin-bottom: 0.5em;
        font-size: 1.05em;
        color: #cbd5e1;
    }
    .st-bb, .st-c0, .st-c1, .st-c2, .st-c3, .st-c4, .st-c5, .st-c6, .st-c7, .st-c8, .st-c9 {
        border: none !important;
    }
    h1, h2, h3, h4, h5, h6, .stMarkdown, .stText, .stSubheader, .stHeader {
        color: #e5e7eb !important;
    }
    .stAlert, .stWarning, .stSuccess, .stInfo {
        background: #232a36 !important;
        color: #e5e7eb !important;
        border-radius: 8px;
    }
    a, a:visited {
        color: #60a5fa !important;
        text-decoration: underline;
    }
    a:hover {
        color: #93c5fd !important;
    }
    </style>
    """,
    unsafe_allow_html=True
)

st.set_page_config(page_title="YOLO Video App", layout="wide")

# --- Header Section ---
st.markdown(
    """
    <h1 style='font-size:2.5rem; color:#2563eb; font-weight:800; margin-bottom:0.2em;'>🚀 YOLO Multi-Source Video Detection</h1>
    <p style='font-size:1.2rem; color:#334155; margin-bottom:2em;'>Detect objects in real-time from YouTube, RTSP, or local video files using YOLOv8. Enjoy a modern, interactive UI!</p>
    """,
    unsafe_allow_html=True
)

# --- Sidebar Configuration ---


# --- Enhanced Main Page Source Settings (Modern Card Layout) ---
st.markdown("""
<div style='margin-bottom:2em; padding:2em 2.2em; background:rgba(30,34,44,0.98); border-radius:18px; box-shadow:0 4px 32px 0 rgba(37,99,235,0.18); transition: box-shadow 0.2s;'>
    <h2 style='color:#60a5fa; margin-bottom:1.2em; letter-spacing:0.5px; font-weight:800;'>🎬 Video Detection Source Settings</h2>
    <div style='display:flex; flex-wrap:wrap; gap:2.5em; align-items:flex-end;'>
        <div style='min-width:220px;'>
            <span style='color:#a5b4fc; font-size:1.1em;'>🔘 Source Type</span><br/>
        </div>
        <div style='min-width:220px;'>
            <span style='color:#a5b4fc; font-size:1.1em;'>📤 Upload Local Video</span><br/>
        </div>
        <div style='min-width:320px;'>
            <span style='color:#a5b4fc; font-size:1.1em;'>🔗 Video Link</span><br/>
        </div>
        <div style='min-width:220px;'>
            <span style='color:#a5b4fc; font-size:1.1em;'>🎯 Confidence Threshold</span><br/>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

# Streamlit widgets for each setting (horizontal, line by line, with spacing)
col_src, col_upload, col_link, col_conf = st.columns([1,1,2,1], gap="large")
with col_src:
    source_type = st.radio("Source Type", ("Video Link", "Upload Local Video"), label_visibility="visible", help="Choose between a video link or uploading a local file.")
with col_upload:
    uploaded_file = st.file_uploader("Upload Local Video", type=["mp4", "mov", "avi", "mkv"], label_visibility="visible")
with col_link:
    video_url = st.text_input("Video Link (YouTube/RTSP)", "https://www.youtube.com", label_visibility="visible", help="Paste a YouTube or RTSP video link.")
with col_conf:
    conf_threshold = st.slider("Confidence Threshold", 0.0, 1.0, 0.4, help="Set the minimum confidence for detections.", label_visibility="visible")

# --- Load Model ---
@st.cache_resource
def load_model():
    return YOLO("yolov8n.pt")

model = load_model()

# --- Main Layout: Columns for Video and Info ---

# --- Sidebar: Detection Status and Source Selection ---
st.sidebar.markdown("---")
st.sidebar.subheader("Detection Status")
status_placeholder = st.sidebar.empty()
st.sidebar.markdown("""
<ul style='color:#475569; font-size:1rem;'>
    <li>Supports YouTube, RTSP, and local files</li>
    <li>Real-time object detection with YOLOv8</li>
    <li>Adjust confidence threshold for precision</li>
</ul>
""", unsafe_allow_html=True)

# --- Main Layout: Video and Controls ---

col1, col2 = st.columns([2, 1], gap="large")

cap = None
tfile = None

# --- Source Selection Logic (main page input, logic here) ---
run_detection = False
cap = None
tfile = None
error_message = None
error_approach = None
if source_type == "Video Link" and video_url and video_url.strip() != "https://www.youtube.com":
    try:
        cap = cap_from_youtube(video_url, '720p')
        run_detection = True
    except Exception as e:
        error_message = f"Video Link Error: {e}"
        error_approach = (
            "- Ensure the link is a valid YouTube or RTSP URL.\n"
            "- Check your internet connection.\n"
            "- Try a different video link.\n"
            "- If the video is private or region-locked, use a public video."
        )
elif source_type == "Upload Local Video" and uploaded_file is not None:
    try:
        tfile = tempfile.NamedTemporaryFile(delete=False)
        tfile.write(uploaded_file.read())
        cap = cv2.VideoCapture(tfile.name)
        if not cap.isOpened():
            raise ValueError("Could not open the uploaded video file. It may be corrupted or in an unsupported format.")
        run_detection = True
    except Exception as e:
        error_message = f"Local File Error: {e}"
        error_approach = (
            "- Ensure the file is a supported video format (mp4, mov, avi, mkv).\n"
            "- Try uploading a different file.\n"
            "- Check that the file is not corrupted."
        )

# --- Error Display Section ---
if error_message:
    st.error(error_message)
    st.markdown("**How to resolve:**", unsafe_allow_html=True)
    st.markdown(f"<pre style='background:#232a36; color:#fca5a5; border-radius:8px; padding:1em; font-size:1em;'>{error_approach}</pre>", unsafe_allow_html=True)

# --- Video Display and Processing ---
with col1:
    FRAME_WINDOW = st.empty()
    if run_detection and cap is not None:
        frame_count = 0
        spinner = st.spinner("Processing video... Please wait.")
        with spinner:
            while cap.isOpened():
                success, frame = cap.read()
                if not success:
                    status_placeholder.warning("Finished processing or video end reached.")
                    break
                # YOLO Inference
                results = model.predict(source=frame, conf=conf_threshold, verbose=False)
                annotated_frame = results[0].plot()
                rgb_frame = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
                FRAME_WINDOW.image(rgb_frame, width=720, caption=f"Frame {frame_count+1}")
                frame_count += 1
                # Allow stopping mid-stream
                if not run_detection:
                    status_placeholder.info("Detection stopped by user.")
                    break
            cap.release()
            if source_type == "Upload Local Video" and tfile is not None:
                os.unlink(tfile.name)
        status_placeholder.success(":white_check_mark: Detection complete! All frames processed.")
        FRAME_WINDOW.empty()  # Remove any extra lines or images at the end

# --- Footer ---
st.markdown("""
<hr style='margin-top:2em; margin-bottom:1em; border:1px solid #e5e7eb;'>
<div style='text-align:center; color:#64748b; font-size:0.95rem;'>
    <b>Sample YouTube Shorts:</b><br>
    <a href='https://www.youtube.com/shorts/C6dgplq8MJk' target='_blank'>C6dgplq8MJk</a> |
    <a href='https://www.youtube.com/shorts/-iLwwvqJsDA' target='_blank'>-iLwwvqJsDA</a> |
    <a href='https://www.youtube.com/shorts/Aj3ize9fNbg' target='_blank'>Aj3ize9fNbg</a> |
    <a href='https://www.youtube.com/shorts/FCPO7DSKsQ4' target='_blank'>FCPO7DSKsQ4</a> |
    <a href='https://www.youtube.com/shorts/ntJl6rIOKOc' target='_blank'>ntJl6rIOKOc</a> |
    <a href='https://www.youtube.com/shorts/cWVV-7cPuh0' target='_blank'>cWVV-7cPuh0</a>
</div>
""", unsafe_allow_html=True)