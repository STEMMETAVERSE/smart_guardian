
import streamlit as st
import cv2
import pandas as pd
import tempfile
import os
import numpy as np
from PIL import Image
from io import BytesIO
from huggingface_hub import InferenceClient
from datetime import datetime

# -----------------------------------
# 1. APPLICATION CONFIGURATION
# -----------------------------------

st.set_page_config(
    page_title="Smart Guardian",
    page_icon="🛡️",
    layout="wide"
)

st.title("🛡️ SMART GUARDIAN")
st.subheader("AI-Assisted School Safety Monitoring System")

st.caption(
    "An experimental computer vision application "
    "for flagging potentially concerning interactions."
)

# -----------------------------------
# 2. CONNECT TO HUGGING FACE
# -----------------------------------

HF_TOKEN = st.secrets["HF_TOKEN"]

MODEL_ID = "openai/clip-vit-large-patch14"

client = InferenceClient(
    provider="auto",
    api_key=HF_TOKEN,
    timeout=60
)

# -----------------------------------
# 3. DEFINE CANDIDATE LABELS
# -----------------------------------

CANDIDATE_LABELS = [
    "two people walking together",
    "students having a normal conversation",
    "students standing together calmly",
    "one person pushing another person",
    "one person hitting another person",
    "two people physically fighting",
    "a person falling to the ground",
    "a group surrounding one person"
]

CONCERNING_LABELS = {
    "one person pushing another person",
    "one person hitting another person",
    "two people physically fighting",
    "a person falling to the ground",
    "a group surrounding one person"
}

# -----------------------------------
# 4. AI IMAGE ANALYSIS FUNCTION
# -----------------------------------

def analyse_frame(frame):

    image = Image.fromarray(
        cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    )

    image_buffer = BytesIO()
    image.save(image_buffer, format="JPEG")

    image_bytes = image_buffer.getvalue()

    results = client.zero_shot_image_classification(
        image=image_bytes,
        candidate_labels=CANDIDATE_LABELS,
        model=MODEL_ID
    )

    # Convert model results into a normal dictionary
    predictions = []

    for item in results:

        if isinstance(item, dict):
            label = item["label"]
            score = item["score"]
        else:
            label = item.label
            score = item.score

        predictions.append({
            "label": label,
            "score": float(score)
        })

    predictions.sort(
        key=lambda x: x["score"],
        reverse=True
    )

    return predictions


# -----------------------------------
# 5. VIDEO PROCESSING FUNCTION
# -----------------------------------

def process_video(video_path, threshold):

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        raise ValueError("Unable to open uploaded video.")

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    if fps <= 0 or total_frames <= 0:
        cap.release()
        raise ValueError("Invalid video file.")

    duration = total_frames / fps

    # Sample up to 12 frames across the video
    number_of_samples = min(
        12,
        max(1, int(duration))
    )

    sample_times = np.linspace(
        0,
        max(0, duration - 0.1),
        number_of_samples
    )

    records = []

    progress = st.progress(0)

    for index, timestamp in enumerate(sample_times):

        cap.set(
            cv2.CAP_PROP_POS_MSEC,
            float(timestamp * 1000)
        )

        success, frame = cap.read()

        if not success:
            continue

        predictions = analyse_frame(frame)

        top_prediction = predictions[0]

        label = top_prediction["label"]
        confidence = top_prediction["score"]

        # Flag only if the highest scoring class
        # is one of the concerning categories.
        is_alert = (
            label in CONCERNING_LABELS
            and confidence >= threshold
        )

        image_rgb = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        image = Image.fromarray(image_rgb)

        records.append({
            "Timestamp": round(float(timestamp), 2),
            "Prediction": label,
            "Confidence": round(confidence * 100, 2),
            "Status": (
                "REVIEW REQUIRED"
                if is_alert
                else "No alert"
            ),
            "Image": image
        })

        progress.progress(
            (index + 1) / number_of_samples
        )

    cap.release()
    progress.empty()

    return records


# -----------------------------------
# 6. SIDEBAR SETTINGS
# -----------------------------------

st.sidebar.header("Monitoring Settings")

camera_location = st.sidebar.selectbox(
    "Camera Location",
    [
        "School Corridor A",
        "School Playground",
        "School Entrance",
        "School Staircase"
    ]
)

threshold = st.sidebar.slider(
    "Alert confidence threshold",
    min_value=0.10,
    max_value=0.90,
    value=0.35,
    step=0.05
)

st.sidebar.info(
    "Threshold is experimental. "
    "It must be calibrated using controlled test videos."
)

# -----------------------------------
# 7. VIDEO UPLOAD
# -----------------------------------

st.header("📹 Video Monitoring")

uploaded_file = st.file_uploader(
    "Upload a school monitoring video",
    type=["mp4", "avi", "mov"]
)

if uploaded_file is not None:

    st.video(uploaded_file)

    if st.button(
        "🔍 Analyse Video",
        type="primary"
    ):

        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=".mp4"
        ) as temp_file:

            temp_file.write(
                uploaded_file.getvalue()
            )

            video_path = temp_file.name

        try:

            with st.spinner(
                "AI is analysing the video..."
            ):

                records = process_video(
                    video_path,
                    threshold
                )

            st.session_state["records"] = records

            st.session_state["location"] = (
                camera_location
            )

            st.session_state["analysis_time"] = (
                datetime.now().strftime(
                    "%d-%m-%Y %H:%M:%S"
                )
            )

        except Exception as error:

            st.error(
                f"Analysis failed: {error}"
            )

        finally:

            if os.path.exists(video_path):
                os.remove(video_path)


# -----------------------------------
# 8. TEACHER DASHBOARD
# -----------------------------------

if "records" in st.session_state:

    records = st.session_state["records"]

    alerts = [
        record for record in records
        if record["Status"] == "REVIEW REQUIRED"
    ]

    st.divider()

    st.header("📊 Teacher Dashboard")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Frames Analysed",
        len(records)
    )

    col2.metric(
        "Potential Incidents",
        len(alerts)
    )

    col3.metric(
        "Camera Location",
        st.session_state["location"]
    )

    st.caption(
        "Analysis completed: "
        + st.session_state["analysis_time"]
    )

    # --------------------------------
    # 9. INCIDENT ALERTS
    # --------------------------------

    st.subheader("🚨 Incident Alerts")

    if alerts:

        for number, alert in enumerate(alerts):

            with st.expander(
                f"⚠️ Potential incident "
                f"at {alert['Timestamp']} seconds",
                expanded=True
            ):

                st.image(
                    alert["Image"],
                    width=400
                )

                st.write(
                    "**AI prediction:**",
                    alert["Prediction"]
                )

                st.write(
                    "**Model score:**",
                    f"{alert['Confidence']}%"
                )

                st.write(
                    "**Location:**",
                    st.session_state["location"]
                )

                st.warning(
                    "AI-generated flag only. "
                    "An authorised staff member "
                    "must review the evidence."
                )

                decision = st.radio(
                    "Teacher review",
                    [
                        "Pending review",
                        "Verified concern",
                        "False alert",
                        "Unable to determine"
                    ],
                    key=f"review_{number}"
                )

                if st.button(
                    "Save Review",
                    key=f"save_{number}"
                ):

                    st.session_state[
                        f"decision_{number}"
                    ] = decision

                    st.success(
                        f"Review recorded: {decision}"
                    )

    else:

        st.success(
            "No potential incidents were flagged "
            "in the sampled frames."
        )

    # --------------------------------
    # 10. FRAME ANALYSIS TABLE
    # --------------------------------

    st.divider()

    st.subheader("📋 Complete AI Analysis")

    table_data = []

    for record in records:

        table_data.append({
            "Timestamp (sec)": record["Timestamp"],
            "AI Prediction": record["Prediction"],
            "Confidence (%)": record["Confidence"],
            "Status": record["Status"]
        })

    df = pd.DataFrame(table_data)

    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True
    )

    # --------------------------------
    # 11. DOWNLOAD REPORT
    # --------------------------------

    csv_data = df.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        "⬇️ Download Incident Report",
        data=csv_data,
        file_name="smart_guardian_report.csv",
        mime="text/csv"
    )

else:

    st.info(
        "Upload a short video and click "
        "'Analyse Video' to begin monitoring."
    )

# -----------------------------------
# 12. FOOTER
# -----------------------------------

st.divider()

st.caption(
    "Smart Guardian | AI-Assisted School Safety "
    "| Experimental MVP | Human verification required"
)
