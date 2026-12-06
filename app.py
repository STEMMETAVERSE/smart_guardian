
import streamlit as st
import os
import cv2
import tempfile
import numpy as np
import pandas as pd
import time
import random

from pathlib import Path
from collections import defaultdict
from ultralytics import YOLO
from google import genai
from google.genai import types


# ==========================================
# 1. CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Smart Guardian",
    page_icon="🛡️",
    layout="wide"
)

MODEL_NAME = "gemini-3.8-flash"

FRAME_INTERVAL = 3
MAX_PROCESSED_FRAMES = 1800
MOVEMENT_THRESHOLD = 2.0
EVENT_COOLDOWN = 2.0

# ==========================================
# 2. GEMINI CLIENT
# ==========================================

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

try:
    if not GEMINI_API_KEY and "GEMINI_API_KEY" in st.secrets:
        GEMINI_API_KEY = st.secrets["GEMINI_API_KEY"]
except Exception:
    pass

client = (
    genai.Client(api_key=GEMINI_API_KEY)
    if GEMINI_API_KEY else None
)


# ==========================================
# 3. LOAD YOLO MODEL
# ==========================================

@st.cache_resource
def load_yolo():

    return YOLO("yolo26n-pose.pt")


# ==========================================
# 4. AI SYSTEM PROMPT
# ==========================================

GUARDIAN_PROMPT = """
You are Smart Guardian, an AI-assisted
school safety analysis assistant.

Interpret structured observations generated
by a local computer vision system.

Guidelines:

- Explain observations in simple language.
- Never conclude that bullying has occurred.
- Distinguish observed movement from inferred intent.
- Rapid arm movement does not prove aggression.
- A person falling does not prove assault.
- Consider false positives and missing context.
- Recommend human verification.
- Never label a student as a bully.
- Never recommend automatic punishment.

For every assessment provide:

1. Incident summary
2. Observed movement patterns
3. Potential safety concern
4. Confidence limitations
5. Recommended teacher action

Use a calm, professional and concise tone.
"""


# ==========================================
# 5. FALLBACK ASSESSMENT
# ==========================================

def generate_fallback_assessment(observations):

    if not observations:
        return """
        ### Incident Summary

        No movement events were flagged by the
        current computer vision rules.

        This does not establish that the video
        contains no safety concerns.

        ### Recommended Teacher Action

        Continue normal supervision and review
        the video if there are other concerns.
        """

    event_count = len(observations)

    people_pairs = set(
        (
            event["person_1"],
            event["person_2"]
        )
        for event in observations
    )

    timestamps = [
        event["timestamp"]
        for event in observations
    ]

    report = f"""
    ### 1. Incident Summary

    The computer vision system flagged
    {event_count} potential movement events.

    These are automated observations and
    are not verified incidents.

    ### 2. Observed Movement Patterns

    Rapid wrist movements were detected
    near another person's detected bounding box.

    The system identified {len(people_pairs)}
    distinct person-pairs.

    Flagged video timestamps range from
    {min(timestamps):.2f} to {max(timestamps):.2f}
    seconds.

    ### 3. Potential Safety Concern

    The observations may warrant closer
    examination of the corresponding video
    segments.

    ### 4. Confidence Limitations

    Wrist movement and proximity do not
    establish physical contact, aggression,
    intimidation or bullying.

    The system cannot determine intent or
    the context of an interaction.

    ### 5. Recommended Teacher Action

    - Review the original video around the
      flagged timestamps.
    - Examine the surrounding context.
    - Check whether the movement was part
      of ordinary activity or play.
    - Conduct human verification where needed.

    Do not draw disciplinary conclusions
    from automated movement observations.
    """

    return report


# ==========================================
# 6. GEMINI INCIDENT ASSESSMENT
# ==========================================

def generate_assessment(observations):

    if not client:
        return None, "Gemini API key is missing."

    # Limit the number of observations sent
    selected_observations = observations[:80]

    prompt = f"""
    Analyse the following observations generated
    by YOLO Pose from a school video.

    These are movement measurements, not
    verified incidents.

    Observations:

    {selected_observations}

    Prepare a teacher-facing incident assessment.

    Include:

    1. Incident summary
    2. Observed movement patterns
    3. Potential safety concern
    4. Confidence limitations
    5. Recommended teacher action

    Consider alternative explanations.

    Do not claim that bullying or assault occurred.
    Recommend human verification.
    """

    for attempt in range(3):

        try:

            response = client.models.generate_content(

                model=MODEL_NAME,

                contents=prompt,

                config=types.GenerateContentConfig(
                    system_instruction=GUARDIAN_PROMPT,
                    max_output_tokens=500,
                    temperature=0.3
                )
            )

            if response.text:
                return response.text, None

            return None, "Gemini returned an empty response."

        except Exception as e:

            error = str(e)

            temporary_error = any(
                code in error
                for code in [
                    "503",
                    "429",
                    "500",
                    "502",
                    "504",
                    "UNAVAILABLE",
                    "RESOURCE_EXHAUSTED"
                ]
            )

            if temporary_error:

                if attempt < 2:

                    wait_time = (
                        (2 ** attempt)
                        + random.uniform(0, 1)
                    )

                    time.sleep(wait_time)

                    continue

                return None, (
                    "Gemini is temporarily unavailable "
                    "or its request limit has been reached."
                )

            return None, error

    return None, "Assessment could not be generated."


# ==========================================
# 7. YOLO VIDEO ANALYSIS
# ==========================================

def analyse_video(video_path, progress_bar):

    model = load_yolo()

    cap = cv2.VideoCapture(video_path)

    fps = cap.get(cv2.CAP_PROP_FPS)

    total_frames = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    if not cap.isOpened() or fps <= 0:
        cap.release()
        raise ValueError("Unable to read the uploaded video.")

    previous_wrist = {}

    last_event_time = {}

    observations = []

    frame_number = 0
    processed_frames = 0

    try:

        while cap.isOpened():

            success, frame = cap.read()

            if not success:
                break

            frame_number += 1

            if frame_number % FRAME_INTERVAL != 0:
                continue

            processed_frames += 1

            if processed_frames > MAX_PROCESSED_FRAMES:
                break

            timestamp = frame_number / fps

            results = model.track(
                frame,
                persist=True,
                tracker="bytetrack.yaml",
                classes=[0],
                conf=0.35,
                verbose=False
            )

            result = results[0]

            if (
                result.keypoints is None
                or result.boxes is None
                or result.boxes.id is None
            ):

                progress_bar.progress(
                    min(
                        processed_frames /
                        MAX_PROCESSED_FRAMES,
                        1.0
                    )
                )

                continue

            keypoints = (
                result.keypoints.data.cpu().numpy()
            )

            ids = (
                result.boxes.id.int().cpu().tolist()
            )

            boxes = (
                result.boxes.xyxy.cpu().numpy()
            )

            people = []

            for i, person_id in enumerate(ids):

                people.append({

                    "id": person_id,

                    "keypoints": keypoints[i],

                    "box": boxes[i]

                })

            # Analyse wrist movements

            for person in people:

                person_id = person["id"]

                points = person["keypoints"]

                box = person["box"]

                body_height = max(
                    box[3] - box[1],
                    1
                )

                for wrist_index in [9, 10]:

                    wrist = points[wrist_index]

                    if wrist[2] < 0.35:
                        continue

                    current = wrist[:2]

                    key = (person_id, wrist_index)

                    if key in previous_wrist:

                        old_position, old_time = (
                            previous_wrist[key]
                        )

                        elapsed = timestamp - old_time

                        if elapsed > 0:

                            distance = np.linalg.norm(
                                current - old_position
                            )

                            speed = (
                                distance / elapsed
                            ) / body_height

                            if speed > MOVEMENT_THRESHOLD:

                                for other in people:

                                    if other["id"] == person_id:
                                        continue

                                    x1, y1, x2, y2 = (
                                        other["box"]
                                    )

                                    margin = (
                                        body_height * 0.15
                                    )

                                    near_other = (

                                        x1 - margin
                                        <= current[0]
                                        <= x2 + margin

                                        and

                                        y1 - margin
                                        <= current[1]
                                        <= y2 + margin

                                    )

                                    if near_other:

                                        pair_key = (
                                            person_id,
                                            other["id"],
                                            wrist_index
                                        )

                                        previous_event = (
                                            last_event_time.get(
                                                pair_key,
                                                -999
                                            )
                                        )

                                        # Avoid repetitive alerts
                                        if (
                                            timestamp -
                                            previous_event
                                            < EVENT_COOLDOWN
                                        ):
                                            continue

                                        observations.append({

                                            "timestamp": round(
                                                timestamp, 2
                                            ),

                                            "person_1": person_id,

                                            "person_2": other["id"],

                                            "movement":
                                            "Rapid wrist movement near another person",

                                            "speed": round(
                                                float(speed), 2
                                            )

                                        })

                                        last_event_time[
                                            pair_key
                                        ] = timestamp

                    previous_wrist[key] = (
                        current.copy(),
                        timestamp
                    )

            # Update progress

            if total_frames > 0:

                progress = min(
                    frame_number / total_frames,
                    1.0
                )

                progress_bar.progress(progress)

    finally:

        cap.release()

    progress_bar.progress(1.0)

    return observations, processed_frames


# ==========================================
# 8. STREAMLIT USER INTERFACE
# ==========================================

st.title("🛡️ SMART GUARDIAN")

st.subheader(
    "AI-Powered School Safety Monitoring System"
)

st.write(
    """
    An experimental AI-assisted system that analyses
    human movement patterns and flags observations
    for teacher review.
    """
)

st.info(
    "This prototype does not detect or prove bullying. "
    "All flagged observations require human verification."
)


# ==========================================
# 9. VIDEO UPLOAD
# ==========================================

st.header("📹 Upload School Video")

video = st.file_uploader(

    "Choose a video file",

    type=["mp4", "avi", "mov"],

    help="Use short, staged demonstration videos."
)


# ==========================================
# 10. RUN ANALYSIS
# ==========================================

if video is not None:

    st.video(video)

    if st.button(
        "🔍 Analyse School Video",
        type="primary"
    ):

        suffix = Path(video.name).suffix.lower()

        if suffix not in [".mp4", ".avi", ".mov"]:
            suffix = ".mp4"

        video_path = None

        try:

            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=suffix
            ) as temp:

                temp.write(video.getvalue())

                video_path = temp.name

            st.subheader("YOLO Video Analysis")

            progress_bar = st.progress(0)

            with st.spinner(
                "YOLO is analysing video movements..."
            ):

                observations, processed_frames = (
                    analyse_video(
                        video_path,
                        progress_bar
                    )
                )

            st.success(
                "Computer vision analysis completed!"
            )

            if processed_frames >= MAX_PROCESSED_FRAMES:

                st.warning(
                    "The processing limit was reached. "
                    "The analysis covers only the beginning "
                    "of the video."
                )

            st.metric(
                "Potential Movement Events",
                len(observations)
            )

            st.metric(
                "Frames Analysed",
                processed_frames
            )

            if observations:

                df = pd.DataFrame(observations)

                st.subheader(
                    "📊 Computer Vision Results"
                )

                st.dataframe(
                    df,
                    use_container_width=True
                )

                st.download_button(

                    "Download Movement Report",

                    data=df.to_csv(
                        index=False
                    ),

                    file_name="guardian_report.csv",

                    mime="text/csv"

                )

            else:

                st.info(
                    "No movement events were flagged "
                    "by the current detection rules."
                )

            # ==================================
            # 11. AI INCIDENT ASSESSMENT
            # ==================================

            st.divider()

            st.header("🤖 AI Incident Assessment")

            if observations:

                answer = None
                error_message = None

                if client:

                    with st.spinner(
                        "Generating Gemini assessment..."
                    ):

                        answer, error_message = (
                            generate_assessment(
                                observations
                            )
                        )

                if answer:

                    st.success(
                        "Gemini assessment generated!"
                    )

                    st.markdown(answer)

                else:

                    if error_message:

                        st.warning(
                            f"AI service unavailable: "
                            f"{error_message}"
                        )

                    st.info(
                        "Using the built-in Python "
                        "assessment instead."
                    )

                    fallback = (
                        generate_fallback_assessment(
                            observations
                        )
                    )

                    st.markdown(fallback)

            else:

                st.info(
                    "No movement observations were "
                    "generated. No incident assessment "
                    "is necessary."
                )

        except Exception as e:

            st.error(
                f"System Response: {str(e)}"
            )

        finally:

            if (
                video_path
                and os.path.exists(video_path)
            ):

                os.remove(video_path)


# ==========================================
# 12. FOOTER
# ==========================================

st.divider()

st.caption(
    "Smart Guardian | YOLO26 Pose + ByteTrack + "
    "Optional Gemini AI | Human verification required"
)
