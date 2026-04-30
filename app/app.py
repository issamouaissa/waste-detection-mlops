import requests
import streamlit as st
import pandas as pd
import folium
from streamlit_folium import st_folium

API_URL = "http://api:8000"

st.set_page_config(page_title="Waste Detection", layout="wide")

st.title("Waste Detection MLOps")
st.write("Upload an image to detect rubbish and visualize detections on a map.")

models_response = requests.get(f"{API_URL}/models")
models = [m["name"] for m in models_response.json()]

model_name = st.selectbox("Choose model", models)

uploaded_file = st.file_uploader("Upload image", type=["jpg", "jpeg", "png"])

latitude = st.number_input("Latitude", value=48.8566)
longitude = st.number_input("Longitude", value=2.3522)

if st.button("Predict"):
    if uploaded_file is None:
        st.error("Please upload an image.")
    else:
        files = {
            "image": (
                uploaded_file.name,
                uploaded_file.getvalue(),
                uploaded_file.type,
            )
        }

        data = {
            "latitude": latitude,
            "longitude": longitude,
            "model_name": model_name,
        }

        response = requests.post(f"{API_URL}/predict", files=files, data=data)

        if response.status_code == 200:
            result = response.json()
            st.success("Prediction completed")
            st.json(result)
        else:
            st.error(response.text)

st.subheader("Detection history")

history_response = requests.get(f"{API_URL}/history")

if history_response.status_code == 200:
    history = history_response.json()

    if len(history) > 0:
        df = pd.DataFrame(history)
        st.dataframe(df)

        m = folium.Map(location=[48.8566, 2.3522], zoom_start=12)

        for _, row in df.iterrows():
            color = "red" if row["source"] == "manual" else "orange"

            folium.Marker(
                location=[row["latitude"], row["longitude"]],
                popup=f"""
                Model: {row["model_name"]}<br>
                Confidence: {row["confiance"]}<br>
                Source: {row["source"]}
                """,
                icon=folium.Icon(color=color),
            ).add_to(m)

        st_folium(m, width=1000, height=500)
    else:
        st.info("No detections yet.")
else:
    st.error("Could not load history.")