import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors

st.set_page_config(
    page_title="On the Same Wavelength",
    page_icon="🎧",
    layout="wide"
)

st.title("On the Same Wavelength")
st.markdown("Different songs. Same feeling.")

st.write("Discover your next favourite song through data!")


@st.cache_data
def load_data():
    path = Path(__file__).resolve().parent.parent
    return pd.read_csv(path / "Data" / "tracks_cleaned.csv")


df = load_data()

st.metric("Tracks to discover", f"{len(df):,}")

features = [
    "danceability", "energy", "loudness",
    "speechiness", "acousticness", "instrumentalness",
    "liveness", "valence", "tempo"
]


@st.cache_resource
def build_model(data):
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(data[features])

    model = NearestNeighbors(metric="euclidean")
    model.fit(X_scaled)

    return model, X_scaled


model, X_scaled = build_model(df)

st.subheader("Find your favourite song")

song_index = st.selectbox(
    "Search for a song or artist",
    options=df.index,
    format_func=lambda i: (
        f"{df.loc[i, 'track_name']} — {df.loc[i, 'artists']}"
    ),
    index=None,
    placeholder="Type to search..."
)

if song_index is not None:

    selected = df.iloc[song_index]

    st.subheader(selected["track_name"])
    st.write(selected["artists"].replace(";", ", "))
    st.write("Musical profile:", selected["musical_profile"])

    if st.button("Find similar songs", type="primary"):

        distances, indices = model.kneighbors(
            X_scaled[song_index:song_index+1],
            n_neighbors=100
        )

        recommendations = df.iloc[indices[0]].copy()
        recommendations["distance"] = distances[0]

        recommendations = recommendations[
            ~(
                (recommendations["track_name"] == selected["track_name"]) &
                (recommendations["artists"] == selected["artists"])
            )
        ]

        recommendations = recommendations.drop_duplicates(
            subset=["track_name", "artists"]
        ).head(10)

        st.subheader("Songs on your wavelength")
        st.caption("Your next favourite song might be here.")

        for rank, (_, song) in enumerate(recommendations.iterrows(), 1):

            with st.container(border=True):

                col1, col2, col3 = st.columns([1, 7, 2])

                with col1:
                    st.markdown(f"### {rank:02d}")

                with col2:
                    st.markdown(f"**{song['track_name']}**")
                    st.caption(song["artists"].replace(";", ", "))
                    st.caption(f"♫ {song['musical_profile']}")

                with col3:
                    st.link_button(
                        "Listen ↗",
                        f"https://open.spotify.com/track/{song['track_id']}"
                    )
