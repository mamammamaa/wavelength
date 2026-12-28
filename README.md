# wavelength 🎧

Different songs. Same feeling.

Have you ever loved a song so much that you wished you could find more songs that sounded just like it? I was inspired by PCA and K-means clustering, which I learnt in class. Thus, I decided to build a music recommendation system that discovers similarities between songs based on their audio features.

## Project Overview

A content-based music recommendation system built using 89,740 unique Spotify tracks. The application allows users to search for a song, discover its musical profile and receive recommendations based on audio feature similarity.

## Tools and Technologies

- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- Streamlit
- Jupyter Notebook

## Methodology

1. **Data Cleaning:** Consolidated 114,000 observations into 89,740 unique tracks.
2. **Exploratory Data Analysis:** Investigated audio feature distributions, correlations and unusual observations.
3. **Principal Component Analysis:** Reduced nine audio features to five principal components, retaining 81.57% of total variance.
4. **K-means Clustering:** Identified six exploratory musical profiles using elbow and silhouette analysis.
5. **Nearest Neighbours:** Developed and compared two content-based recommendation models.
6. **Model Evaluation:** Evaluated recommendations across 100 randomly selected tracks.
7. **Application Development:** Built an interactive music discovery application using Streamlit.

## Musical Profiles

| Profile | Characteristics |
|---|---|
| Electronic Escape | Energetic and instrumental |
| Full Volume | Loud, energetic and fast-paced |
| Feel-Good Grooves | Danceable and upbeat |
| Quiet Moments | Soft, acoustic and instrumental |
| Acoustic Comfort | Mellow and acoustic |
| Beyond the Beat | Speech-oriented and live characteristics |

These profiles are exploratory interpretations rather than definitive music genres.

## Key Findings

- Energy and loudness exhibit a strong positive correlation.
- Five principal components retain 81.57% of the original variance.
- The original-feature recommendation model achieved a mean Euclidean distance of 0.6809, compared to 1.0876 for the PCA-based model.
- The PCA-based model produced a 59.73% higher average distance in the original standardised feature space.

The original-feature model was selected for recommendations, while PCA and K-means were retained for musical profiling.

## Run the Application Locally

Install the required libraries:

```bash
pip install -r requirements.txt
```

Launch the application from the repository root:

```bash
python -m streamlit run App/app.py
```

## Limitations

- Audio similarity does not necessarily reflect individual listening preferences.
- Model evaluation favours similarity in the original feature space.
- Musical profiles overlap and are not definitive genres.
- Recommendations are limited to tracks available in the dataset.

## Data Source

[Spotify Tracks Dataset — Maharshi Pandya](https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset)

The derived database is distributed under the [Open Database License v1.0](https://opendatacommons.org/licenses/odbl/1-0/). See [dataset attribution and licensing](Data/LICENSE.md) for further details.

## Try It Yourself

[Launch the interactive application](https://same-wavelength.streamlit.app/)

Search your favourite song and discover its musical
profile and explore similar tracks!
