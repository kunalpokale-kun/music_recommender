#  AI Music Recommendation System

A deep learning-based music recommendation system that suggests songs similar to a given track using audio features and hybrid similarity techniques.

---

##  Features

-  Content-based music recommendation
-  Deep learning embeddings using Autoencoder (PyTorch)
-  Hybrid similarity (Embeddings + Feature similarity)
-  Explainable recommendations
-  Interactive UI built with Streamlit
-  Smart search (case-insensitive + suggestions)

---

##  How It Works

1. **Data Preprocessing**
   - Removed duplicates & null values
   - Filtered songs based on popularity, energy, and danceability

2. **Feature Engineering**
   - Used audio features like:
     - danceability
     - energy
     - tempo
     - valence
     - popularity
   - Applied feature weighting to emphasize important attributes

3. **Model**
   - Built an Autoencoder using PyTorch
   - Learned 32-dimensional embeddings for each song

4. **Similarity Calculation**
   - Cosine similarity on:
     - learned embeddings
     - normalized feature vectors
   - Final score = 0.6 * embedding + 0.4 * feature similarity

5. **Recommendation**
   - Top-K most similar songs returned

---

##  Demo UI

- Enter a song name
- Get recommended songs instantly
- View explanation based on audio features

---

##  Tech Stack

- Python
- PyTorch
- Streamlit
- Pandas / NumPy
- Scikit-learn

---

##  Installation

```bash
git clone https://github.com/kunalpokale-kun/music_recommender.git
cd music-recommender
pip install -r requirements.txt