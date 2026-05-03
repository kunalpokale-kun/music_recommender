import streamlit as st
import torch
import pandas as pd
import torch.nn as nn

# ------------------ LOAD DATA ------------------
@st.cache_data
def load_data():
    df = pd.read_csv("/home/jyothish/.cache/kagglehub/datasets/yashdev01/spotify-tracks-dataset/versions/1/spotify-tracks-dataset.csv")

    df = df.drop_duplicates(subset=['track_name'])
    df = df.dropna()

    df = df[
        (df['popularity'] > 60) &
        (df['energy'] > 0.4) &
        (df['danceability'] > 0.4)
    ]

    df = df.reset_index(drop=True)
    return df

df = load_data()

# ------------------ FEATURES ------------------
features = [
    'danceability', 'energy', 'loudness',
    'tempo', 'valence', 'acousticness',
    'instrumentalness', 'liveness',
    'speechiness', 'popularity'
]

X = df[features].copy()

# Feature weighting
X['energy'] *= 2.0
X['danceability'] *= 2.0
X['tempo'] *= 1.5
X['valence'] *= 1.5
X['popularity'] *= 2.0

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

X_tensor = torch.tensor(X.values, dtype=torch.float32).to(device)

mean = X_tensor.mean(dim=0, keepdim=True)
std = X_tensor.std(dim=0, keepdim=True)

X_scaled = (X_tensor - mean) / (std + 1e-8)

# Feature similarity
X_norm = torch.nn.functional.normalize(X_scaled, p=2, dim=1)

# ------------------ MODEL ------------------
class MusicAutoencoder(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 32)
        )
        self.decoder = nn.Sequential(
            nn.Linear(32, 64),
            nn.ReLU(),
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Linear(128, input_dim)
        )

    def forward(self, x):
        emb = self.encoder(x)
        out = self.decoder(emb)
        return out, emb

@st.cache_resource
def load_model():
    model = MusicAutoencoder(X_scaled.shape[1]).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.MSELoss()

    for _ in range(50):
        model.train()
        optimizer.zero_grad()
        output, _ = model(X_scaled)
        loss = criterion(output, X_scaled)
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        _, embeddings = model(X_scaled)

    emb_norm = torch.nn.functional.normalize(embeddings, p=2, dim=1)

    return model, emb_norm

model, emb_norm = load_model()
def find_song(song_name):
    song_name = song_name.strip().lower()
    return df[df['track_name'].str.lower().str.contains(song_name)]
# ------------------ RECOMMEND ------------------
def recommend(song_name, top_k=5):
    matches = find_song(song_name)

    if matches.empty:
        return None
    
    idx = matches.index[0]

    scores_emb = torch.mm(emb_norm[idx].unsqueeze(0), emb_norm.T)
    scores_feat = torch.mm(X_norm[idx].unsqueeze(0), X_norm.T)

    scores = 0.6 * scores_emb + 0.4 * scores_feat
    scores = scores.squeeze().cpu().numpy()

    top_indices = scores.argsort()[::-1][1:top_k+1]

    return df[['track_name', 'artists']].iloc[top_indices]


# ------------------ EXPLAIN ------------------
def explain(song_name):
    matches = find_song(song_name)

    if matches.empty:
        return None

    idx = matches.index[0]
    return df.iloc[idx][features]


# ------------------ UI ------------------
# ------------------ UI ------------------

st.set_page_config(page_title="Music Recommender", layout="wide")

st.markdown("<h1 style='text-align: center;'>🎵 AI Music Recommender</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center;'>Find songs similar to your favorite track</p>", unsafe_allow_html=True)

# Sidebar
st.sidebar.header("⚙️ Settings")
top_k = st.sidebar.slider("Number of recommendations", 3, 10, 5)

# Input Section
col1, col2 = st.columns([3, 1])

with col1:
    song = st.text_input("🔍 Enter song name:")

with col2:
    st.write("")
    st.write("")
    search_clicked = st.button("Recommend 🎧")

# Suggestions (UX boost)
if song:
    suggestions = df[df['track_name'].str.lower().str.contains(song.lower())]['track_name'].head(5)
    if not suggestions.empty:
        st.write("💡 Suggestions:")
        st.write(", ".join(suggestions.values))

# Results
if search_clicked:
    result = recommend(song, top_k)

    if result is None:
        st.error("❌ Song not found")
    else:
        st.markdown("## 🎶 Recommended Songs")

        # Show as cards instead of dataframe
        for i, row in result.iterrows():
            st.markdown(
                f"""
                <div style="
                    padding:15px;
                    margin:10px 0;
                    border-radius:10px;
                    background-color:#1f2937;
                    color:white;
                ">
                    <b>{row['track_name']}</b><br>
                    <small>{row['artists']}</small>
                </div>
                """,
                unsafe_allow_html=True
            )

        # Explanation Section
        st.markdown("## 🧠 Why this recommendation?")
        exp = explain(song)

        if exp is not None:
            colA, colB = st.columns(2)

            for i, (feature, value) in enumerate(exp.items()):
                if i % 2 == 0:
                    colA.metric(feature, round(value, 3))
                else:
                    colB.metric(feature, round(value, 3))