import streamlit as st
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import CountVectorizer

# -------------------------------
# Load and prepare data
# -------------------------------
@st.cache_data
def load_data():
    data = pd.read_csv(r"C:\Users\Meseret\Downloads\archive (10)\TMDB_movie_dataset_v11.csv")  # change if your file name is different
    
    # select needed columns
    data = data[['title', 'overview', 'genres', 'keywords']]
    
    # remove missing values
    data = data.dropna()
    
    # convert to string and clean commas
    data['genres'] = data['genres'].astype(str).apply(lambda x: x.replace(",", ""))
    data['keywords'] = data['keywords'].astype(str).apply(lambda x: x.replace(",", ""))
    
    # create tags
    data['tags'] = data['overview'] + " " + data['genres'] + " " + data['keywords']
    data['tags'] = data['tags'].astype(str).apply(lambda x: x.lower())
    
    # reduce size (important!)
    data = data.sample(5000, random_state=42)
    
    return data

data = load_data()

# -------------------------------
# Vectorization
# -------------------------------
@st.cache_data
def create_vectors(data):
    cv = CountVectorizer(max_features=5000, stop_words='english')
    vectors = cv.fit_transform(data['tags']).toarray()
    return vectors

vectors = create_vectors(data)

# -------------------------------
# Similarity
# -------------------------------
@st.cache_data
def compute_similarity(vectors):
    return cosine_similarity(vectors)

similarity = compute_similarity(vectors)

# -------------------------------
# Recommendation Function
# -------------------------------
def recommend(movie):
    movie = movie.lower()
    
    if movie not in data['title'].str.lower().values:
        return ["Movie not found"]
    
    index = data[data['title'].str.lower() == movie].index[0]
    distances = similarity[index]
    
    movie_list = sorted(list(enumerate(distances)), reverse=True, key=lambda x: x[1])[1:6]
    
    recommendations = []
    for i in movie_list:
        recommendations.append(data.iloc[i[0]].title)
    
    return recommendations

# -------------------------------
# Streamlit UI
# -------------------------------
st.title("🎬 Movie Recommendation System")

movie_name = st.text_input("Enter a movie name:")

if st.button("Recommend"):
    results = recommend(movie_name)
    
    st.subheader("Recommended Movies:")
    for movie in results:
        st.write(movie)