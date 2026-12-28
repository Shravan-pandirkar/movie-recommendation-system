import streamlit as st
from recommender import load_movies, vectorize, recommend


@st.cache_resource
def prepare():
    movies = load_movies()
    return movies, vectorize(movies)


st.title("🎬 Movie Recommendation System")
try:
    movies, vectors = prepare()
except FileNotFoundError:
    st.error("Put tmdb_5000_movies.csv in the same folder as app.py.")
    st.stop()

title = st.selectbox("Pick a movie you like", sorted(movies["title"].unique()))
n = st.slider("Number of recommendations", 3, 10, 5)
if st.button("Recommend"):
    st.dataframe(recommend(title, movies, vectors, n), hide_index=True)
