import json
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel


def names(text):
    """Turn TMDB's JSON text into words: 'Science Fiction' -> 'ScienceFiction'."""
    return " ".join(item["name"].replace(" ", "") for item in json.loads(text or "[]"))


def load_movies(path="tmdb_5000_movies.csv"):
    movies = pd.read_csv(path)[["title", "genres", "keywords", "overview"]].fillna("")
    movies["genre_words"] = movies["genres"].apply(names)
    movies["tags"] = (movies["genre_words"] + " " + movies["keywords"].apply(names)
                      + " " + movies["overview"]).str.lower()
    return movies.reset_index(drop=True)


def vectorize(movies):
    return TfidfVectorizer(stop_words="english", max_features=5000).fit_transform(movies["tags"])


def recommend(title, movies, vectors, n=5):
    matches = movies.index[movies["title"].str.lower() == title.strip().lower()]
    if len(matches) == 0:
        return pd.DataFrame(columns=["title", "genres", "score"])
    i = matches[0]
    scores = linear_kernel(vectors[i], vectors).ravel()
    top = [j for j in scores.argsort()[::-1] if j != i][:n]
    return pd.DataFrame({"title": movies["title"].iloc[top].values,
                         "genres": movies["genre_words"].iloc[top].values,
                         "score": scores[top].round(3)})
