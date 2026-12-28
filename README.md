# Movie Recommendation System

A content-based recommender that suggests movies similar to one you choose.

## Dataset
TMDB 5000 Movie Dataset (Kaggle). Download `tmdb_5000_movies.csv` into this folder.

## Method
1. Combine each movie's genres, keywords and overview into one text field.
2. Convert the text to TF-IDF vectors.
3. Rank other movies by cosine similarity.

## Run
    pip install -r requirements.txt
    streamlit run app.py

The notebook `movie_recommender.ipynb` walks through the same steps (in Colab, upload the CSV first).

## Limitations
It uses no user ratings, so it cannot learn personal taste, and there is no accuracy score.

## Future work
Add user ratings (collaborative filtering) and movie posters.
