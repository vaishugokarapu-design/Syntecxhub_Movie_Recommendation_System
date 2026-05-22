import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

movies = pd.read_csv("movies.csv")

# FIX COLUMN NAMES
movies = movies[['title', 'genres']]
movies.rename(columns={'title': 'movie_title'}, inplace=True)

movies = movies.dropna()

cv = CountVectorizer(stop_words='english')

count_matrix = cv.fit_transform(movies['genres'])

similarity = cosine_similarity(count_matrix)

def recommend(movie_name):

    movie_name = movie_name.lower()
    movies['movie_title'] = movies['movie_title'].str.lower()

    if movie_name not in movies['movie_title'].values:
        print("Movie not found")
        return

    movie_index = movies[movies['movie_title'] == movie_name].index[0]

    scores = list(enumerate(similarity[movie_index]))

    sorted_scores = sorted(scores, key=lambda x: x[1], reverse=True)

    print("\nRecommended Movies:\n")

    for movie in sorted_scores[1:6]:
        index = movie[0]
        print(movies.iloc[index]['movie_title'])

movie_name = input("Enter movie name: ")
recommend(movie_name)