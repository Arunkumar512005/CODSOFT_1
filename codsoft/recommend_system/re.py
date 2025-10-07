import pandas as pd

data = {
    'movie_id': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10,
                 11, 12, 13, 14, 15, 16, 17, 18, 19, 20],
    'title': [
        'Inception', 'Interstellar', 'The Dark Knight', 'Avengers', 'Titanic',
        'Avatar', 'The Matrix', 'Joker', 'Iron Man', 'Doctor Strange',
        'Black Panther', 'Guardians of the Galaxy', 'Frozen', 'Toy Story', 'Up',
        'La La Land', 'The Notebook', 'Fight Club', 'The Shawshank Redemption', 'Pulp Fiction'
    ],
    'genres': [
        'Sci-Fi, Thriller', 'Sci-Fi, Drama', 'Action, Crime', 'Action, Superhero', 'Romance, Drama',
        'Sci-Fi, Adventure', 'Sci-Fi, Action', 'Drama, Crime', 'Action, Superhero', 'Action, Fantasy',
        'Action, Superhero', 'Action, Comedy', 'Animation, Family', 'Animation, Comedy', 'Animation, Adventure',
        'Romance, Musical', 'Romance, Drama', 'Drama, Thriller', 'Drama, Crime', 'Crime, Thriller'
    ]
}

movies = pd.DataFrame(data)
print(movies.head(10))
import numpy as np

# Generate random ratings (1–5)
ratings_data = {
    'user_id': np.random.randint(1, 6, 50),  # 5 users
    'movie_id': np.random.randint(1, 21, 50),
    'rating': np.random.randint(1, 6, 50)
}

ratings = pd.DataFrame(ratings_data)
movie_ratings = pd.merge(ratings, movies, on='movie_id')

# User-movie matrix
user_movie_matrix = movie_ratings.pivot_table(index='user_id', columns='title', values='rating')
user_movie_matrix = user_movie_matrix.fillna(0)

from sklearn.metrics.pairwise import cosine_similarity

user_similarity = cosine_similarity(user_movie_matrix)
user_sim_df = pd.DataFrame(user_similarity, index=user_movie_matrix.index, columns=user_movie_matrix.index)

# Recommend based on similar users
def user_based_recommend(user_id, top_n=5):
    sim_users = user_sim_df[user_id].sort_values(ascending=False)
    top_user = sim_users.index[1]
    top_user_ratings = user_movie_matrix.loc[top_user]
    unseen = top_user_ratings[top_user_ratings > 4].index
    return unseen[:top_n]

print("\nMovies recommended for User 1:")
print(user_based_recommend(1))
