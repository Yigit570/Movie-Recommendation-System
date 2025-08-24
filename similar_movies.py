import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

# Veriyi oku
movies = pd.read_csv("movies.csv")

# Boş overview'ları "" ile doldur
movies["overview"] = movies["overview"].fillna("")

# TF-IDF vektörleştirme
tfidf = TfidfVectorizer(stop_words="english")
tfidf_matrix = tfidf.fit_transform(movies["overview"])

# Benzerlik matrisi (cosine similarity)
similarity_matrix = linear_kernel(tfidf_matrix, tfidf_matrix)

def similar_movies(movie_title, nr_movies=5):
    # Film var mı kontrol et
    if movie_title not in movies["title"].values:
        return f"Hata: '{movie_title}' filmi bulunamadı."

    # Filmin indexini al
    idx = movies.index[movies["title"] == movie_title][0]

    # Tüm filmlerle benzerlik skorları
    scores = list(enumerate(similarity_matrix[idx]))

    # Skorları sırala (yüksekten düşüğe)
    scores = sorted(scores, key=lambda x: x[1], reverse=True)

    # İlk eleman kendisi olduğu için [1:]
    movies_indices = [tpl[0] for tpl in scores[1:nr_movies+1]]

    # Benzer film isimleri
    return list(movies["title"].iloc[movies_indices])

# Test
print(similar_movies("Kung Fu Panda 3", 3))
print(similar_movies("Avatar", 5))
print(similar_movies("Olmayan Film", 5))
