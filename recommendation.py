import pandas
from surprise import Dataset, Reader, SVD, model_selection

ratings = pandas.read_csv("ratings.csv")[["userId", "movieId", "rating"]]

reader = Reader(rating_scale=(1,5))
dataset = Dataset.load_from_df(ratings, reader)

trainset = dataset.build_full_trainset()

svd = SVD()
svd.fit(trainset)

svd.predict(15, 1956)

model_selection.cross_validate(svd, dataset, measures=["RMSE", "MAE"])
