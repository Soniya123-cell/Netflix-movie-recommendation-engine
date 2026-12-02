# Netflix-movie-recommendation-engine
Collaborative filtering movie recommendation system in Python using Singular Value Decomposition (SVD), scikit-surprise, Pandas, and NumPy. It predicts estimated movie ratings for a user(movie can either be seen by the user or unseen), and ranks top movies by predicted score for a sample user. 
A collaborative filtering movie recommendation system built in Python using Singular Value Decomposition (SVD). 

I worked on this project to understand how matrix factorization uncovers latent user-item preferences from sparse rating histories, predicts estimated movie ratings, and ranks top movies by predicted score for a sample user.

## Dataset & Release Assets

Because the ratings archive is too large for standard repository file uploads, both dataset files are attached to the **v1.0.0** GitHub Release:

- **Release Page:** [v1.0.0 Release] (https://github.com/Soniya123-cell/Netflix-movie-recommendation-engine/releases/tag/v1.0.0) (or open the **Releases** section on the repository page)
- **Files in Release Assets:** `combinedNetflixData.1.zip` (`154 MB`) and `movies.1.csv` (`1.33 MB`)

## Using the Datasets in Google Colab
1. Download `combinedNetflixData.1.zip` and `movies.1.csv` from the **v1.0.0** release assets.
2. Extract `combinedNetflixData.1.zip` so you have the `.txt` ratings file (`combinedNetflixData (1).txt`).
3. Upload the files to Colab or Google Drive, and update the file paths in the data-loading cells if your path differs from `/content/drive/MyDrive/...`.

## What This Project Does

# Netflix Movie Recommendation Engine (SVD)

A collaborative filtering movie rating prediction and recommendation notebook in Python built on Google Colab. I worked on this notebook to practice parsing semi-structured rating files, filtering sparse users and movies using quantile benchmarks, and training a scikit-surprise SVD model with 3-fold cross-validation.

## What the Notebook Does

- Loads 'combinedNetflixData (1).txt' (24,058,263 rows), separates movie IDs (marked with ':' and 'NaN' ratings) from customer IDs, keeps non-null rating rows ('24,053,764' rows across '4,499' movies and '470,758' customers), and converts 'Cust_ID' to integer.
- Computes 60th-percentile (quantile(0.6)) thresholds on rating counts—'908.0' ratings per movie (identifying 2,699 movies below threshold) and '36.0' ratings per customer (identifying '282,042' customers below threshold)—producing 'netflix_dataset_new' ('19,695,836' rows).
- Loads 'movies.csv' (27,278 rows), renames 'movieId' to 'movie_ID', and filters out 'drop_movie_indices'(< 908 ratings).
- Installs 'numpy==1.26.4' and 'scikit-surprise', loads the first 100,000 rows ([:100000]) of 'netflix_dataset_new[['Cust_ID', 'movie_ID', 'Ratings']] via 'Reader' and 'Dataset.load_from_df', and runs 3-fold cross-validation (cv=3) with SVD() using 'RMSE'.
- Inspects ratings for sample customer `1331154` (`253` ratings in `netflix_dataset_new`), predicts `Estimated_score` via `svd_model.predict(1331154, x).est`, and sorts `user_1331154` descending by `Estimated_score`.

## Libraries & Tools Used

- **Environment:** Python 3, Google Colab
- **Data & Plotting:** pandas, `numpy` (1.26.4), matplotlib, seaborn
- **Collaborative Filtering:** `scikit-surprise` (Reader, Dataset, SVD, cross_validate)

## Step-by-Step Workflow in the Notebook

1. **Imports & Setup:** Import numpy, pandas, `matplotlib.pyplot`, `seaborn`, and configure `warnings`.
2. **Parse & Clean Ratings Data:** Read `combinedNetflixData (1).txt`, propagate each `movie_ID` across its customer rating rows, drop rows where `Ratings` is null, and cast `Cust_ID` to `int`.
3. **Apply 60th-Percentile Benchmarks:** Group by `movie_ID` and `Cust_ID` to count ratings, find the `0.6` quantile (`908.0` for movies, `36.0` for customers), and filter `df` into `netflix_dataset_new`.
4. **Load Movie Titles:** Read `movies.csv` (`encoding='ISO-8859-1'`), rename `movieId` to `movie_ID`, and exclude `drop_movie_indices`.
5. **Train & Evaluate SVD:** Install `numpy==1.26.4` and `scikit-surprise`, convert the first `100,000` rows with `Reader` and `Dataset.load_from_df`, and run `cross_validate(svd_model, data, measures=['RMSE'], cv=3)` (test RMSEs across the 3 folds: `1.0196521`, `1.01894945`, `1.01825191`).
6. **Generate Estimated Scores for a Sample User:** Check `Cust_ID == 1331154`, compute `Estimated_score` across `user_1331154`, and sort descending by `Estimated_score`.
   
## How to run on google collab

1. Open the `.ipynb` notebook in **Google Colab** (or Jupyter).
2. Install `scikit-surprise` if it is not already pre-installed in your runtime (!pip install scikit-surprise), along with pandas and numpy.
3. Provide the rating and movie title files in the data-loading step and run the cells sequentially from top to bottom. Make sure to change the paths of files on your computer as the file paths may vary in pd.read_csv('').
