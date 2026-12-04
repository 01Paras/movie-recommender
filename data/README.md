# Data

Download **The Movies Dataset** from Kaggle:
https://www.kaggle.com/datasets/rounakbanik/the-movies-dataset

Place these files in this folder:

| File | Required | Purpose |
|------|----------|---------|
| `movies_metadata.csv` | **yes** | Movie catalogue (content, quality, popularity signals) |
| `ratings_small.csv` + `links_small.csv` | optional | Enables the collaborative-filtering signal |

CSV files are git-ignored. `movies_metadata.csv` is ~34 MB (under GitHub's 100 MB limit), so if you
want it in your repo (e.g. for one-click deployment), delete the `data/*.csv` line in `.gitignore`.
