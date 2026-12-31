import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import classification_report
from sklearn.pipeline import Pipeline

import joblib


df = pd.read_csv("data/products.csv")


# Data Cleaning

# Standardize column names
df.columns = (
    df.columns
    .str.lower()
    .str.replace("_", " ", regex=False)
    .str.strip()
    )


# Drop missing values
df = df.dropna(subset=['product title', 'category label'])

# Drop unnecessery cols
df = df.drop(columns=["product id", "merchant id", "product code",
                      "number of views", "merchant rating", 
                      "listing date"])


# Standardize product titles
df["product title"] = df["product title"].str.lower().str.strip()

# Standardize categories
df["category label"] = df["category label"].str.lower().str.strip()


# Merge conflicting categories
df.loc[
    df["product title"] == "bosch kur15a50gb integrated undercounter fridge",
    "category label"
    ] = "fridges"

df.loc[
    df["product title"] == "blomberg kgm9550 fridge freezer",
    "category label"
    ] = "fridge freezers"


category_mapping = {
    "cpu": "CPUs",
    "cpus": "CPUs",
    "tvs": "TVs",
    "mobile phone": "mobile phones",
    "fridge": "fridges"
    }

df['category label'] = df['category label'].replace(category_mapping)



# Features and labels
X = df["product title"]
y = df["category label"]


# Train test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
    )



# Model
pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(
        analyzer="char",
        ngram_range=(2, 5)
        )),
    ("classifier", LinearSVC())
    ])


# Train and evaluate
pipeline.fit(X_train, y_train)

y_pred = pipeline.predict(X_test)

print("MODEL: Support Vector Machine")
print(classification_report(y_test, y_pred))


# Train final model on all available data
pipeline.fit(X, y)


# Save the model to a file
joblib.dump(pipeline, "model/category_prediction_model.pkl")

print("✅ Model trained and saved as 'model/category_prediction_model.pkl'")