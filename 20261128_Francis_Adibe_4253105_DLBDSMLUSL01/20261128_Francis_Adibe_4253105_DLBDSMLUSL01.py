"""
Mental Health in Tech 2026
Employee Segmentation for Targeted HR Interventions

Author: Francis Ozo Adibe

Purpose:
--------
This project applies machine learning techniques to
the Mental Health in Tech 2016 survey dataset with the goal of:

1. Cleaning and preprocessing survey responses.
2. Handling missing values.
3. Encoding categorical variables.
4. Reducing dimensionality using PCA.
5. Identifying homogeneous respondent groups using K-Means.
6. Visualizing clusters.
7. Profiling employee segments.
8. Translating findings into HR recommendations.
Methodology:
------------
- Data Cleaning
- Feature Engineering
- Data Preprocessing
- Standardization
- Principal Component Analysis (PCA)
- K-Means Clustering
- Cluster Profiling
- Visualization

Output:
-------
1. PCA Variance Plot
2. Elbow Curve
3. Silhouette Analysis Plot
4. Cluster Scatter Plot
5. Cluster Heatmap
6. Cluster Profile Summary
"""



# 1. IMPORT LIBRARIES

import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline

from sklearn.decomposition import PCA

from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


# 2. LOAD DATA
print("\nLoading dataset...")

df = pd.read_csv(
    "mental-heath-in-tech-2016_20161114.csv"
)

print("\nDataset Shape:")
print(df.shape)

print("\nPreview:")
print(df.head())


# 3. INITIAL DATA EXPLORATION
print("\n===============================")
print("DATASET INFORMATION")
print("===============================")

print(df.info())

print("\nDescriptive Statistics")
print(df.describe(include='all'))

print("\nMissing Values")
print(
    df.isnull()
      .sum()
      .sort_values(ascending=False)
)


# 4. REMOVE FREE TEXT VARIABLES
"""
These variables contain narrative responses.

Because clustering requires structured
variables, these fields are removed to avoid:

- sparsity
- overfitting
- dimensional explosion
- noisy clusters
"""

drop_cols = [

    'If yes, what condition(s) have you been diagnosed with?',

    'If maybe, what condition(s) do you believe you have?',

    'If so, what condition(s) were you diagnosed with?',

    'Why or why not?',

    'Why or why not?.1'
]

existing_cols = [
    c for c in drop_cols
    if c in df.columns
]

df = df.drop(
    columns=existing_cols
)

print("\nRemoved Free Text Columns")


# 5. SEPARATE NUMERIC & CATEGORICAL VARIABLES
numeric_cols = df.select_dtypes(
    include=np.number
).columns

categorical_cols = df.select_dtypes(
    exclude=np.number
).columns

print("\nNumeric Variables:", len(numeric_cols))
print("Categorical Variables:", len(categorical_cols))

"""
NUMERICAL VARIABLES

1. Median Imputation
2. Standardization
"""

numeric_transformer = Pipeline(

    steps=[

        (
            'imputer',
            SimpleImputer(
                strategy='median'
            )
        ),

        (
            'scaler',
            StandardScaler()
        )

    ]
)

"""
CATEGORICAL VARIABLES

1. Most Frequent Imputation
2. One-Hot Encoding
"""

categorical_transformer = Pipeline(

    steps=[

        (
            'imputer',
            SimpleImputer(
                strategy='most_frequent'
            )
        ),

        (
            'encoder',
            OneHotEncoder(
                handle_unknown='ignore'
            )
        )

    ]
)

preprocessor = ColumnTransformer(

    transformers=[

        (
            'num',
            numeric_transformer,
            numeric_cols
        ),

        (
            'cat',
            categorical_transformer,
            categorical_cols
        )

    ]
)


# 7. CREATE MACHINE LEARNING MATRIX
print("\nCreating Feature Matrix...")

X = preprocessor.fit_transform(df)

print("\nEncoded Dataset Shape:")
print(X.shape)


# 8. PCA DIMENSIONALITY REDUCTION
"""
Retain 90% variance.

Goal:
- reduce complexity
- preserve information
- improve visualization
"""

print("\nRunning PCA ...")

pca = PCA(
    n_components=0.90,
    random_state=42
)

X_pca = pca.fit_transform(
    X.toarray()
)

print("\nOriginal Dimensions:")
print(X.shape[1])

print("\nReduced Dimensions:")
print(X_pca.shape[1])


# PCA EXPLAINED VARIANCE
plt.figure(figsize=(10, 6))

plt.plot(
    np.cumsum(
        pca.explained_variance_ratio_
    ),
    linewidth=2
)

plt.xlabel("Principal Components")
plt.ylabel("Cumulative Variance Explained")

plt.title(
    "PCA Explained Variance"
)

plt.grid(True)

plt.tight_layout()

plt.show()


# 9. DETERMINE OPTIMAL CLUSTERS
print("\nFinding Optimal Clusters...")


# ELBOW METHOD
inertia = []

for k in range(2, 11):

    model = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=20
    )

    model.fit(X_pca)

    inertia.append(
        model.inertia_
    )

plt.figure(figsize=(8, 5))

plt.plot(
    range(2, 11),
    inertia,
    marker='o'
)

plt.xlabel("Number of Clusters")
plt.ylabel("Inertia")

plt.title(
    "Elbow Method"
)

plt.grid(True)

plt.tight_layout()

plt.show()


# SILHOUETTE ANALYSIS
scores = []

for k in range(2, 11):

    model = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=20
    )

    labels = model.fit_predict(
        X_pca
    )

    score = silhouette_score(
        X_pca,
        labels
    )

    scores.append(score)

plt.figure(figsize=(8, 5))

plt.plot(
    range(2, 11),
    scores,
    marker='o'
)

plt.xlabel("Clusters")
plt.ylabel("Silhouette Score")

plt.title(
    "Silhouette Analysis"
)

plt.grid(True)

plt.tight_layout()

plt.show()


# IDENTIFY BEST CLUSTER COUNT
best_k = range(2, 11)[
    np.argmax(scores)
]

print(
    "\nOptimal Cluster Count:",
    best_k
)


# 10. K-MEANS CLUSTERING
kmeans = KMeans(

    n_clusters=best_k,
    random_state=42,
    n_init=20

)

clusters = kmeans.fit_predict(
    X_pca
)

df["Cluster"] = clusters

print("\nClustering Completed")



# 11. VISUALIZATION
"""
Reduce PCA output to two dimensions
for management-friendly interpretation.
"""

pca_2d = PCA(
    n_components=2,
    random_state=42
)

projection = pca_2d.fit_transform(
    X.toarray()
)

plot_df = pd.DataFrame({

    "PC1": projection[:, 0],

    "PC2": projection[:, 1],

    "Cluster": clusters

})

plt.figure(figsize=(12, 8))

sns.scatterplot(

    data=plot_df,

    x="PC1",

    y="PC2",

    hue="Cluster",

    palette="Set2",

    alpha=0.75

)

plt.title(
    "Mental Health Respondent Segments"
)

plt.tight_layout()

plt.show()


# 12. CLUSTER DISTRIBUTION
cluster_size = (

    df["Cluster"]
    .value_counts()
    .sort_index()

)

print("\nCluster Sizes")
print(cluster_size)


# 13. NUMERICAL PROFILE
cluster_numeric = df.groupby(("Cluster") [numeric_cols].mean())
print("\nCluster Numerical Profile")
print(cluster_numeric)



# 14. CATEGORICAL PROFILE
print("\nCluster Categorical Profile")

for col in categorical_cols:

    print("\n---------------------------------")
    print("Variable:", col)

    print(

        df.groupby("Cluster")[col]

        .agg(

            lambda x:
            x.mode().iloc[0]
            if len(x.mode()) > 0
            else np.nan

        )

    )

    
# 15. CLUSTER HEATMAP
plt.figure(figsize=(12, 8))

sns.heatmap(

    cluster_numeric,

    cmap="coolwarm",

    annot=True,

    fmt=".2f"

)

plt.title(
    "Cluster Characteristics Heatmap"
)

plt.tight_layout()

plt.show()



# 16. HR INTERPRETATION
print("\n====================================")
print("MANAGEMENT INTERPRETATION")
print("====================================")

print("""
Cluster profiles should be reviewed by HR
to identify:

1. Employees requiring mental-health support.

2. Groups experiencing stigma or reluctance
   toward disclosure.

3. Employees already engaged in mental-health
   treatment.

4. Organizational units exhibiting supportive
   workplace cultures.

5. High-risk groups requiring targeted
   interventions.

Recommended interventions include:

- Employee Assistance Programs (EAPs)
- Mental Health Awareness Campaigns
- Anti-Stigma Initiatives
- Manager Training
- Confidential Reporting Systems
- Psychological Safety Workshops
""")

print("\nAnalysis Completed Successfully.")

'''
Survey responses were preprocessed using median imputation for numerical variables, mode imputation for categorical variables, one-hot encoding, and standardization. Principal Component Analysis (PCA) was subsequently applied to retain 90% of the total variance while reducing data dimensionality. K-Means clustering was then employed to identify homogeneous respondent segments. The optimal number of clusters was determined using the Elbow Method and Silhouette Analysis. Cluster characteristics were examined through descriptive profiling and visualized using two-dimensional PCA projections and heatmaps (Jolliffe, 2016; James et al., 2021; Pedregosa et al., 2011
'''