README.md
# Mental Health in Tech 2016
## Employee Segmentation for Targeted Workplace Mental Health Interventions

### Author
Francis Ozo Adibe

### Project Type
Machine Learning | Human Resource Analytics | Organizational Decision Support | Cluster Analysis

---

# Project Overview

This project analyzes the 2016 Mental Health in Tech Survey dataset to identify meaningful groups of employees based on their mental health experiences, workplace perceptions, disclosure behaviors, and organizational support structures.

The analysis was conducted to address a common Human Resources challenge: transforming a high-dimensional and complex survey dataset into interpretable insights that can support evidence-based workplace interventions.

Using Principal Component Analysis (PCA) and K-Means Clustering, the project reduces hundreds of survey attributes into a manageable number of employee segments while preserving the underlying structure of the data.

The resulting clusters provide Human Resource professionals and organizational leaders with actionable employee profiles that can be used to design targeted mental health programs, anti-stigma initiatives, and employee support strategies.

---

# Business Problem

Human Resources departments often collect large employee survey datasets containing:

- Mental health information
- Workplace perceptions
- Disclosure behavior
- Healthcare access
- Treatment experiences
- Organizational support indicators

However, these datasets are difficult to interpret because they contain:

- High dimensionality
- Missing values
- Mixed data types
- Non-standardized text fields
- Complex interactions between variables

The goal of this project is to provide management with a simplified and actionable overview of employee wellbeing profiles.

---

# Research Objectives

The project aims to:

1. Clean and preprocess the Mental Health in Tech 2016 survey dataset.
2. Handle missing values appropriately.
3. Transform categorical variables into machine-learning-ready features.
4. Reduce dimensionality while preserving important information.
5. Identify homogeneous employee groups using clustering.
6. Visualize respondent segments.
7. Create interpretable employee profiles.
8. Develop targeted workplace interventions.

---

# Dataset

Dataset:

Mental Health in Tech Survey 2016

File:

```text
mental-heath-in-tech-2016_20161114.csv


The survey contains responses from approximately 1,400 participants employed in technology-related industries.

Methodology

The project follows a structured machine learning workflow.

Phase 1: Data Exploration

Initial inspection includes:

Dataset dimensions
Variable data types
Missing-value assessment
Descriptive statistics
Phase 2: Data Cleaning

The following free-text variables are removed:

Diagnostic descriptions
Open-ended comments
Narrative responses

These variables create sparsity and noise during clustering.

Phase 3: Feature Engineering

Variables are divided into:

Numerical Features

Examples:

Age
Years of experience
Categorical Features

Examples:

Gender
Country
Treatment history
Employer support levels
Phase 4: Data Preprocessing
Numerical Variables

Processing steps:

Median Imputation
Standardization

Tools:

SimpleImputer
StandardScaler
Categorical Variables

Processing steps:

Most Frequent Imputation
One-Hot Encoding

Tools:

SimpleImputer
OneHotEncoder
Phase 5: Dimensionality Reduction
Principal Component Analysis (PCA)

Purpose:

Reduce dimensionality
Preserve information
Improve computational performance
Enhance visualization

The model retains:

90% Explained Variance

Phase 6: Cluster Discovery
Elbow Method

Used to identify:

Appropriate number of clusters
Silhouette Analysis

Used to evaluate:

Cluster separation
Cluster cohesion
Phase 7: K-Means Clustering

The PCA-transformed data is clustered using:

K-Means Clustering


Expected number of clusters:

4–6 Clusters


Optimal solution:

5 Clusters

Phase 8: Cluster Profiling

For each cluster:

Numerical Variables

Cluster means are calculated.

Categorical Variables

Most frequent category values are identified.

This produces interpretable employee personas.

Generated Visualizations

The project produces several management-friendly visualizations.

1. PCA Explained Variance Plot

Purpose:

Show retained information after dimensionality reduction

Output:

Figure 1

2. Elbow Method Plot

Purpose:

Determine optimal number of clusters

Output:

Figure 2

3. Silhouette Analysis Plot

Purpose:

Validate cluster quality

Output:

Figure 3

4. Cluster Scatter Plot

Purpose:

Visualize employee segments

Output:

Figure 4

5. Cluster Heatmap

Purpose:

Compare cluster characteristics

Output:

Figure 5

Cluster Interpretation Framework

The identified employee groups typically represent:

Cluster 1
Supported Employees

Characteristics:

Strong organizational trust
Positive support perceptions
High disclosure comfort

Recommended Action:

Maintain support programs
Cluster 2
Treatment-Aware Employees

Characteristics:

Prior treatment experience
High mental health awareness

Recommended Action:

Expand clinical resources
Cluster 3
Stigma-Conscious Employees

Characteristics:

Fear of discrimination
Low disclosure willingness

Recommended Action:

Anti-stigma interventions
Cluster 4
High-Risk Employees

Characteristics:

Significant productivity impact
Increased mental health concerns

Recommended Action:

Immediate targeted support
Cluster 5
Disengaged Employees

Characteristics:

Limited engagement with resources

Recommended Action:

Improve communication and outreach
Expected Business Outcomes

This analysis enables Human Resource departments to:

✅ Identify mental health risk segments

✅ Improve employee wellbeing initiatives

✅ Reduce workplace stigma

✅ Increase utilization of support services

✅ Improve organizational mental health culture

✅ Develop evidence-based intervention programs

✅ Allocate resources efficiently

Project Structure
Mental-Health-Clustering/
│
├── data/
│   └── mental-heath-in-tech-2016_20161114.csv
│
├── scripts/
│   └── mental_health_cluster_analysis.py
│
├── outputs/
│   ├── pca_variance_plot.png
│   ├── elbow_method.png
│   ├── silhouette_analysis.png
│   ├── cluster_visualization.png
│   └── cluster_heatmap.png
│
├── case_study/
│   └── Mental_Health_Case_Study.docx
│
├── README.md
│
└── requirements.txt

Installation
Clone Repository
git clone https://github.com/your-repository.git

Create Environment
python -m venv venv


Activate environment:

Windows
venv\Scripts\activate

Linux / Mac
source venv/bin/activate

Install Dependencies
pip install -r requirements.txt

Required Packages
pandas
numpy
matplotlib
seaborn
scikit-learn


Install manually:

pip install pandas numpy matplotlib seaborn scikit-learn

Running the Analysis

Place the dataset in the project directory and run:

python mental_health_cluster_analysis.py

Outputs

The script generates:

PCA explained variance visualization
Elbow curve visualization
Silhouette analysis visualization
Cluster membership assignments
Cluster summary statistics
Cluster heatmap
Workplace intervention insights
Academic References

American Psychological Association. (2020). Publication manual of the American Psychological Association (7th ed.).

James, G., Witten, D., Hastie, T., & Tibshirani, R. (2021). An Introduction to Statistical Learning (2nd ed.). Springer.

Jolliffe, I. T. (2016). Principal Component Analysis (2nd ed.). Springer.

Kaufman, L., & Rousseeuw, P. J. (2009). Finding Groups in Data: An Introduction to Cluster Analysis. Wiley.

Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., et al. (2011). Scikit-learn: Machine Learning in Python. Journal of Machine Learning Research, 12, 2825–2830.

World Health Organization. (2022). World Mental Health Report: Transforming Mental Health for All.

License

This project is intended for academic, educational, and organizational decision-support purposes.

Contact

Francis Ozo Adibe

Research Areas:

Data Analytics
Human Resource Analytics
Machine Learning
Organizational Psychology
Mental Health Informatics

### Main README improvements
- Provides a professional GitHub-style project overview.
- Explains the business and HR motivation behind the analysis.
- Documents the complete machine learning workflow.
- Describes all visualizations and expected outputs.
- Includes installation, execution, project structure, and dependencies.
- Uses APA-style academic references to support reproducibility and scholarly reporting.