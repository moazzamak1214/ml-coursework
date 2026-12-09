# Machine Learning Coursework: Classification, Clustering and Sentiment

Three applied machine learning projects from the *Machine Learning* module, MSc Artificial Intelligence, University of Salford. Each one covers a different branch of ML on a public dataset.

| Notebook | Type | Dataset |
|---|---|---|
| [`heart_disease_classification.ipynb`](heart_disease_classification.ipynb) | Supervised classification | UCI/Kaggle Heart Disease (`heart.csv`) |
| [`insurance_customer_segmentation.ipynb`](insurance_customer_segmentation.ipynb) | Unsupervised clustering | Medical Cost Personal (`insurance.csv`), 1,338 policyholders |
| [`covid_tweet_sentiment.ipynb`](covid_tweet_sentiment.ipynb) | NLP sentiment analysis | Coronavirus tweets (`Corona_NLP_train.csv`), 41,157 tweets |

Datasets are not included. All three are freely available on Kaggle under these file names.

---

## 1. Heart disease classification

Logistic Regression and Random Forest in scikit-learn `Pipeline`s, tuned with `GridSearchCV` on F1. The notebook also covers EDA, a SMOTE class-balance check, ROC curves and feature importance.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.810 | 0.762 | 0.914 | 0.831 | 0.930 |
| Random Forest | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |

> **The 100% score is data leakage, not a perfect model.** `heart.csv` has 1,025 rows, but only **302 are unique**: 723 are duplicates. With a random split, the same patients appear in both training and test, and Random Forest memorises them. A note in the notebook explains this. The fix is `drop_duplicates()` before splitting, plus cross-validation. Logistic Regression's ROC-AUC of 0.93 is the more trustworthy figure.

## 2. Insurance customer segmentation

K-Means, agglomerative (hierarchical) clustering and DBSCAN on age, BMI, children, charges, sex, smoker status and region. The notebook uses one-hot encoding, standard scaling, elbow and silhouette analysis, a PCA projection and a dendrogram.

**Main finding: smokers cost about 3–4× more.** K-Means (k = 5) on household features (children and smoker status) separates smokers from non-smokers. Charges were *not* a clustering input, yet the two smoker clusters have mean annual charges of **$31,341 and $32,781**, against **$7,612–$12,134** for the three non-smoker clusters. Age and BMI are almost the same across all five clusters, so smoking alone explains most of the cost gap.

| Method | Features | Silhouette | Davies–Bouldin |
|---|---|---|---|
| K-Means (k = 3) | children + smoker | 0.70 | 0.50 |
| Agglomerative (k = 3) | children + smoker | 0.63 | 0.52 |
| K-Means (k = 3) | all 9 encoded features | 0.13 | 2.31 |
| DBSCAN (eps = 0.5) | all 9 encoded features | – (41 clusters plus noise) | – |

On the full feature set the clusters overlap heavily (silhouette 0.13). The high scores on the two-feature subset come from both features being discrete, so they mostly reflect that structure.

## 3. COVID-19 tweet sentiment

Two approaches to the 5-class labels (Extremely Negative to Extremely Positive):

**a) Supervised: Multinomial Naive Bayes** on bag-of-words counts, with random under-sampling to balance the classes.

| Accuracy | Macro F1 | Majority-class baseline | Random baseline (5 classes) |
|---|---|---|---|
| **0.43** | 0.44 | 0.28 | 0.20 |

Naive Bayes separates the extreme classes well (recall 0.74–0.76) but confuses neighbouring ones, such as Positive vs Extremely Positive.

**b) Lexicon: VADER.** This needs no training. It labels the corpus 17,889 positive, 15,314 negative and 7,954 neutral. Checked against the human labels, VADER's compound score is ≤ 0 for **99.3%** of *Extremely Negative* tweets and only **1.0%** of *Extremely Positive* ones, so it agrees well with the human labels at the extremes. Word clouds and NLTK frequency distributions show the main themes: stores, supermarkets, prices and groceries.

## Tech

scikit-learn · imbalanced-learn · SciPy · NLTK (VADER) · pandas · matplotlib · seaborn · WordCloud
