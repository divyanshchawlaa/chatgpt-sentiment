# Sentiment Analysis of Public Opinions Towards ChatGPT in Education Using Machine Learning

## 1. Project Overview

This project investigates public opinions towards ChatGPT in the educational context using machine-learning techniques.

The aim is to classify public posts into three sentiment categories: positive, negative and neutral. The project uses Natural Language Processing (NLP) and supervised machine-learning algorithms to analyse how people express their opinions about ChatGPT and its role in education.

## 2. Research Question

**How effectively can machine-learning models classify sentiment in public posts about ChatGPT in education as positive, negative or neutral?**

## 3. Project Objectives

- Collect and inspect a publicly available ChatGPT sentiment dataset.
- Clean and preprocess textual data.
- Identify posts related to education using keyword-based filtering.
- Examine the distribution of sentiment categories.
- Convert textual data into numerical features using TF-IDF.
- Train and compare supervised machine-learning models.
- Evaluate model performance using appropriate classification metrics.
- Analyse the strengths and limitations of the selected model.

## 4. Dataset

**Source:** [ChatGPT Sentiment Dataset – Hugging Face](https://huggingface.co/datasets/aliiil02/chat-gpt-sentiment_preprocess)

The original dataset contains 219,294 records divided into training, validation and test subsets.

The dataset includes tweet text and sentiment information. The sentiment labels are:

| Label | Sentiment |
|---|---|
| 0 | Negative |
| 1 | Neutral |
| 2 | Positive |

### Final filtered dataset

Following duplicate removal, conflicting-label exclusion and education-related keyword filtering, the modelling dataset contains **14,307 records**.

| Split | Records |
|---|---:|
| Training | 8,990 |
| Validation | 2,220 |
| Test | 3,097 |
| **Total** | **14,307** |

### Sentiment distribution

| Sentiment | Records | Percentage |
|---|---:|---:|
| Negative | 6,457 | 45.13% |
| Positive | 4,129 | 28.86% |
| Neutral | 3,721 | 26.01% |
| **Total** | **14,307** | **100%** |

## 5. Data Preparation and Cleaning

The following preprocessing and data-quality checks were completed:

1. Loaded and inspected the original dataset.
2. Examined sentiment labels and their numerical mapping.
3. Checked missing values.
4. Identified duplicate tweet texts within and across the original splits.
5. Identified records with conflicting sentiment labels.
6. Excluded conflicting tweet texts from the cleaned dataset.
7. Removed duplicate texts while retaining the test-set occurrence where a text appeared in multiple splits.
8. Applied keyword-based filtering to identify education-related posts.
9. Conducted a preliminary manual relevance audit of 100 sampled posts.

### Manual relevance audit

The preliminary audit produced the following results:

| Classification | Posts | Percentage |
|---|---:|---:|
| Relevant | 73 | 73% |
| Ambiguous | 15 | 15% |
| Irrelevant | 12 | 12% |
| **Total** | **100** | **100%** |

These results represent a preliminary assessment of a 100-post sample, rather than a verified annotation of the entire dataset.

### Data-quality checks

- No missing tweet texts or sentiment labels in the filtered dataset.
- No duplicate tweet texts remaining.
- No overlapping tweet texts between training, validation and test sets.
- All three sentiment classes are represented in each split.

## 6. Machine-Learning Approach

The project uses supervised multiclass classification to predict whether a post expresses positive, negative or neutral sentiment.

### Text representation: TF-IDF

Term Frequency–Inverse Document Frequency (TF-IDF) was used to convert textual posts into numerical features suitable for machine-learning algorithms.

The vectoriser was configured with:

| Parameter | Value |
|---|---|
| Maximum features | 10,000 |
| N-gram range | (1, 2) |
| Minimum document frequency | 2 |
| Maximum document frequency | 0.95 |
| Sublinear term frequency | True |

Unigrams and bigrams were included to capture individual words as well as two-word expressions.

### Classification algorithms

Two supervised machine-learning algorithms were implemented:

- Multinomial Naive Bayes
- Logistic Regression

Both algorithms were evaluated using the training dataset and Stratified 10-fold Cross-Validation.

TF-IDF vectorisation was included inside each model pipeline to ensure that vocabulary and inverse document frequencies were learned separately within each training fold, preventing information leakage during cross-validation.

## 7. Model Evaluation and Comparison

### Evaluation metrics

The following metrics were used:

- Accuracy
- Precision
- Recall
- Macro F1-score
- Confusion matrix

Macro F1-score was particularly important because the three sentiment classes are not equally represented. It gives equal importance to each class when calculating the average F1-score.

### 7.1 Initial model comparison

Stratified 10-fold Cross-Validation was used to compare Multinomial Naive Bayes and Logistic Regression.

The training dataset was divided into ten stratified folds. Each fold was used once for evaluation, while the remaining nine folds were used for training.

The average results were:

| Metric | Multinomial Naive Bayes | Logistic Regression |
|---|---:|---:|
| Accuracy | 0.6248 | 0.6692 |
| Macro Precision | 0.6029 | 0.6403 |
| Macro Recall | 0.5576 | 0.6420 |
| Macro F1-score | 0.5295 | 0.6405 |

Logistic Regression achieved a higher macro F1-score than Multinomial Naive Bayes and was selected for further experimentation.

### 7.2 Logistic Regression configuration comparison

Two Logistic Regression configurations were compared:

- **Balanced:** `class_weight="balanced"`
- **Unbalanced:** `class_weight=None`

The comparison produced the following results:

| Metric | Unbalanced | Balanced |
|---|---:|---:|
| Accuracy | 0.6795 | 0.6692 |
| Macro Precision | 0.6481 | 0.6403 |
| Macro Recall | 0.6285 | 0.6420 |
| Macro F1-score | 0.6225 | 0.6405 |

Although the unbalanced configuration achieved slightly higher accuracy and precision, balanced Logistic Regression achieved better macro recall and macro F1-score.

The out-of-fold classification results also showed differences between individual sentiment classes:

| Sentiment | Balanced F1-score | Unbalanced F1-score |
|---|---:|---:|
| Negative | 0.78 | 0.79 |
| Neutral | 0.46 | 0.38 |
| Positive | 0.68 | 0.69 |

Balanced Logistic Regression performed better when identifying neutral sentiment. This was particularly important because neutral classification was the weakest area in the initial experiments.

Based on the project's objective of achieving balanced performance across all three sentiment categories, **balanced Logistic Regression was selected as the final model configuration**.

## 8. Final Model Evaluation

After model selection, the training and validation datasets were combined, resulting in 11,210 records.

The selected balanced Logistic Regression pipeline was retrained on this combined dataset.

The test dataset, containing 3,097 records, was kept separate and used for the final evaluation.

### Final test results

| Metric | Score |
|---|---:|
| Accuracy | 0.6949 |
| Macro Precision | 0.6643 |
| Macro Recall | 0.6645 |
| Macro F1-score | 0.6644 |

### Classification performance by sentiment

| Sentiment | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| Negative | 0.80 | 0.81 | 0.81 | 1,423 |
| Neutral | 0.49 | 0.48 | 0.49 | 800 |
| Positive | 0.70 | 0.70 | 0.70 | 874 |

### Results interpretation

The final model achieved an accuracy of approximately 69.49% and a macro F1-score of 66.44% on the test dataset.

The strongest classification performance was achieved for negative sentiment, followed by positive sentiment.

Neutral sentiment remained the most challenging category, with an F1-score of 0.49. This suggests that the model has difficulty distinguishing neutral posts from posts expressing more clearly positive or negative opinions.

The results demonstrate that TF-IDF combined with Logistic Regression can identify sentiment in education-related public posts about ChatGPT with moderate overall performance. However, the differences between the individual sentiment classes highlight opportunities for further improvement.

## 9. Results Visualisations

Five figures were generated to support the analysis and interpretation of the results.

### 9.1 Sentiment distribution

Shows the distribution of negative, neutral and positive posts in the education-related dataset.

![Sentiment Distribution](results/figures/sentiment_distribution.png)

### 9.2 Machine-learning model comparison

Compares the mean accuracy and macro F1-score of Multinomial Naive Bayes and Logistic Regression using Stratified 10-fold Cross-Validation.

![Model Comparison](results/figures/model_comparison.png)

### 9.3 Final classification performance

Illustrates precision, recall and F1-score for negative, neutral and positive sentiment on the final test dataset.

![Final Classification Performance](results/figures/final_classification_performance.png)

### 9.4 Final test confusion matrix

Shows the relationship between actual sentiment labels and the predictions made by the final Logistic Regression model on the test dataset.

![Final Test Confusion Matrix](results/figures/final_test_confusion_matrix.png)

### 9.5 Validation confusion matrix

Shows the classification performance of Logistic Regression on the separate validation dataset during model development.

![Validation Confusion Matrix](results/figures/logistic_regression_validation_cm.png)

## 10. Project Structure

```text
chatgpt-sentiment/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── notebooks/
│   ├── 01_data_inspection.ipynb
│   └── 02_model_training.ipynb
│
├── results/
│   ├── figures/
│   │   ├── sentiment_distribution.png
│   │   ├── model_comparison.png
│   │   ├── final_classification_performance.png
│   │   ├── final_test_confusion_matrix.png
│   │   └── logistic_regression_validation_cm.png
│   │
│   └── metrics/
│
├── .gitignore
├── requirements.txt
└── README.md
```

The raw and processed datasets are excluded from GitHub through `.gitignore`.

## 11. Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Hugging Face Datasets
- Jupyter Notebook
- Visual Studio Code
- Git and GitHub

## 12. Current Project Status

### Completed

- Project setup and environment configuration.
- Initial dataset inspection.
- Sentiment label analysis.
- Duplicate and conflicting-label analysis.
- Dataset cleaning.
- Education-related keyword filtering.
- Preliminary manual relevance audit.
- Data-quality and split-leakage checks.
- TF-IDF feature extraction.
- Multinomial Naive Bayes implementation.
- Logistic Regression implementation.
- Stratified 10-fold Cross-Validation.
- Model comparison and class-weight experimentation.
- Final model selection.
- Final training and test evaluation.
- Classification performance analysis.
- Results visualisation and figure generation.
- Project README documentation.

### Remaining work

- Final code and notebook review.
- Complete academic project report.
- Prepare the project presentation.
- Complete final GitHub checks.
- Prepare for the project demonstration and viva.

## 13. Limitations

The dataset was originally collected and labelled before this project. Its sentiment labels have not been independently verified by human annotators.

Education-related posts were selected using keyword-based filtering. This method may include irrelevant posts or exclude relevant posts that do not contain the selected keywords.

The manual relevance audit was based on a sample of 100 posts and should not be interpreted as a complete validation of the filtered dataset.

The model also demonstrates weaker performance in identifying neutral sentiment compared with negative and positive sentiment.

These limitations should be considered when interpreting the final classification results. The model predicts sentiment based on patterns learned from the available dataset and does not establish the actual opinions of the wider population.

## 14. Author

**Divyansh Chawla**

BSc Computer Science  
GISMA University of Applied Sciences, Berlin

**Module:** B198c8 – End-to-End Computer Science Project