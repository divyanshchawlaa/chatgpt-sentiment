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

Following duplicate removal, conflicting-label exclusion and education-related keyword filtering, the current modelling dataset contains **14,307 records**.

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

## 5. Data Preparation and Cleaning

The following preprocessing and data-quality checks have been completed:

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

These results represent a preliminary assessment of a 100-post sample, rather than a verified annotation of the entire dataset.

### Data-quality checks

- No missing tweet texts or sentiment labels in the filtered dataset.
- No duplicate tweet texts remaining.
- No overlapping tweet texts between training, validation and test sets.
- All three sentiment classes are represented in each split.

## 6. Planned Machine-Learning Approach

The project will use supervised multiclass classification.

**Text representation:**
- Term Frequency–Inverse Document Frequency (TF-IDF)

**Planned classification algorithms:**
- Multinomial Naive Bayes
- Logistic Regression

Both models will be trained and evaluated using the same dataset splits to support a fair comparison.

## 7. Model Evaluation

The models will be evaluated using:

- Accuracy
- Precision
- Recall
- Macro F1-score
- Confusion matrix

Macro F1-score will be particularly useful because the sentiment classes are not equally represented.

## 8. Project Structure

```text
chatgpt-sentiment/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── notebooks/
│   └── 01_data_inspection.ipynb
│
├── results/
│   ├── figures/
│   └── metrics/
│
├── .gitignore
├── requirements.txt
└── README.md
```

## 9. Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Hugging Face Datasets
- Jupyter Notebook
- Git and GitHub

## 10. Current Project Status

**Completed:**
- Project setup and environment configuration.
- Initial dataset inspection.
- Sentiment label analysis.
- Duplicate and conflicting-label analysis.
- Dataset cleaning.
- Education-related keyword filtering.
- Preliminary manual relevance audit.
- Data-quality and split-leakage checks.

**In Progress:**
- TF-IDF feature extraction.
- Machine-learning model implementation.
- Model evaluation and comparison.
- Results visualisation and interpretation.

## 11. Limitations

The dataset was originally collected and labelled before this project. Its sentiment labels have not yet been independently verified by human annotators.

Education-related posts are selected using keyword-based filtering, which may include irrelevant posts or exclude relevant posts that do not contain the selected keywords.

The manual relevance audit is based on a sample of 100 posts and should not be interpreted as a complete validation of the filtered dataset.

These limitations will be considered when interpreting the final model results.

## 12. Author

**Divyansh Chawla**  
BSc Computer Science
GISMA University of Applied Sciences, Berlin

**Module:** B198c8 – End-to-End Computer Science Project
