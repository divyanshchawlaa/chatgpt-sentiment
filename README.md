# Sentiment Analysis of Public Opinions Towards ChatGPT in Education Using Machine Learning

## Project overview

This project explores how machine-learning models can classify public posts about ChatGPT in an educational context. It uses natural language processing (NLP) and supervised multiclass classification to assign each post one of three sentiment labels: negative, neutral or positive.

The project includes data inspection and cleaning, education-related filtering, conventional machine-learning baselines, a fine-tuned DistilBERT model and a Streamlit application for trying the selected model.

**Research question**

How effectively can machine-learning models classify sentiment in public posts about ChatGPT in education as positive, negative or neutral?

## Dataset

The project uses the publicly available [ChatGPT Sentiment dataset on Hugging Face](https://huggingface.co/datasets/aliiil02/chat-gpt-sentiment_preprocess).

The original dataset contains 219,294 records across training, validation and test splits. Its labels are mapped as follows:

| Label | Sentiment |
|---:|---|
| 0 | Negative |
| 1 | Neutral |
| 2 | Positive |

### Data preparation

The data preparation process included:

- Inspecting the original records, text fields and sentiment labels.
- Checking missing values, duplicate texts and conflicting labels.
- Excluding tweet texts with conflicting sentiment labels.
- Removing duplicate texts across splits while retaining the occurrence from the test split where a text appeared in more than one split.
- Identifying education-related posts using a keyword-based filter.
- Carrying out a preliminary manual relevance audit of a sample of 100 posts.

The resulting education-related dataset contains **14,307 records**:

| Split | Records |
|---|---:|
| Training | 8,990 |
| Validation | 2,220 |
| Test | 3,097 |
| **Total** | **14,307** |

Sentiment distribution:

| Sentiment | Records | Percentage |
|---|---:|---:|
| Negative | 6,457 | 45.13% |
| Positive | 4,129 | 28.86% |
| Neutral | 3,721 | 26.01% |
| **Total** | **14,307** | **100%** |

The keyword filter is an approximation. It can include posts that are not genuinely about education and miss relevant posts that do not contain the selected terms.

## Modelling approach

### Conventional machine-learning models

TF-IDF was used to convert text into numerical features. Multinomial Naive Bayes and Logistic Regression were compared using stratified 10-fold cross-validation on the training data. The TF-IDF vectoriser was kept inside each pipeline so that its vocabulary and weighting were learned within each training fold.

Balanced Logistic Regression was selected as the strongest conventional configuration based on macro F1. A combined word- and character-level TF-IDF representation was also evaluated. Its best validation result was:

| Metric | Validation score |
|---|---:|
| Accuracy | 71.22% |
| Macro F1-score | 68.59% |

### DistilBERT

The project then fine-tuned `distilbert/distilbert-base-uncased` for three-class sentiment classification. The initial DistilBERT model achieved 81.04% validation accuracy and 78.76% validation macro F1-score.

A focused augmentation experiment added 45 manually written, education-related examples (15 per sentiment class), repeated three times in the training data. The validation set was not changed during this experiment.

The augmented model was selected as the final model because it achieved the strongest validation results among the evaluated configurations.

**Final DistilBERT validation results**

| Metric | Score |
|---|---:|
| Accuracy | 81.85% |
| Macro precision | 79.80% |
| Macro recall | 79.95% |
| Macro F1-score | 79.86% |

Class-level F1-scores:

| Sentiment | F1-score |
|---|---:|
| Negative | 89.35% |
| Neutral | 67.37% |
| Positive | 82.86% |

These are validation results. An independent final test-set evaluation was not completed for the DistilBERT model. The earlier TF-IDF test results belong to a different model and should not be treated as the DistilBERT test performance.

## Streamlit application

A Streamlit application is included in `app/streamlit_app.py`. It loads the fine-tuned model from `models/distilbert_sentiment_augmented`, accepts a text input and displays the predicted sentiment together with the model's estimated scores for the three classes.

The application displays the model's validation accuracy and macro F1-score for context. Example predictions in the interface are demonstrations, not additional evaluation results.

### Run locally

The project uses Python 3.12. From a terminal:

1. Clone the repository:

   ```bash
   git clone https://github.com/divyanshchawlaa/chatgpt-sentiment.git
   cd chatgpt-sentiment
   ```

2. Install and initialise Git LFS, then retrieve the model weights:

   ```bash
   git lfs install
   git lfs pull
   ```

   Git LFS is required because the fine-tuned model weights are stored as a large-file object.

3. Create and activate a virtual environment:

   **macOS / Linux**

   ```bash
   python3.12 -m venv .venv
   source .venv/bin/activate
   ```

   **Windows PowerShell**

   ```powershell
   py -3.12 -m venv .venv
   .venv\Scripts\Activate.ps1
   ```

4. Install the project dependencies:

   ```bash
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

5. Start the application from the project root:

   ```bash
   streamlit run app/streamlit_app.py
   ```

Streamlit will print a local address in the terminal. Open that address in a browser to use the application.

## Repository structure

```text
chatgpt-sentiment/
├── app/
│   └── streamlit_app.py
├── data/
│   ├── raw/
│   └── processed/
├── models/
│   └── distilbert_sentiment_augmented/
├── notebooks/
│   ├── 01_data_inspection.ipynb
│   ├── 02_model_training.ipynb
│   └── 03_distilbert_experiment.ipynb
├── results/
│   ├── figures/
│   └── metrics/
├── .gitattributes
├── .gitignore
├── README.md
└── requirements.txt
```

The raw and processed dataset files and local virtual environments are excluded from the repository. The selected DistilBERT model weights are stored using Git LFS.

## Technologies

- Python
- PyTorch
- Hugging Face Transformers and Datasets
- Scikit-learn
- Pandas and NumPy
- Matplotlib and Seaborn
- Streamlit
- Jupyter Notebook
- Git, GitHub and Git LFS

## Limitations

- The source dataset was pre-labelled; its labels were not independently verified across the full dataset.
- Education-related posts were selected using keywords, so the filtered data may contain false positives and false negatives.
- The manual relevance audit covered a sample of 100 posts and is not a full validation of the filtered dataset.
- The manually written augmentation examples are a small, targeted addition and do not replace a larger independently annotated dataset.
- Neutral sentiment remains more difficult to classify than negative or positive sentiment.
- The DistilBERT results reported here are validation results; an independent final test evaluation of that model was not completed.
- The dataset does not provide sufficient demographic information to support reliable demographic comparisons or conclusions about the wider population.

The model's predictions should therefore be interpreted as estimates based on patterns in this dataset, not as definitive measures of public opinion.

## Author

**Divyansh Chawla**  
BSc Computer Science  
GISMA University of Applied Sciences, Berlin

**Module:** B198c8 – End-to-End Computer Science Project
