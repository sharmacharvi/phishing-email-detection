# AI-Driven Phishing Email Detection Using NLP

An end-to-end Natural Language Processing (NLP) and supervised machine learning pipeline built in Python to classify email messages as **Ham (0)** or **Spam / Phishing (1)**.

- **Colab Notebook:** [Open in Google Colab](https://colab.research.google.com/drive/1u0Cgf-eVe5p_37YVmQU7girJp4i6AwBs?usp=sharing)
- **Dataset:** `email_data.csv` — 5,572 labeled emails (4,825 Ham, 747 Spam)

---

## Project Overview

Phishing and spam emails rely on deceptive language patterns that static keyword filters often miss. This project cleans unstructured email messages, transforms them into TF-IDF feature vectors, benchmarks four supervised classification models, and serializes the top-performing classifier for inference on unseen messages.

### Workflow

1. **Data Cleaning & NLP Preprocessing:** Stripped HTML tags via `BeautifulSoup`, lowercased text, removed URLs, email addresses, numbers, punctuation, and English stopwords (`NLTK`), and mapped labels (`ham -> 0`, `spam -> 1`).
2. **Feature Engineering:** Extracted **3,000 TF-IDF features** (`ngram_range=(1, 2)`, `min_df=2`) and performed an **80/20 stratified train-test split** (`random_state=2`, 1,115 test samples).
3. **Model Training & Tuning:** Trained and compared **Logistic Regression**, **Multinomial Naive Bayes**, **Random Forest** (tuned with 5-fold `GridSearchCV`), and a **Multi-Layer Perceptron (MLP) Neural Network**.
4. **Serialization & Inference:** Saved the best-performing MLP classifier (`spam_detector_model.pkl`) and TF-IDF vectorizer (`tfidf_vectorizer.pkl`) using `joblib` for inference and probability scoring on unseen emails.

---

## Evaluation Results (Test Set — 1,115 Samples)

| Model | Accuracy | Precision (Spam) | Recall (Spam) | F1-Score (Spam) |
| :--- | :---: | :---: | :---: | :---: |
| **Neural Network (MLP)** | **98.12%** | **97.06%** | **88.59%** | **92.63%** |
| **Random Forest (Tuned)** | 97.58% | 96.21% | 85.23% | 90.39% |
| **Logistic Regression** | 97.22% | 100.00% | 79.19% | 88.39% |
| **Multinomial Naive Bayes** | 97.04% | 96.77% | 80.54% | 87.91% |

---

## Tech Stack

- **Language:** Python
- **NLP & Text Cleaning:** BeautifulSoup (`bs4`), Regex (`re`), NLTK
- **Machine Learning & Vectorization:** scikit-learn (`TfidfVectorizer`, `MLPClassifier`, `RandomForestClassifier`, `LogisticRegression`, `MultinomialNB`, `GridSearchCV`)
- **Data Analysis & Visualization:** Pandas, NumPy, Matplotlib, Seaborn, Joblib

---

## How to Run

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/sharmacharvi/phishing-email-detection.git](https://github.com/sharmacharvi/phishing-email-detection.git)
   cd phishing-email-detection
