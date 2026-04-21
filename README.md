# NLP Support System

An end-to-end Natural Language Processing system designed to classify and analyze support tickets using multiple machine learning and deep learning approaches including TF-IDF, Word2Vec, LSTM, and Transformer-based QA models.

---

## Project Overview

This project aims to build an intelligent support ticket system capable of:
- Classifying support tickets into categories
- Providing question answering using transformer models
- Comparing multiple NLP approaches for performance evaluation

---

## Project Structure

```
nlp-support-system/
├── data/                  # Raw dataset
├── models/               # Trained models (TF-IDF, Word2Vec, LSTM)
├── reports/              # Evaluation reports
├── results/              # Output predictions and QA results
└── src/                  # Source code
```

---

##  Methods Used

### 1. TF-IDF Baseline
- Traditional text representation
- Used for baseline classification

### 2. Word2Vec Model
- Captures semantic meaning of words
- Improves similarity understanding

### 3. LSTM Classifier
- Deep learning sequence model
- Handles contextual dependencies in text

### 4. Transformer QA Model
- Advanced NLP model for question answering
- Provides context-aware responses

---

##  Installation

```bash
git clone https://github.com/your-username/nlp-support-system.git
cd nlp-support-system

pip install -r requirements.txt
```

---

## How to Run

### 1. Data Processing
```bash
python src/data_pipeline.py
```

### 2. Train LSTM Model
```bash
python src/lstm_classifier.py
```

### 3. Run Transformer QA
```bash
python src/transformer_qa.py
```

---

## Evaluation

Model performance is stored in:
- `reports/evaluation_report_m1.txt`
- `reports/evaluation_report_m2.txt`

Includes:
- Accuracy
- Precision / Recall
- F1-score

---

## Outputs

- `results/qa_results.json` → QA model outputs
- Trained models stored in `/models`

---

## Technologies Used

- Python
- Scikit-learn
- PyTorch
- Gensim (Word2Vec)
- Transformers (Hugging Face)
- Pandas / NumPy

---

## Future Improvements

- Add BERT fine-tuning for classification
- Deploy model using Flask / FastAPI
- Add real-time ticket ingestion system
- Improve dataset balancing


## 📄 License

This project is for educational purposes.
