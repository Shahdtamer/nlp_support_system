import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
import spacy
import re
base_link='data/raw_tickets.csv'
nlp = spacy.load("en_core_web_sm")
def load_data(df_path):
    df = pd.read_csv(df_path)
    return df
def preprocess_text(text):
    text = text.lower()
    text=text.replace('\n', ' ') # Remove newline characters
    text=re.sub(r'[^a-zA-Z0-9\s]', ' ', text) # Remove special characters and punctuation
    text = re.sub(r'\s+', ' ', text).strip() # Remove extra whitespace
    doc = nlp(text)
    tokens = [token.lemma_ for token in doc if not token.is_stop and not token.is_punct]
    return ' '.join(tokens)
def preprocess_data(df):
    df['processed_text'] = df['text'].apply(preprocess_text)
    return df








