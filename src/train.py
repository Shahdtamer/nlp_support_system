from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score
from sklearn.model_selection import train_test_split
import joblib
from data_pipeline import load_data, preprocess_data
from sklearn import preprocessing
from gensim.models import Word2Vec
base_link='data/raw_tickets.csv'
dataset=load_data(base_link)
df=preprocess_data(dataset)
x=df['processed_text']
y=df['category']
# Split the data into training and testing sets
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)
# Encode the labels
label_encoder = preprocessing.LabelEncoder()
y_train_encoded = label_encoder.fit_transform(y_train)
y_test_encoded = label_encoder.transform(y_test)
# TF-IDF Vectorization and Logistic Regression
vectorizer = TfidfVectorizer()
x_train_tf = vectorizer.fit_transform(x_train)
x_test_tf = vectorizer.transform(x_test)
# Train and evaluate the model
model_tf=LogisticRegression()
model_tf.fit(x_train_tf, y_train_encoded)
y_pred_tf=model_tf.predict(x_test_tf)
acc_tf=accuracy_score(y_test_encoded, y_pred_tf)
print("TF-IDF Accuracy:", acc_tf)
print("Classification Report:\n", classification_report(y_test_encoded, y_pred_tf))
# Save
joblib.dump(vectorizer, "models/tfidf_vectorizer.pkl")
joblib.dump(model_tf, "models/tfidf_baseline_model.pkl")
#word2vec
from gensim.models import Word2Vec  
sentences = [text.split() for text in x_train]
model = Word2Vec(sentences=sentences, vector_size=100, window=5, min_count=1, workers=4)
import numpy as np
def vectorize(doc, model):
    vectors = [
        model.wv[word]
        for word in doc.split()
        if word in model.wv
    ]

    if len(vectors) == 0:
        return np.zeros(100)

    return np.mean(vectors, axis=0)
x_train_w2v = np.array([vectorize(doc, model) for doc in x_train])
x_test_w2v = np.array([vectorize(doc, model) for doc in x_test])
model_w2v=LogisticRegression()
model_w2v.fit(x_train_w2v, y_train_encoded)
y_pred_w2v=model_w2v.predict(x_test_w2v)
acc_w2v=accuracy_score(y_test_encoded, y_pred_w2v)
print("Word2Vec Accuracy:", acc_w2v)
print("Classification Report:\n", classification_report(y_test_encoded, y_pred_w2v))
# Save
joblib.dump(model_w2v, "models/word2vec_model.pkl")


