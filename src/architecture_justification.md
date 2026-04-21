# Architecture Justification – Transformer-based Contextual QA System

## 1. Selected Model Architecture

For this task, a pre-trained Transformer-based model (RoBERTa: `deepset/roberta-base-squad2`) was selected to perform extractive Question Answering (QA) on support tickets.

RoBERTa is an encoder-only Transformer model optimized for understanding context and extracting answer spans directly from input text.

This architecture is suitable because the task requires identifying a **specific span of text (technical component)** rather than generating new text.

---

## 2. Why Transformer over Decoder-only Models (e.g., GPT)

Decoder-only models such as GPT are designed for generative tasks, where the output is newly generated text.

However, this task requires **extractive QA**, where the answer must be directly copied from the input context.

Transformer encoder-based models (BERT/RoBERTa):

- Perform bidirectional context understanding
- Predict start and end positions of answer spans
- Are specifically trained on SQuAD-style QA datasets

Therefore, RoBERTa is more appropriate than GPT for span-based extraction.

---

## 3. Role of Self-Attention

Self-attention allows the model to compute relationships between all tokens in the input sequence simultaneously.

Each word attends to every other word, enabling:

- Identification of relevant entities (e.g., hardware components)
- Understanding relationships between distant words
- Improved context awareness in long support tickets

For example, the model can link "failure" at the end of a sentence to "NVIDIA RTX 3060 GPU" mentioned earlier in the text.

This capability is essential for extracting correct technical components from complex support tickets.

---

## 4. Role of Positional Encoding

Since Transformers do not process tokens sequentially, they require positional encoding to preserve word order.

Positional encoding ensures that:

- The model understands the sequence of tokens
- Word order and structure of the support ticket are maintained
- Meaning is preserved in long sentences

Without positional encoding, the model would treat input as a bag of words, losing important structural information.

---

## 5. Why Transformers outperform LSTMs

Compared to LSTMs, Transformers provide several advantages:

- **Parallel processing:** Transformers process all tokens simultaneously, improving efficiency.
- **Long-range dependency handling:** Self-attention captures relationships between distant words better than sequential LSTMs.
- **Better contextual understanding:** Bidirectional attention allows full sentence comprehension.
- **Scalability:** Transformers scale better with large datasets and pretraining.

LSTMs struggle with long sequences due to vanishing gradient issues, making them less effective for long support tickets.

---

## 6. Handling Long-Range Dependencies

The model was tested on support tickets where the answer appears far from the beginning of the text.

Due to self-attention, the Transformer can successfully identify relevant components even when:

- The technical component appears at the end of the sentence
- Multiple irrelevant details exist in the middle of the context

This demonstrates the model’s ability to capture long-range dependencies effectively.

---

## 7. Conclusion

A Transformer-based encoder model (RoBERTa) is the most suitable architecture for extractive QA tasks in support ticket analysis.

Its self-attention mechanism and positional encoding enable strong contextual understanding, outperforming traditional RNN-based models such as LSTMs.

This makes it highly effective for extracting precise technical components from complex and lengthy support tickets.