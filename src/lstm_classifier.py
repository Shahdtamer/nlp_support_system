import torch
import torch.nn as nn
from data_pipeline import load_data, preprocess_data
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from collections import Counter
from torch.utils.data import Dataset, DataLoader
import torch.optim as optim
import random
DEVICE= torch.device("cuda"if torch.cuda.is_available() else "cpu")
base_link='data/raw_tickets.csv'
dataset=load_data(base_link)
df=preprocess_data(dataset)
x=df['processed_text']
y=df['category']
# Split the data into training and testing sets
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)
# Encode the labels
label_encoder = LabelEncoder()
y_train_encoded = label_encoder.fit_transform(y_train)
y_test_encoded = label_encoder.transform(y_test)
#tokenization 
max_vocab=500
tokenizer = lambda x: x.split()
x_train_tokens=x_train.apply(tokenizer)
x_test_tokens = x_test.apply(tokenizer)
#build vocab
counter=Counter()
for text in x_train_tokens:
    counter.update(text)
most_common = counter.most_common(max_vocab - 2)

word2idx = {
    "<PAD>": 0,
    "<UNK>": 1
}

for word, _ in most_common:
    word2idx[word] = len(word2idx) #the next have 3 index because the 0 is pad and 1 is unk,len(word2idx)gives the next index
#encoding
def encoding(text_tokens):
    return[word2idx.get(word,1)for word in text_tokens] #give me the index of the word 
x_train_seq=x_train_tokens.apply(encoding)
x_test_seq=x_test_tokens.apply(encoding)
#Padding
max_length=100
def padding(seq):
    seq=seq[:max_length] #cut if too long
    return seq +[0]*(max_length-len(seq))
x_train_pad=torch.tensor([padding(seq) for seq in x_train_seq],dtype=torch.long)
x_test_pad=torch.tensor([padding(seq) for seq in x_test_seq])
y_train_tensor = torch.tensor(y_train_encoded)
y_test_tensor = torch.tensor(y_test_encoded) #convert lists to tensors for the model
#dataset and dataloaders

class TicketDataset(Dataset):
    def __init__(self, x, y):
        self.x = x
        self.y = y

    def __len__(self):
        return len(self.x)

    def __getitem__(self, idx):
        return self.x[idx], self.y[idx]


train_dataset = TicketDataset(x_train_pad, y_train_tensor)
test_dataset = TicketDataset(x_test_pad, y_test_tensor)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=32)
#RNN
vocab_size=len(word2idx)
class RNNClassifier(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, num_classes):
        super().__init__()

        self.embedding = nn.Embedding(vocab_size, embed_dim,padding_idx=0)
        self.rnn = nn.RNN(embed_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, num_classes)

    def forward(self, x):
        x = self.embedding(x)
        output, h_n = self.rnn(x)
        return self.fc(h_n[-1])
    #train function
def train(model, train_loader, test_loader,model_name,epochs=20, lr=0.006495749351763896):

    model.to(DEVICE)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    best_acc = 0

    for epoch in range(epochs):

        # TRAIN
        model.train()
        total_loss = 0

        for x, y in train_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)

            optimizer.zero_grad()
            outputs = model(x)

            loss = criterion(outputs, y)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        # VALIDATION
        model.eval()
        correct = 0
        total = 0
        val_loss = 0

        with torch.no_grad():
            for x, y in test_loader:
                x, y = x.to(DEVICE), y.to(DEVICE)

                outputs = model(x)
                loss = criterion(outputs, y)
                val_loss += loss.item()

                preds = torch.argmax(outputs, dim=1)

                correct += (preds == y).sum().item()
                total += y.size(0)

        avg_train_loss = total_loss / len(train_loader)
        avg_val_loss = val_loss / len(test_loader)
        acc = correct / total

        print(f"Epoch {epoch+1}/{epochs}")
        print(f"train_loss={avg_train_loss:.4f}, val_loss={avg_val_loss:.4f}, val_acc={acc:.4f}")

        # save best model
        if acc > best_acc:
            best_acc = acc
        if model_name=="lstm":
         torch.save(model.state_dict(), 'models/lstm_model.h5')
            
    return best_acc
model_rnn=RNNClassifier(vocab_size,128,128,4).to(DEVICE)
train(model_rnn, train_loader, test_loader, epochs=10,model_name="rnn")
#lstm
class LSTMClassifier(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, num_classes):
        super().__init__()

        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.dropout = nn.Dropout(0.3)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, num_classes)

    def forward(self, x):
        x = self.embedding(x)
        output, (h_n, c_n) = self.lstm(x)
        out = self.dropout(h_n[-1])
        return self.fc(out)

model_lstm=LSTMClassifier(vocab_size,210,210,4).to(DEVICE)
train(model_lstm, train_loader, test_loader, epochs=10,model_name="lstm") 




    


