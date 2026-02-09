# ----------------------------
# Cell 1: Import libraries
# ----------------------------
import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout
from sklearn.preprocessing import LabelEncoder

# ----------------------------
# Cell 2: Load the dataset
# ----------------------------
# Assuming train and test CSV files are loaded as DataFrames:
# train_data = pd.read_csv('train.csv')  # columns: ['label', 'message']
# test_data = pd.read_csv('test.csv')    # columns: ['label', 'message']

# Example preview
train_data.head()
test_data.head()

# ----------------------------
# Cell 3: Preprocessing
# ----------------------------
# Encode labels: 'ham' -> 0, 'spam' -> 1
label_encoder = LabelEncoder()
y_train = label_encoder.fit_transform(train_data['label'])
y_test = label_encoder.transform(test_data['label'])

# Tokenize text messages
MAX_VOCAB = 5000
tokenizer = Tokenizer(num_words=MAX_VOCAB, oov_token="<OOV>")
tokenizer.fit_on_texts(train_data['message'])

# Convert text to sequences
X_train_seq = tokenizer.texts_to_sequences(train_data['message'])
X_test_seq = tokenizer.texts_to_sequences(test_data['message'])

# Pad sequences
MAX_LEN = 100
X_train_pad = pad_sequences(X_train_seq, maxlen=MAX_LEN, padding='post', truncating='post')
X_test_pad = pad_sequences(X_test_seq, maxlen=MAX_LEN, padding='post', truncating='post')

# ----------------------------
# Cell 4: Build the model
# ----------------------------
model = Sequential([
    Embedding(input_dim=MAX_VOCAB, output_dim=32, input_length=MAX_LEN),
    LSTM(64, return_sequences=False),
    Dense(32, activation='relu'),
    Dropout(0.5),
    Dense(1, activation='sigmoid')  # output probability
])

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
model.summary()

# ----------------------------
# Cell 5: Train the model
# ----------------------------
history = model.fit(
    X_train_pad, y_train,
    validation_split=0.2,
    epochs=5,
    batch_size=32,
    verbose=1
)

# ----------------------------
# Cell 6: Evaluate the model
# ----------------------------
loss, accuracy = model.evaluate(X_test_pad, y_test, verbose=2)
print(f"Test Accuracy: {accuracy*100:.2f}%")

# ----------------------------
# Cell 7: Predict function
# ----------------------------
def predict_message(message):
    # Convert text to sequence
    seq = tokenizer.texts_to_sequences([message])
    pad_seq = pad_sequences(seq, maxlen=MAX_LEN, padding='post', truncating='post')
    
    # Predict probability
    prob = model.predict(pad_seq)[0][0]
    
    label = 'spam' if prob >= 0.5 else 'ham'
    return [float(prob), label]

# ----------------------------
# Cell 8: Example usage
# ----------------------------
example_messages = [
    "Congratulations! You've won a $1000 gift card. Call now!",
    "Hey, are we still meeting for lunch tomorrow?"
]

for msg in example_messages:
    print(f"Message: {msg}")
    print("Prediction:", predict_message(msg))
