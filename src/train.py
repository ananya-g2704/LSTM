import tensorflow as tf
from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Embedding,
    LSTM,
    Dense,
    Dropout
)
import os

# ----------------------------------------
# PARAMETERS
# ----------------------------------------

VOCAB_SIZE = 10000
MAX_LEN = 200

# ----------------------------------------
# LOAD DATASET
# ----------------------------------------

(X_train, y_train), (X_test, y_test) = imdb.load_data(
    num_words=VOCAB_SIZE
)

X_train = pad_sequences(
    X_train,
    maxlen=MAX_LEN
)

X_test = pad_sequences(
    X_test,
    maxlen=MAX_LEN
)

# ----------------------------------------
# MODEL
# ----------------------------------------

model = Sequential([

    Embedding(
        VOCAB_SIZE,
        128,
        input_length=MAX_LEN
    ),

    LSTM(
        64,
        dropout=0.2,
        recurrent_dropout=0.2
    ),

    Dense(
        32,
        activation="relu"
    ),

    Dropout(0.3),

    Dense(
        1,
        activation="sigmoid"
    )
])

model.summary()

# ----------------------------------------
# COMPILE
# ----------------------------------------

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

# ----------------------------------------
# TRAIN
# ----------------------------------------

history = model.fit(
    X_train,
    y_train,
    epochs=5,
    batch_size=64,
    validation_split=0.1,
    verbose=2
)

# ----------------------------------------
# EVALUATE
# ----------------------------------------

loss, acc = model.evaluate(
    X_test,
    y_test,
    verbose=0
)

print("\nTraining Complete")
print(f"Test Accuracy: {acc:.4f}")

# ----------------------------------------
# SAVE
# ----------------------------------------

os.makedirs(
    "models",
    exist_ok=True
)

model.save(
    "models/lstm_model.keras"
)

print("Model Saved Successfully")