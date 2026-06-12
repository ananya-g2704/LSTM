import tensorflow as tf
from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing.sequence import pad_sequences

VOCAB_SIZE = 10000
MAX_LEN = 200

model = tf.keras.models.load_model(
    "models/lstm_model.keras"
)

word_index = imdb.get_word_index()

review = """
the movie was boring and not a family entertainer
"""

tokens = []

for word in review.lower().split():

    if word in word_index:

        tokens.append(
            word_index[word] + 3
        )

sequence = pad_sequences(
    [tokens],
    maxlen=MAX_LEN
)

prediction = model.predict(
    sequence,
    verbose=0
)

print("Score:", prediction[0][0])

if prediction[0][0] > 0.5:
    print("Positive")
else:
    print("Negative")