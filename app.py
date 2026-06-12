import streamlit as st
import tensorflow as tf
import pandas as pd
from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing.sequence import pad_sequences

# --------------------------------------------------
# PAGE CONFIG
# --------------------------------------------------

st.set_page_config(
    page_title="LSTM Sentiment Analysis",
    page_icon="🎬",
    layout="wide"
)

# --------------------------------------------------
# LOAD MODEL
# --------------------------------------------------

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(
        "models/lstm_model.keras"
    )

model = load_model()

# --------------------------------------------------
# PARAMETERS
# --------------------------------------------------

VOCAB_SIZE = 10000
MAX_LEN = 200

word_index = imdb.get_word_index()

# --------------------------------------------------
# PREPROCESS
# --------------------------------------------------

def preprocess_text(text):

    words = text.lower().split()

    sequence = []

    for word in words:

        if word in word_index:

            sequence.append(
                word_index[word] + 3
            )

    padded = pad_sequences(
        [sequence],
        maxlen=MAX_LEN
    )

    return padded

st.markdown("""
<style>

/* Background */
.stApp{
    background: linear-gradient(
        135deg,
        #E8F4FF,
        #F5FAFF,
        #DCEEFF
    );
}

/* Main Title */
.title{
    text-align:center;
    color:#0F172A !important;
    font-size:55px;
    font-weight:bold;
}

/* Subtitle */
.subtitle{
    text-align:center;
    color:#334155 !important;
    font-size:20px;
    margin-bottom:20px;
}

/* Section Heading */
.section{
    color:#0F172A !important;
    font-size:36px;
    font-weight:bold;
}

/* Cards */
.card{
    background:white;
    padding:20px;
    border-radius:20px;
    text-align:center;
    box-shadow:0px 4px 12px rgba(0,0,0,0.08);
}

.card h2{
    color:#2563EB !important;
    font-size:28px;
}

.card h3{
    color:#334155 !important;
}

/* Dataframe */
[data-testid="stDataFrame"]{
    background:white;
    border-radius:15px;
}

/* Text Area */
textarea{
    background:white !important;
    color:black !important;
    font-size:16px !important;
}

/* Labels */
label{
    color:#0F172A !important;
    font-weight:bold !important;
}

/* Button */
.stButton > button{
    width:100%;
    height:55px;
    border-radius:12px;
    background:#2563EB;
    color:white;
    font-size:18px;
    font-weight:bold;
    border:none;
}

/* Metrics */
[data-testid="stMetricValue"]{
    color:#2563EB !important;
    font-weight:bold;
}

[data-testid="stMetricLabel"]{
    color:#0F172A !important;
    font-weight:bold;
}

/* General Text */
p, span{
    color:#111827 !important;
}

/* Headings */
h1,h2,h3,h4{
    color:#0F172A !important;
}

</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# TITLE
# --------------------------------------------------

st.markdown("""
<div class='title'>
🎬 LSTM Sentiment Analysis
</div>
""", unsafe_allow_html=True)

st.markdown("""
<div class='subtitle'>
Movie Review Classification using Long Short-Term Memory Networks
</div>
""", unsafe_allow_html=True)

st.write("")

# --------------------------------------------------
# DATASET OVERVIEW
# --------------------------------------------------

st.markdown(
"""
<h2 class='section'>
📊 Dataset Overview
</h2>
""",
unsafe_allow_html=True
)

c1, c2, c3, c4 = st.columns(4)

with c1:
    st.markdown("""
    <div class='card'>
        <h3>Training Samples</h3>
        <h2>25,000</h2>
    </div>
    """, unsafe_allow_html=True)

with c2:
    st.markdown("""
    <div class='card'>
        <h3>Testing Samples</h3>
        <h2>25,000</h2>
    </div>
    """, unsafe_allow_html=True)

with c3:
    st.markdown("""
    <div class='card'>
        <h3>Vocabulary Size</h3>
        <h2>10,000</h2>
    </div>
    """, unsafe_allow_html=True)

with c4:
    st.markdown("""
    <div class='card'>
        <h3>Classes</h3>
        <h2>Positive / Negative</h2>
    </div>
    """, unsafe_allow_html=True)

st.write("")

# --------------------------------------------------
# MODEL ARCHITECTURE
# --------------------------------------------------

st.markdown(
"""
<h2 class='section'>
🧠 Model Architecture
</h2>
""",
unsafe_allow_html=True
)

st.markdown("""
<div style="
background:white;
padding:30px;
border-radius:20px;
box-shadow:0px 4px 12px rgba(0,0,0,0.08);
text-align:center;
font-size:22px;
font-weight:bold;
color:#1E3A5F;
line-height:2.2;
">

📥 Input Review

⬇️

🔤 Embedding Layer

⬇️

🧠 LSTM (64)

⬇️

🔗 Dense (32)

⬇️

🎯 Dropout (0.3)

⬇️

⚡ Dense (1)

⬇️

✅ Positive / ❌ Negative

</div>
""", unsafe_allow_html=True)
# --------------------------------------------------
# DATASET PREVIEW
# --------------------------------------------------

st.markdown(
"""
<h2 class='section'>
📝 Dataset Preview (First 5 Rows)
</h2>
""",
unsafe_allow_html=True
)

(X_train, y_train), _ = imdb.load_data(
    num_words=VOCAB_SIZE
)

reverse_word_index = {
    value + 3: key
    for key, value in word_index.items()
}

reverse_word_index[0] = "<PAD>"
reverse_word_index[1] = "<START>"
reverse_word_index[2] = "<UNK>"
reverse_word_index[3] = "<UNUSED>"

reviews = []

for i in range(5):

    review_text = " ".join(
        reverse_word_index.get(token, "?")
        for token in X_train[i][:60]
    )

    reviews.append({
        "Review": review_text,
        "Sentiment":
        "Positive" if y_train[i] == 1
        else "Negative"
    })

preview_df = pd.DataFrame(reviews)

st.dataframe(
    preview_df,
    use_container_width=True
)

# --------------------------------------------------
# PREDICTION
# --------------------------------------------------

st.markdown(
"""
<h2 class='section'>
✍ Analyze Your Own Review
</h2>
""",
unsafe_allow_html=True
)

review = st.text_area(
    "",
    height=180,
    placeholder="Example: This movie was amazing with excellent acting and storyline..."
)

if st.button("Analyze Sentiment"):

    if review.strip() == "":

        st.warning(
            "Please enter a movie review."
        )

    else:

        sequence = preprocess_text(
            review
        )

        prediction = model.predict(
            sequence,
            verbose=0
        )

        score = float(
            prediction[0][0]
        )

        st.subheader(
            "Prediction Result"
        )

        if score >= 0.5:

            st.markdown(f"""
            <div style="
            background:#DCFCE7;
            padding:20px;
            border-radius:15px;
            color:#166534;
            font-size:22px;
            font-weight:bold;
            ">
            😊 Positive Review
            </div>
            """, unsafe_allow_html=True)

            st.metric(
                "Confidence",
                f"{score*100:.2f}%"
            )

        else:

            st.markdown(f"""
            <div style="
            background:#FEE2E2;
            padding:20px;
            border-radius:15px;
            color:#991B1B;
            font-size:22px;
            font-weight:bold;
            ">
            😞 Negative Review
            </div>
            """, unsafe_allow_html=True)

            st.metric(
                "Confidence",
                f"{(1-score)*100:.2f}%"
            )