
import streamlit as st
import pickle
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

# -------------------- Page Configuration --------------------

st.set_page_config(
    page_title="Next Word Prediction",
    page_icon="✍️",
    layout="centered"
)

# -------------------- Theme Selection --------------------

if "theme" not in st.session_state:
    st.session_state.theme = "Light"

theme = st.radio(
    "Appearance",
    ["Light", "Dark"],
    horizontal=True,
    key="theme",
    label_visibility="collapsed"
)

if theme == "Light":
    bg = "#FFFFFF"
    text = "#171717"
    secondary = "#666666"
    surface = "#EAEAEA"
    border = "#D1D5DB"
    input_bg = "#FFFFFF"
    input_text = "#111111"
    placeholder_text = "#777777"
    button_bg = "#171717"
    button_text = "#FFFFFF"
    tab_bg = "#FFFFFF"

else:
    bg = "#111111"
    text = "#F5F5F5"
    secondary = "#BBBBBB"
    surface = "#202020"
    border = "#444444"
    input_bg = "#202020"
    input_text = "#FFFFFF"
    placeholder_text = "#BBBBBB"
    button_bg = "#F5F5F5"
    button_text = "#111111"
    tab_bg = "#111111"


# -------------------- Custom Styling --------------------

st.markdown(f"""
<style>

    :root {{
        --app-bg: {bg};
        --app-text: {text};
        --app-secondary: {secondary};
        --app-surface: {surface};
        --app-border: {border};
        --input-bg: {input_bg};
        --input-text: {input_text};
        --placeholder-text: {placeholder_text};
        --button-bg: {button_bg};
        --button-text: {button_text};
    }}

    /* Main application */

    .stApp {{
        background-color: var(--app-bg);
        color: var(--app-text);
    }}

    [data-testid="stHeader"] {{
        background-color: var(--app-bg);
    }}

    [data-testid="stMain"] {{
        background-color: var(--app-bg);
    }}

    .main .block-container {{
        max-width: 850px;
        padding-top: 2.5rem;
        padding-bottom: 3rem;
    }}

    /* Headings and text */

    h1, h2, h3, h4, p, label {{
        color: var(--app-text) !important;
    }}

    [data-testid="stMarkdownContainer"] p {{
        color: var(--app-text) !important;
    }}

    /* Text input and text area */

    [data-testid="stTextInput"] input,
    [data-testid="stTextArea"] textarea,
    [data-baseweb="input"] input,
    [data-baseweb="textarea"] textarea {{
        background-color: var(--input-bg) !important;
        color: var(--input-text) !important;
        -webkit-text-fill-color: var(--input-text) !important;
        caret-color: var(--input-text) !important;
        border: 1px solid var(--app-border) !important;
        border-radius: 10px !important;
        opacity: 1 !important;
    }}

    /* Placeholder */

    [data-testid="stTextInput"] input::placeholder,
    [data-testid="stTextArea"] textarea::placeholder,
    [data-baseweb="input"] input::placeholder,
    [data-baseweb="textarea"] textarea::placeholder {{
        color: var(--placeholder-text) !important;
        -webkit-text-fill-color: var(--placeholder-text) !important;
        opacity: 1 !important;
    }}

    /* Input focus */

    [data-testid="stTextInput"] input:focus,
    [data-testid="stTextArea"] textarea:focus {{
        border-color: var(--app-secondary) !important;
        box-shadow: none !important;
    }}

    /* Buttons */

    .stButton > button {{
        background-color: var(--button-bg) !important;
        color: var(--button-text) !important;
        border: 1px solid var(--button-bg) !important;
        border-radius: 9px !important;
        padding: 0.55rem 1.3rem !important;
        font-weight: 600 !important;
        width: 100%;
        transition: 0.2s ease;
    }}

    .stButton > button:hover {{
        opacity: 0.85;
        border-color: var(--app-secondary) !important;
    }}

    .stButton > button p {{
        color: var(--button-text) !important;
    }}

    /* Tabs */

    [data-testid="stTabs"] {{
        color: var(--app-text);
    }}

    [data-testid="stTabs"] button {{
        color: var(--app-secondary) !important;
        font-weight: 600;
    }}

    [data-testid="stTabs"] button[aria-selected="true"] {{
        color: var(--app-text) !important;
        border-bottom-color: var(--app-text) !important;
    }}

    /* Alerts and results */

    [data-testid="stAlert"] {{
        background-color: var(--app-surface) !important;
        border: 1px solid var(--app-border) !important;
        color: var(--app-text) !important;
    }}

    [data-testid="stAlert"] p {{
        color: var(--app-text) !important;
    }}

    /* Radio buttons */

    [data-testid="stRadio"] label {{
        color: var(--app-text) !important;
    }}

    /* Divider */

    hr {{
        border-color: var(--app-border) !important;
    }}

    /* Remove unnecessary top decoration */

    #MainMenu {{
        visibility: hidden;
    }}

    footer {{
        visibility: hidden;
    }}

</style>
""", unsafe_allow_html=True)


# -------------------- Load Model --------------------

@st.cache_resource
def load_resources():

    model = load_model(
        "lstm_model (1).h5",
        compile=False
    )

    with open("tokenizer.pkl", "rb") as f:
        tokenizer = pickle.load(f)

    with open("max_len.pkl", "rb") as f:
        max_len = pickle.load(f)

    index_word = {
        index: word
        for word, index in tokenizer.word_index.items()
    }

    return model, tokenizer, max_len, index_word


try:
    model, tokenizer, max_len, index_word = load_resources()

except Exception as e:
    st.error(f"Could not load the model files: {e}")
    st.stop()


# -------------------- Next Word Prediction --------------------

def predict_next_word(text):

    sequence = tokenizer.texts_to_sequences([text])[0]

    if not sequence:
        return None

    padded = pad_sequences(
        [sequence],
        maxlen=max_len,
        padding="pre",
        truncating="pre"
    )

    prediction = model.predict(
        padded,
        verbose=0
    )

    predicted_index = int(np.argmax(prediction[0]))

    return index_word.get(predicted_index)


# -------------------- Sentence Generation --------------------

def generate_sentence(start_word, total_words=15):

    sequence = tokenizer.texts_to_sequences([start_word])[0]

    if len(sequence) != 1:
        return None

    generated_words = [start_word.strip()]

    for _ in range(total_words - 1):

        padded = pad_sequences(
            [sequence],
            maxlen=max_len,
            padding="pre",
            truncating="pre"
        )

        prediction = model.predict(
            padded,
            verbose=0
        )

        predicted_index = int(np.argmax(prediction[0]))

        next_word = index_word.get(predicted_index)

        if not next_word:
            break

        sequence.append(predicted_index)
        generated_words.append(next_word)

    return " ".join(generated_words)


# -------------------- Application Interface --------------------

st.title("Next Word Prediction")

st.write(
    "Predict the next word or generate text using your input."
)

st.divider()

tab1, tab2 = st.tabs([
    "Next Word Prediction",
    "Sentence Generation"
])


# -------------------- Tab 1: Next Word Prediction --------------------

with tab1:

    st.subheader("Next Word Prediction")

    st.write(
        "Enter a sentence or a few words. "
        "The model will predict the next word."
    )

    user_text = st.text_area(
        "Your text",
        placeholder="Example: I am learning",
        height=120,
        key="prediction_input"
    )

    if st.button(
        "Predict Next Word",
        key="predict_button"
    ):

        if not user_text.strip():

            st.warning("Please enter some text first.")

        else:

            result = predict_next_word(user_text)

            if result:

                st.success(
                    f"Next predicted word: **{result}**"
                )

            else:

                st.warning(
                    "No known words found. Try different text."
                )


# -------------------- Tab 2: Sentence Generation --------------------

with tab2:

    st.subheader("Sentence Generation")

    st.write(
        "Enter one starting word to generate text."
    )

    start_word = st.text_input(
        "Starting word",
        placeholder="Example: I",
        key="generation_input"
    )

    if st.button(
        "Generate Text",
        key="generate_button"
    ):

        if not start_word.strip():

            st.warning("Please enter a starting word.")

        elif len(start_word.strip().split()) != 1:

            st.warning(
                "Please enter only one starting word."
            )

        else:

            sentence = generate_sentence(
                start_word.strip()
            )

            if sentence:

                st.success("Text generated successfully.")

                st.markdown("**Generated Text**")

                st.info(sentence)

            else:

                st.warning(
                    "This word is not available in the model vocabulary."
                )
