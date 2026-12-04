# ✍️ Next Word Prediction Using LSTM

An interactive **Next Word Prediction** application built using **Deep Learning (LSTM)** and deployed with **Streamlit**. This project predicts the next word based on user input and can also generate a short sequence of text starting from a single word.

##  Live Demo

# ✍️ Next Word Prediction Using LSTM

### [Click Here to Open Live App](https://next-word-generator-prediction.streamlit.app/)

🔗 **GitHub Repository:** https://github.com/mehedihasanovi222/Next-Word-Prediction

## Project Overview

Next Word Prediction is a Natural Language Processing (NLP) application that uses a Long Short-Term Memory (LSTM) neural network to predict the most likely next word in a given text sequence.

The application provides two main functionalities:

1. **Next Word Prediction:** Predicts the next word based on a sentence or text provided by the user.
2. **Sentence Generation:** Generates a short sequence of text starting from a single input word by repeatedly predicting the next word.

## ✨ Features

- Next Word Prediction from user-provided text.
- Automatic text generation from a single starting word.
- LSTM-based Deep Learning model.
- Interactive and user-friendly Streamlit interface.
- Light Mode and Dark Mode themes.
- Input validation and error handling.
- Pre-trained model and tokenizer loading for prediction.

## 🧠 Model and Methodology

The project uses a **Long Short-Term Memory (LSTM)** network, a type of Recurrent Neural Network (RNN) designed to learn sequential patterns in data.

### Text Processing

- Tokenization using Keras Tokenizer.
- Conversion of text into numerical sequences.
- Sequence padding using `pad_sequences`.
- Vocabulary-based word-to-index mapping.
- Next word selection using the model's prediction probabilities.

### Prediction Process

1. The user enters a sentence or starting word.
2. The tokenizer converts the text into numerical sequences.
3. The input sequence is padded to the required maximum length.
4. The trained LSTM model predicts the next word.
5. The predicted word is returned to the user.

## 📊 Dataset

The model was developed using a quote-based text dataset.

- Dataset file: `qoute_dataset.csv`
- Total records: 3,038
- Columns:
  - `quote`
  - `Author`

The text data was used for learning word sequences and language patterns.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| TensorFlow | Deep Learning framework |
| Keras | Neural network and LSTM implementation |
| LSTM | Sequential text prediction |
| NumPy | Numerical operations |
| Pandas | Dataset handling |
| Pickle | Saving and loading tokenizer and sequence settings |
| Streamlit | Interactive web application |

## 📁 Project Structure

```text
Next-Word-Prediction/
│
├── app.py
├── lstm_model (1).h5
├── tokenizer.pkl
├── max_len.pkl
├── requirements.txt
└── README.md
```

### File Description

- `app.py` — Main Streamlit application.
- `lstm_model (1).h5` — Trained LSTM model.
- `tokenizer.pkl` — Saved tokenizer used for text preprocessing.
- `max_len.pkl` — Saved maximum input sequence length.
- `requirements.txt` — Required Python libraries.
- `README.md` — Project documentation.

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/mehedihasanovi222/Next-Word-Prediction.git
```

### 2. Navigate to the Project Directory

```bash
cd Next-Word-Prediction
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Application

```bash
streamlit run app.py
```

The application will open in your browser.

## 💻 How to Use

### 1. Next Word Prediction

- Open the application.
- Select the **Next Word Prediction** tab.
- Enter a sentence or a few words.
- Click **Predict Next Word**.
- View the predicted next word.

Example input:

```text
I am learning
```

### 2. Sentence Generation

- Select the **Sentence Generation** tab.
- Enter a single starting word.
- Click **Generate Text**.
- The application generates a short sequence of text.

Example starting word:

```text
I
```

## 🌐 Deployment

The application is deployed using **Streamlit Community Cloud** and the source code is hosted on GitHub.

## 🎯 Learning Outcomes

Through this project, I gained practical experience in:

- Natural Language Processing (NLP).
- Text preprocessing and tokenization.
- Sequential data processing.
- Recurrent Neural Networks (RNN).
- Long Short-Term Memory (LSTM).
- Model saving and loading.
- Building interactive applications with Streamlit.
- Deploying a Deep Learning application.

## ⚠️ Limitations

- Prediction quality depends on the training dataset and learned language patterns.
- Generated text may not always be grammatically correct or contextually meaningful.
- The application uses repeated next-word prediction for sentence generation.

## 👨‍💻 Author

**Mehedi Hasan**

- GitHub: https://github.com/mehedihasanovi222

---

⭐ If you find this project interesting, feel free to explore the repository!
