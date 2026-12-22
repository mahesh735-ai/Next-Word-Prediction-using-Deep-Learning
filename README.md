# Next-Word-Prediction-using-Deep-Learning
🧠 Deep learning app that predicts the next word using RNN, LSTM &amp; GRU | ⚙️ TensorFlow + Keras | Deployed with Streamlit💻

# 🧠 Next Word Prediction using Deep Learning

A deep learning project that predicts the next word of a sentence, similar to a mobile keyboard. It compares **RNN, LSTM and GRU** models trained on a dataset of quotes.

## ✨ Features
- 🔤 Text cleaning and tokenization
- 🔁 Comparison of RNN, LSTM and GRU
- 🛑 Early stopping and dropout to reduce overfitting
- 📊 Top-5 accuracy and baseline comparison
- ⚡ Interactive Streamlit app

## ⚙️ Workflow
1. Load and clean the quotes
2. Split into train, validation and test sets (80/10/10), before making sequences, to avoid data leakage
3. Tokenize, create input-target pairs and pad to the last 30 words
4. Train RNN, LSTM and GRU
5. Select the best model using validation loss
6. Predict the next word and generate text

## 🏗️ Model Architecture
`Embedding (100) → RNN / LSTM / GRU (128) → Dropout (0.3) → Dense (softmax)`

## 🛠️ Tech Stack
`Python` `TensorFlow` `Keras` `NumPy` `Pandas` `scikit-learn` `Matplotlib` `Streamlit`

## 📁 Project Files
| File | Purpose |
|---|---|
| `next_word_prediction.ipynb` | Training notebook |
| `app.py` | Streamlit app |
| `model.keras` | Best trained model |
| `vocab.json` | Word-to-number mapping |
| `requirements.txt` | Dependencies |

## 🚀 Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## ⚠️ Limitations
The dataset is small and contains only quotes, so long generated sentences may lose meaning.

## 🔮 Future Work
- Use pre-trained word embeddings
- Compare with a Transformer model
