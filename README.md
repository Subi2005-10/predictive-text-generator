## Predictive Text Generator (N-gram / Markov Model)
https://predictive-text-generator-dikf7zyfg9exzegiwg6of2.streamlit.app/

This is a simple **predictive text generator** implemented in Python. It suggests
the next word based on previously typed words using an n-gram / Markov-style model.

### Features
- **Word Prediction**: Suggests likely next words for a given input text.
- **Context Awareness**: Uses the last few words (configurable n-gram size) for predictions.
- **Customizable Dictionary**: Users can add their own frequent phrases/words at runtime.
- **Simple Machine Learning**: Uses an n-gram frequency model (a Markov chain over word sequences).

### How it works
- The model is trained on a small built-in sample corpus (`data/corpus.txt`).
- Each sequence of `n-1` words maps to a probability distribution over the next word.
- During prediction, the model:
  - Looks at the last `n-1` words of the user input.
  - Returns the top `k` most probable next words.
  - Falls back to shorter contexts and most-common words if necessary.

### Running the app

1. Make sure you have **Python 3.8+** installed.
2. From this folder, run:

```bash
python app.py
```

3. In the interactive prompt:
   - Type part of a sentence and press Enter to see predictions.
   - Enter `!add` to add a custom sentence to the model.
   - Enter `!save` to save the current custom dictionary.
   - Enter `!quit` to exit.

### Files
- `app.py` – Command-line interface and high-level flow
- `predictive/model.py` – N-gram model implementation
- `data/corpus.txt` – Sample training corpus
- `data/custom_phrases.json` – (Created at runtime) Stores user-added sentences



