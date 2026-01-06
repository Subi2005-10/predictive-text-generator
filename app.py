import os

from predictive.model import (
    append_custom_phrase,
    load_or_create_model,
)


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CORPUS_PATH = os.path.join(BASE_DIR, "data", "corpus.txt")
CUSTOM_PATH = os.path.join(BASE_DIR, "data", "custom_phrases.json")


def main() -> None:
    print("=== Predictive Text Generator (N-gram Model) ===")
    print("Type a partial sentence and press Enter to get suggestions.")
    print("Commands: !add (add custom sentence), !quit (exit)\n")

    model = load_or_create_model(CORPUS_PATH, CUSTOM_PATH, n=3)

    while True:
        user_input = input("You: ").strip()
        if not user_input:
            continue

        if user_input.lower() in {"!quit", "!exit"}:
            print("Goodbye!")
            break

        if user_input.lower() == "!add":
            phrase = input("Enter a sentence to add to the custom dictionary: ").strip()
            if phrase:
                append_custom_phrase(CUSTOM_PATH, phrase)
                # Update the in-memory model as well
                model.train_from_sentences([phrase])
                print("Custom sentence added and model updated.\n")
            else:
                print("Empty sentence, nothing added.\n")
            continue

        # Predict next words
        predictions = model.predict_next(user_input, top_k=5)
        if not predictions:
            print("No suggestions available yet. Try adding more custom text with !add.\n")
            continue

        print("Suggestions:")
        for i, (word, score) in enumerate(predictions, start=1):
            print(f"  {i}. {word}  (score={score:.3f})")
        print()


if __name__ == "__main__":
    main()


