import json
import os
import random
import re
from collections import Counter, defaultdict
from typing import Dict, List, Tuple


WORD_RE = re.compile(r"[A-Za-z0-9']+")


def tokenize(text: str) -> List[str]:
    """Simple whitespace + regex-based tokenizer."""
    return [m.group(0).lower() for m in WORD_RE.finditer(text)]


class NGramModel:
    """
    Simple n-gram language model with next-word prediction.

    - Uses counts of n-grams to estimate P(next_word | previous n-1 words)
    - Supports incremental updates (for custom user phrases).
    """

    def __init__(self, n: int = 3):
        if n < 2:
            raise ValueError("n must be at least 2 for an n-gram model.")
        self.n = n
        # context -> Counter(next_word)
        self.ngram_counts: Dict[Tuple[str, ...], Counter] = defaultdict(Counter)
        self.unigram_counts: Counter = Counter()
        self.total_unigrams: int = 0

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------
    def train_from_text(self, text: str) -> None:
        tokens = tokenize(text)
        self._update_counts(tokens)

    def train_from_sentences(self, sentences: List[str]) -> None:
        for s in sentences:
            tokens = tokenize(s)
            self._update_counts(tokens)

    def _update_counts(self, tokens: List[str]) -> None:
        if not tokens:
            return

        self.unigram_counts.update(tokens)
        self.total_unigrams += len(tokens)

        padded = ["<s>"] * (self.n - 1) + tokens + ["</s>"]
        for i in range(len(padded) - self.n + 1):
            context = tuple(padded[i : i + self.n - 1])
            next_word = padded[i + self.n - 1]
            self.ngram_counts[context][next_word] += 1

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------
    def predict_next(
        self, text: str, top_k: int = 5, temperature: float = 0.0
    ) -> List[Tuple[str, float]]:
        """
        Predict the next word given input text.

        Returns a list of (word, score) sorted by score descending.
        If temperature > 0, applies a softmax-like smoothing to diversify results.
        """
        tokens = tokenize(text)
        if not tokens:
            return self._most_common_unigrams(top_k)

        # Try longest context first, then back off
        for context_size in range(self.n - 1, 0, -1):
            if len(tokens) < context_size:
                continue
            context = tuple(tokens[-context_size:])
            # Left pad context if needed to length n-1
            if len(context) < self.n - 1:
                context = ("<s>",) * (self.n - 1 - len(context)) + context

            if context in self.ngram_counts:
                counter = self.ngram_counts[context]
                total = sum(counter.values())
                items = [(w, c / total) for w, c in counter.most_common()]
                return self._postprocess_predictions(items, top_k, temperature)

        # Fallback: most common words overall
        return self._most_common_unigrams(top_k)

    def _most_common_unigrams(self, top_k: int) -> List[Tuple[str, float]]:
        if not self.unigram_counts:
            return []
        total = self.total_unigrams or 1
        items = [
            (w, c / total)
            for w, c in self.unigram_counts.most_common(top_k)
            if w not in {"<s>", "</s>"}
        ]
        return items[:top_k]

    def _postprocess_predictions(
        self,
        items: List[Tuple[str, float]],
        top_k: int,
        temperature: float,
    ) -> List[Tuple[str, float]]:
        # Remove sentence-end tokens from suggestions
        filtered = [(w, p) for w, p in items if w not in {"</s>"}]
        if not filtered:
            return []

        if temperature <= 0:
            return filtered[:top_k]

        # Apply softmax with temperature for more diverse predictions
        import math

        probs = [p for _, p in filtered]
        scaled = [math.exp(math.log(p + 1e-9) / temperature) for p in probs]
        total = sum(scaled)
        norm = [s / total for s in scaled]

        # Sample without replacement according to norm
        words = [w for w, _ in filtered]
        sampled: List[Tuple[str, float]] = []
        idxs = list(range(len(words)))
        for _ in range(min(top_k, len(words))):
            r = random.random()
            cum = 0.0
            for i in idxs:
                cum += norm[i]
                if r <= cum:
                    sampled.append((words[i], norm[i]))
                    # Remove chosen index and renormalize
                    total_left = total - scaled[i]
                    if total_left <= 0:
                        break
                    total = total_left
                    del_idx = idxs.index(i)
                    idxs.pop(del_idx)
                    break
            if not idxs:
                break
        return sampled

    # ------------------------------------------------------------------
    # Persistence for user-added phrases
    # ------------------------------------------------------------------
    def export_state(self) -> Dict:
        """Export minimal state needed to restore counts."""
        return {
            "n": self.n,
            "ngram_counts": {
                " ".join(context): dict(counter) for context, counter in self.ngram_counts.items()
            },
            "unigram_counts": dict(self.unigram_counts),
            "total_unigrams": self.total_unigrams,
        }

    @classmethod
    def from_state(cls, state: Dict) -> "NGramModel":
        model = cls(n=state.get("n", 3))
        model.total_unigrams = state.get("total_unigrams", 0)
        model.unigram_counts = Counter(state.get("unigram_counts", {}))
        for ctx_str, counts in state.get("ngram_counts", {}).items():
            context = tuple(ctx_str.split(" "))
            model.ngram_counts[context] = Counter(counts)
        return model


def load_or_create_model(
    base_corpus_path: str, custom_phrases_path: str, n: int = 3
) -> NGramModel:
    """
    Helper to build a model from a base corpus plus optional custom phrases file.
    """
    model = NGramModel(n=n)

    # Base corpus
    if os.path.exists(base_corpus_path):
        with open(base_corpus_path, "r", encoding="utf-8") as f:
            corpus_text = f.read()
        model.train_from_text(corpus_text)

    # Custom phrases
    if os.path.exists(custom_phrases_path):
        try:
            with open(custom_phrases_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            custom_sentences = data.get("custom_sentences", [])
            model.train_from_sentences(custom_sentences)
        except json.JSONDecodeError:
            # Ignore corrupt custom file; user can recreate later
            pass

    return model


def append_custom_phrase(custom_phrases_path: str, phrase: str) -> None:
    """
    Append a custom phrase to the JSON file, creating it if needed.
    """
    data = {"custom_sentences": []}
    if os.path.exists(custom_phrases_path):
        try:
            with open(custom_phrases_path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except json.JSONDecodeError:
            data = {"custom_sentences": []}

    data.setdefault("custom_sentences", []).append(phrase)

    os.makedirs(os.path.dirname(custom_phrases_path), exist_ok=True)
    with open(custom_phrases_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


