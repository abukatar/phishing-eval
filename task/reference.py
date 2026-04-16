from __future__ import annotations


def extract_features(email: str) -> dict[str, int]:
    """Convert email text to a bag-of-words feature vector."""
    bagOfWords: dict[str, int] = {}
    for word in email.lower().split():
        word = word.strip('.,!?;:"\'/()[]—')
        if word:
            bagOfWords[word] = bagOfWords.get(word, 0) + 1
    return bagOfWords


def train(
    examples: list[tuple[str, int]],
    num_epochs: int = 30,
    eta: float = 0.1,
) -> dict[str, float]:
    """
    Train a linear classifier using stochastic gradient descent (SGD).

    examples  : list of (email_text, label); label is +1 (phishing) or -1 (legitimate)
    num_epochs: passes over the full training set
    eta       : learning rate(step size)

    Returns a weight vector: word -> weight.
    Positive weight = evidence of phishing; negative = evidence of legitimate.
    """
    weights: dict[str, float] = {}
    trainExamples = [(extract_features(email), label) for email, label in examples]
    for _ in range(num_epochs):
        for bagOfWords, label in trainExamples:
            score = sum(weights.get(w, 0.0) * v for w, v in bagOfWords.items()) #First pass, weights are all 0, so score = 0
            if label * score < 1: #the model isn't confident enough yet
                for w, v in bagOfWords.items():
                    weights[w] = weights.get(w, 0.0) + eta * label * v #if positive, the model leans toward phishing when it sees these words
    return weights


def predict(email: str, weights: dict[str, float]) -> int:
    """Return +1 (phishing) or -1 (legitimate)."""
    bagOfWords = extract_features(email)
    score = sum(weights.get(w, 0.0) * v for w, v in bagOfWords.items())
    return 1 if score >= 0 else -1
