from __future__ import annotations


def extract_features(email: str) -> dict[str, int]:
    """
    Convert email text to a bag-of-words feature vector.

    See prompt.md for the full specification.
    """
    raise NotImplementedError


def train(
    examples: list[tuple[str, int]],
    num_epochs: int = 30,
    eta: float = 0.1,
) -> dict[str, float]:
    """
    Train a linear classifier using stochastic gradient descent (SGD).

    examples  : list of (email_text, label); label is +1 (phishing) or -1 (legitimate)
    num_epochs: passes over the full training set
    eta       : learning rate

    Returns a weight vector: word -> weight.

    See prompt.md for the full specification.
    """
    raise NotImplementedError


def predict(email: str, weights: dict[str, float]) -> int:
    """
    Return +1 (phishing) or -1 (legitimate).

    See prompt.md for the full specification.
    """
    raise NotImplementedError
