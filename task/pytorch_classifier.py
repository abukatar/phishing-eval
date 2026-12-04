"""
PyTorch reimplementation of the phishing email classifier.

Same problem and data as reference.py, but using:
  - nn.Linear instead of a weight dict
  - autograd + SGD optimizer instead of manual gradient updates
  - hinge loss via torch.clamp instead of the manual margin check

Two training modes are provided to illustrate the difference between
SGD and gradient descent — see train_sgd() and train_gradient_descent() below.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from task.reference import extract_features


def build_vocab(examples: list[tuple[str, int]]) -> dict[str, int]:
    """Assign a fixed index to every word seen in the training set."""
    words = set()
    for email, _ in examples:
        words.update(extract_features(email).keys())
    return {word: i for i, word in enumerate(sorted(words))}


def email_to_tensor(email: str, vocab: dict[str, int]) -> torch.Tensor:
    """Convert an email to a bag-of-words vector of length len(vocab)."""
    vec = torch.zeros(len(vocab))
    for word, count in extract_features(email).items():
        if word in vocab:
            vec[vocab[word]] = count
    return vec


class PhishingClassifier(nn.Module):
    def __init__(self, vocab_size: int) -> None:
        super().__init__()
        # One weight per vocabulary word — equivalent to the weights dict in reference.py.
        # bias=False keeps it equivalent: score = dot(weights, features)
        self.linear = nn.Linear(vocab_size, 1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x).squeeze(-1)


def train_sgd(
    examples: list[tuple[str, int]],
    num_epochs: int = 30,
    eta: float = 0.1,
) -> tuple[PhishingClassifier, dict[str, int]]:
    """
    SGD: update weights after every individual example.

    This mirrors reference.py exactly — same update rule, same order.
    The manual implementation does:
        if label * score < 1:
            weights[w] += eta * label * v
    Here, autograd computes the same gradient automatically from hinge loss.

    Pros: faster convergence on small datasets; each update is immediately
    reflected in the next example's score.
    Cons: noisy updates; does not vectorize well for large datasets.
    """
    vocab = build_vocab(examples)
    torch.manual_seed(0)
    model = PhishingClassifier(len(vocab))
    # Zero-initialize weights to match reference.py starting point
    nn.init.zeros_(model.linear.weight)
    optimizer = torch.optim.SGD(model.parameters(), lr=eta)

    X = torch.stack([email_to_tensor(email, vocab) for email, _ in examples])
    y = torch.tensor([label for _, label in examples], dtype=torch.float)

    for _ in range(num_epochs):
        for i in range(len(X)):
            optimizer.zero_grad()
            score = model(X[i].unsqueeze(0))
            # Per-example hinge loss — no mean(), so gradient magnitude matches reference
            loss = torch.clamp(1 - y[i] * score, min=0)
            loss.backward()
            optimizer.step()

    return model, vocab


def train_gradient_descent(
    examples: list[tuple[str, int]],
    num_epochs: int = 30,
    eta: float = 0.1,
) -> tuple[PhishingClassifier, dict[str, int]]:
    """
    Gradient descent: average loss over all examples, then update once per epoch.

    More typical of how PyTorch is used in practice. The .mean() over the
    batch divides gradients by n, which effectively scales the learning rate
    down by the batch size compared to SGD. On small datasets this
    can slow convergence; on large datasets it produces smoother updates.

    Pros: stable gradients; vectorized — one forward pass per epoch.
    Cons: slower convergence per epoch on small datasets; one update per epoch
    means the model sees all 30 epochs before adjusting.
    """
    vocab = build_vocab(examples)
    torch.manual_seed(0)
    model = PhishingClassifier(len(vocab))
    nn.init.zeros_(model.linear.weight)
    optimizer = torch.optim.SGD(model.parameters(), lr=eta)

    X = torch.stack([email_to_tensor(email, vocab) for email, _ in examples])
    y = torch.tensor([label for _, label in examples], dtype=torch.float)

    for _ in range(num_epochs):
        optimizer.zero_grad()
        scores = model(X)
        # Batch hinge loss — .mean() normalizes by batch size
        loss = torch.clamp(1 - y * scores, min=0).mean()
        loss.backward()
        optimizer.step()

    return model, vocab


def predict(email: str, model: PhishingClassifier, vocab: dict[str, int]) -> int:
    """Return +1 (phishing) or -1 (legitimate)."""
    with torch.no_grad():
        x = email_to_tensor(email, vocab).unsqueeze(0)
        score = model(x).item()
    return 1 if score >= 0 else -1
