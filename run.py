from task.data import TRAIN, TEST
from task.reference import train as ref_train, predict as ref_predict
from task.pytorch_classifier import train_sgd, train_gradient_descent, predict

ref_weights = ref_train(TRAIN)
sgd_model, sgd_vocab = train_sgd(TRAIN)
gd_model, gd_vocab = train_gradient_descent(TRAIN)

ref_correct = 0
sgd_correct = 0
gd_correct = 0

print(f"{'Email':<65} {'Label':>5}  {'Ref':>5}  {'SGD':>5}  {'Gradient descent':>16}")
print("-" * 102)

for email, label in TEST:
    ref_pred = ref_predict(email, ref_weights)
    sgd_pred = predict(email, sgd_model, sgd_vocab)
    gd_pred = predict(email, gd_model, gd_vocab)

    ref_correct += ref_pred == label
    sgd_correct += sgd_pred == label
    gd_correct += gd_pred == label

    def mark(pred): return "OK  " if pred == label else "MISS"
    print(f"{email[:63]:<65} {label:>5}  {mark(ref_pred):>5}  {mark(sgd_pred):>5}  {mark(gd_pred):>16}")

n = len(TEST)
print("-" * 102)
print(f"{'TOTAL':<65} {'':>5}  {f'{ref_correct}/{n}':>5}  {f'{sgd_correct}/{n}':>5}  {f'{gd_correct}/{n}':>16}")
print()
print("reference.py            — SGD,              manual gradient, zero-initialized weights")
print("train_sgd               — SGD,              autograd,        zero-initialized weights  (mirrors reference)")
print("train_gradient_descent  — Gradient descent, autograd,        zero-initialized weights")
