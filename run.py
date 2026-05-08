from task.data import TRAIN, TEST
from task.reference import train as ref_train, predict as ref_predict
from task.pytorch_classifier import train_online, train_batch, predict

ref_weights              = ref_train(TRAIN)
online_model, online_vocab = train_online(TRAIN)
batch_model,  batch_vocab  = train_batch(TRAIN)

ref_correct    = 0
online_correct = 0
batch_correct  = 0

print(f"{'Email':<65} {'Label':>5}  {'Ref':>5}  {'Online':>6}  {'Batch':>5}")
print("-" * 95)

for email, label in TEST:
    ref_pred    = ref_predict(email, ref_weights)
    online_pred = predict(email, online_model, online_vocab)
    batch_pred  = predict(email, batch_model,  batch_vocab)

    ref_correct    += ref_pred    == label
    online_correct += online_pred == label
    batch_correct  += batch_pred  == label

    def mark(pred): return "OK  " if pred == label else "MISS"
    print(f"{email[:63]:<65} {label:>5}  {mark(ref_pred):>5}  {mark(online_pred):>6}  {mark(batch_pred):>5}")

n = len(TEST)
print("-" * 95)
print(f"{'TOTAL':<65} {'':>5}  {ref_correct}/{n}  {online_correct}/{n}      {batch_correct}/{n}")
print()
print("reference.py  — online SGD, manual gradient, zero-initialized weights")
print("train_online  — online SGD, autograd,        zero-initialized weights  (mirrors reference)")
print("train_batch   — batch SGD,  autograd,        zero-initialized weights  (typical PyTorch pattern)")
