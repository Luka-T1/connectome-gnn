"""Train GraphSAGE and a degree baseline on one split of the real connectome (~5 s on CPU)."""

import numpy as np

from connectome_gnn.data import CLASSES, load_connectome
from connectome_gnn.tasks import node_oof_predictions

cx = load_connectome()  # run `python scripts/download_data.py` first, or pass tests/fixtures
print(cx.summary())

probs = node_oof_predictions(cx, kind="sage", folds=5, seed=0)
pred = probs.argmax(1)
print(f"out-of-fold GraphSAGE accuracy: {(pred == cx.labels).mean():.3f}")

wrong = np.where(pred != cx.labels)[0][:8]
for i in wrong:
    print(f"  {cx.names[i]:6s} true={CLASSES[cx.labels[i]]:8s} predicted={CLASSES[pred[i]]}")
