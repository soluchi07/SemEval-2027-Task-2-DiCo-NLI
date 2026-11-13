import json, glob, re, collections
import numpy as np

runs = collections.defaultdict(list)
for d in glob.glob("results/*/predictions_dev_*_official_scores"):
    name = d.split("/")[1]                     # e.g. mmBERT-base_t2_s42
    m = re.match(r"(.+_t\d)_s\d+", name)
    key = m.group(1)
    runs[(key, name)].append((d, json.load(open(f"{d}/scores.json"))))

final = collections.defaultdict(list)
for (key, name), items in runs.items():
    d, s = sorted(items)[-1]                   # latest timestamp = last epoch
    final[key].append([s["weighted_f1"], s["soft_cons"], s["hard_cons"]])

print(f"{'config':26s} n  Weighted F1      SoftCons        HardCons")
for key, v in sorted(final.items()):
    a = np.array(v)
    mu, sd = a.mean(0), a.std(0)
    print(f"{key:26s} {len(a)}  " + "   ".join(f"{m:.3f}±{s:.3f}" for m, s in zip(mu, sd)))