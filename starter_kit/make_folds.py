#!/usr/bin/env python3
"""Write grouped, stratified k-fold splits for one DiCo-NLI track.

Rows sharing a pair_id (original/flipped, and the cross-language variants in
track 4) always land in the same fold, so no direction/translation of a
held-out pair leaks into training. Stratification is on the label.

Output, per fold i in <out_dir>/:
  fold{i}_train.csv      participant-style (labels visible)
  fold{i}_dev.csv        participant-style (labels visible)
  fold{i}_reference.csv  reference-style (has reverse_pair_id) for official scoring
"""
import argparse, os
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

p = argparse.ArgumentParser()
p.add_argument("--track", type=int, required=True)
p.add_argument("--k", type=int, default=5)
p.add_argument("--seed", type=int, default=42)
p.add_argument("--data_dir", default="../final_data")
p.add_argument("--pool_dev", action="store_true", help="Also pool the official dev split into the folds.")
p.add_argument("--out_dir", required=True)
a = p.parse_args()

splits = ["train"] + (["dev"] if a.pool_dev else [])
part = pd.concat([pd.read_csv(f"{a.data_dir}/{s}/dico_nli_{s}_track{a.track}_participant_labeled.csv") for s in splits], ignore_index=True)
ref = pd.concat([pd.read_csv(f"{a.data_dir}/{s}/dico_nli_{s}_track{a.track}_reference.csv") for s in splits], ignore_index=True)
ref = ref.set_index("instance_id")

os.makedirs(a.out_dir, exist_ok=True)
skf = StratifiedGroupKFold(n_splits=a.k, shuffle=True, random_state=a.seed)
for i, (tr, dv) in enumerate(skf.split(part, part["label"], groups=part["pair_id"])):
    assert not set(part.pair_id.iloc[tr]) & set(part.pair_id.iloc[dv])
    part.iloc[tr].to_csv(f"{a.out_dir}/fold{i}_train.csv", index=False)
    part.iloc[dv].to_csv(f"{a.out_dir}/fold{i}_dev.csv", index=False)
    ref.loc[part.instance_id.iloc[dv]].reset_index().to_csv(f"{a.out_dir}/fold{i}_reference.csv", index=False)
    print(f"track{a.track} fold{i}: train={len(tr)} dev={len(dv)}")
