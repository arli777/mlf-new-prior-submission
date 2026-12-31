"""Predict a test set from saved weights only: no training, no fitting (rule 5: the entry is re-run on a new test set).

The entry folder (written by stack_predict.py --save-stack) holds entry.json (which networks, temperature, P(l)) and the
fitted LightGBM models.  Steps, the same as when the submission was made:
  1. every network -> g(x) for every image; the members' mean is the ensemble;
  2. Bayes layer: location posterior from the batch's own images, prediction = argmax of the mixture over locations,
     confidence = minus the expected regret (https://en.wikipedia.org/wiki/Bayes_classifier);
  3. batches with m >= hybrid_m: the same prediction, confidence = the stack's probability that it equals pred_ref.
Every batch is predicted from its own images; nothing is computed over the test set.

Usage: python src/predict.py results/ENTRY [--images F.npy --batches F.csv] [--out submission.csv]
  castor has no LightGBM, so the two halves can run apart:
  --stage logits  only step 1 (GPU), writes --logits F.npz;   --stage decide  steps 2-3 from that file (CPU)
"""
import argparse
import json
import os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # current/
os.chdir(HERE)
ap = argparse.ArgumentParser()
ap.add_argument("entry", help="results/<name> with entry.json")
ap.add_argument("--images", default="../data/test_images.npy")
ap.add_argument("--batches", default="../data/test_batches.csv")
ap.add_argument("--out", default="")
ap.add_argument("--logits", default="", help="file for the networks' outputs (default: <entry>/predict_logits.npz)")
ap.add_argument("--stage", choices=["all", "logits", "decide"], default="all")
args = ap.parse_args()
E = json.load(open(f"{args.entry}/entry.json"))
logits_file = args.logits or f"{args.entry}/predict_logits.npz"
out_file = args.out or f"{args.entry}/predict_submission.csv"


def softmax_loc(g):
    """p(y | x, l) for every location (n, 9, 8) and the log evidence log sum_y exp(g_y) pi_l(y) (n, 9)."""
    from scipy.special import logsumexp
    a = g[:, None, :] + log_pi[None]
    z = logsumexp(a, axis=2)
    return np.exp(a - z[..., None]), z


if args.stage in ("all", "logits"):
    from saved_nets import network_logits
    images = np.load(args.images)
    res = {r: network_logits(r, images) for r in dict.fromkeys(E["members"] + E["extra_runs"])}
    np.savez(logits_file, **{r.replace("/", "|"): v for r, v in res.items()})
    print("wrote", logits_file, flush=True)
if args.stage in ("all", "decide"):
    import lightgbm as lgb
    from scipy.special import logsumexp
    Z = np.load(logits_file)
    log_pi = np.log(np.load("runs/location_priors.npy"))
    P, T = np.array(E["P_location"]), E["temperature"]
    rows = pd.read_csv(args.batches)
    g = [Z[r.replace("/", "|")] for r in E["members"]]
    g = (sum(w * x for w, x in zip(E["weights"], g)) if "weights" in E else np.mean(g, axis=0)) / T

    # Bayes layer
    p_yl, z = softmax_loc(g)
    b = pd.factorize(rows.id_test)[0]
    L = np.zeros((b.max() + 1, 9))
    np.add.at(L, b, z)
    post = L + np.log(P)
    post = np.exp(post - logsumexp(post, axis=1, keepdims=True))[b]
    q = np.einsum("nl,nly->ny", post, p_yl)
    n = np.arange(len(g))
    pred = q.argmax(1)
    exp_reg = (post * (p_yl.max(2) - p_yl[n, :, pred])).sum(1)
    conf = -exp_reg

    # large batches: the stack's probability of agreeing with the reference
    big = rows.m.values >= E["hybrid_m"]
    ent_l = -(post * np.log(post + 1e-12)).sum(1)
    X = [q, post, p_yl.reshape(len(g), -1), np.log(rows.m.values)[:, None], exp_reg[:, None], ent_l[:, None]]
    for r in E["extra_runs"]:
        X.append(softmax_loc(Z[r.replace("/", "|")] / T)[0].reshape(len(g), -1))
    X = np.hstack(X)[big]
    pr = np.mean([lgb.Booster(model_file=f"{args.entry}/{f}").predict(X) for f in E["stack_models"]], axis=0)
    conf[big] = np.where(pr.argmax(1) == pred[big], pr.max(1), 0.0)
    pd.DataFrame({"row_id": rows.row_id, "pred": pred, "confidence": conf}).sort_values("row_id").to_csv(out_file, index=False)
    print("wrote", out_file)
