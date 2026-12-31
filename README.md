# Know what you don't know under a new prior: how to reproduce the submissions

This folder holds the code and the trained weights of my two final submissions, **X12S** (public score 0.03608) and **X13S** (0.03662), for the Kaggle
competition `know-what-you-dont-know-under-a-new-prior`. The steps below predict the test set again from the saved weights. Nothing is trained or fitted.
The method is described in the report, which is submitted separately.

**Download:** the trained weights (`model.pt`) are too large for the repository. The complete package (this code with the weights) is the zip under
[Releases](https://github.com/arli777/mlf-new-prior-submission/releases/tag/v1). Unpack it and follow the steps below in the folder `challenge_new_prior/`. The report is
[`report-reduced.pdf`](report-reduced.pdf).

## 1. Install

Python 3.11 or newer. A GPU with CUDA is recommended; without one, the same commands run on the CPU, only much slower.

```bash
pip install -r requirements.txt
```

## 2. Add the test data

Copy these two files of the competition into `data/` (they are not included, because the data may not be redistributed):

- `data/test_images.npy`
- `data/test_batches.csv`

## 3. Predict

About 15 minutes per submission on a P100 GPU.

```bash
cd current
python src/predict.py results/X12S_conf --images ../data/test_images.npy --batches ../data/test_batches.csv --out submission_X12S.csv
python src/predict.py results/X13S_conf --images ../data/test_images.npy --batches ../data/test_batches.csv --out submission_X13S.csv
```

The results are `current/submission_X12S.csv` and `current/submission_X13S.csv`, with the columns `row_id`, `pred` and `confidence`.

**Another test set:** give its two files instead. The images are a `uint8` array of shape (N, 28, 28). The csv has one row per image, in the same order, with the
columns `row_id`, `id_test` (the batch) and `m` (the batch size).

## 4. Compare with what I submitted

The submitted files are `results/X12S_conf/submission.csv` and `results/X13S_conf/submission.csv`. Still in `current/`:

```bash
python -c "
import pandas as pd
for x in ('X12S', 'X13S'):
    new, old = (pd.read_csv(f).set_index('row_id').pred for f in (f'submission_{x}.csv', f'results/{x}_conf/submission.csv'))
    print(x, (new != old.reindex(new.index)).sum(), 'of', len(new), 'predictions differ')"
```

Expect a handful of differences. My own second run on a P100 gave 11 (X12S) and 9 (X13S) of 126,000, which is rounding on the GPU.

## What is in the folder

| path | content |
|---|---|
| `current/src/predict.py` | the whole prediction: networks, weighted average, location step, confidence |
| `current/src/saved_nets.py`, `nets.py` | load the saved networks; their architectures |
| `current/runs/*/model.pt` | the trained weights: 27 files, some with several networks (34 networks for X12S, 50 for X13S, and one more for the confidence) |
| `current/runs/*/args.json` | the settings of each network; `predict.py` reads the architecture from them |
| `current/runs/location_priors.npy` | the class frequencies of the 9 locations |
| `current/results/X12S_conf/`, `X13S_conf/` | `entry.json` (networks, their weights in the average, temperature, location prior), the LightGBM models, the submitted `submission.csv` |
| `data/` | empty, for the two test files |
