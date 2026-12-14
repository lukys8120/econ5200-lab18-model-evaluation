# Model Evaluation: A Metric That Chose Itself

**ECON 5200 · Causal Machine Learning & Applied Analytics · Lab 18**

## Objective

I tested whether a claim that one model "beats the baseline" survives once the choice of metric, the size of the test set and the pairing of the models are taken into account.

## Methodology

- Simulated 10,000 rows with eight features and a known outcome model (17.8% of outcomes are 1s) that includes one region a linear model cannot represent. I fitted a logistic regression, a random forest and a gradient-boosted model on 70% of them.
- Scored all three models four ways on the same 3,000 test rows: accuracy at 0.5, ROC AUC, average precision, and minimum expected cost when a missed 1 costs 10 times a false alarm.
- Put a 95% bootstrap interval on every score, and measured how the interval on the forest's ROC AUC narrows as the test set grows from 750 to 3,000 rows.
- Used decision curve analysis, where the threshold 1/11 stands for the 10 : 1 cost ratio, to compare each model's net benefit with treating everyone and treating no one.
- Wrote my own paired bootstrap, `paired_gap`, which scores both models on the same resampled rows and puts an interval on the gap between them.
- Shipped a `evaluation.py` module in which every comparison of two models comes with that paired interval.

## Key Findings

**Three different models came out best.** Boosting won on accuracy (0.8923) and average precision (0.7189), the forest won on ROC AUC (0.8981), and logistic regression had the lowest expected cost (0.4347). A team that picks its metric after seeing the results can report whichever winner it likes.

**The margins were smaller than the noise.** The forest's ROC AUC interval ran from 0.8837 to 0.9121, nearly three times wider than its 0.0079 lead over boosting. The width shrank by about √2 when the test set doubled. Separate intervals that wide would need about 39,000 test rows to settle that lead.

**A threshold is a cost ratio.** At 1/11, logistic regression had a net benefit of 0.1339 against 0.0954 for treating everyone. It was also the cheapest model at that fixed threshold, even though it came last on all three ranking metrics.

**Pairing settles what separate intervals cannot.** The forest's ROC AUC lead over boosting was 0.0078, with a paired interval of 0.0020 to 0.0135, which excludes zero. Boosting's accuracy and average precision wins, and logistic regression's lower cost, all had paired intervals that include zero. The paired interval is much narrower because a resample full of hard rows lowers both models' scores at once, and that shared luck cancels in the gap.

## Repository Contents

| File | Description |
|---|---|
| `lab-ch18-diagnostic.ipynb` | Full lab notebook with rendered output |
| `src/evaluation.py` | Bootstrap intervals, net benefit, and `paired_gap` and `gap_report`, which give every comparison of two models a paired interval on the gap |

## Data

- All data are simulated with a fixed seed (`RANDOM_STATE = 42` for the data, the split, the models and every bootstrap).
