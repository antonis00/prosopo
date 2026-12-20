# Experimental: deception-cue analysis

**This is not a lie detector, and nothing in this repository should be used as one.**

## Why this module is experimental

* There is no reliable facial signature of lying. Meta-analyses of human lie detection find
  accuracy around 54%, barely above chance (Bond & DePaulo, 2006), and reviews of automated
  approaches find no validated facial cue that generalises across people and situations
  (e.g. Denault et al., 2020, "The analysis of nonverbal communication: the dangers of
  pseudoscience in security and justice contexts").
* Public datasets are tiny (the Real-Life Trial dataset of Pérez-Rosas et al., 2015, has
  121 clips from about 56 speakers) and confounded: truthful and deceptive clips often differ in
  speaker, setting and recording conditions, so a model can score well by recognising *who*
  or *where* rather than *whether they lie*.
* Many published high accuracies come from splitting clips of the same person across train
  and test. Grouping folds by speaker typically drops results toward chance.
* Using such a system on real people (hiring, policing, border control, insurance) can cause
  serious harm. The EU AI Act prohibits emotion recognition in workplaces and schools (outside medical and
  safety uses) and lists polygraph-like tools in law enforcement, migration and border control as
  high-risk. Treat any deployment as legally sensitive.

## What this module does

It is an evaluation harness that lets you test the hypothesis honestly:

1. `features.py` runs the expression model over each video and summarises the per-frame
   expression probabilities and valence/arousal into a fixed-length vector (means, spreads,
   quantiles and frame-to-frame change).
2. `evaluate.py` fits a regularised logistic regression with **speaker-grouped** cross-validation
   and reports accuracy, ROC-AUC, a majority-class baseline, a 95% bootstrap interval and a
   permutation-test p-value against chance.

There is deliberately no API endpoint or real-time demo for deception.

## Usage

```bash
# clips.csv columns: path, label (1 = deceptive, 0 = truthful), subject
uv run python -m prosopo.experimental.deception.evaluate \
    --ckpt outputs/.../best.ckpt --clips clips.csv --out reports/deception \
    --acknowledge-limitations
```

Expect results close to chance. If you see high accuracy, look for leakage first.
