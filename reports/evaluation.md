# OptiGuard evaluation report

## Task: dr
- Accuracy: 0.8451
- ROC-AUC (positive class): 0.7664
- Referable sensitivity (label>=1): 0.3333

```json
{
  "accuracy": 0.8450704225352113,
  "confusion_matrix": [
    [
      227,
      18
    ],
    [
      26,
      13
    ]
  ],
  "classification_report": {
    "0": {
      "precision": 0.8972332015810277,
      "recall": 0.926530612244898,
      "f1-score": 0.9116465863453815,
      "support": 245.0
    },
    "1": {
      "precision": 0.41935483870967744,
      "recall": 0.3333333333333333,
      "f1-score": 0.37142857142857144,
      "support": 39.0
    },
    "accuracy": 0.8450704225352113,
    "macro avg": {
      "precision": 0.6582940201453525,
      "recall": 0.6299319727891156,
      "f1-score": 0.6415375788869765,
      "support": 284.0
    },
    "weighted avg": {
      "precision": 0.831609060200807,
      "recall": 0.8450704225352113,
      "f1-score": 0.8374617180997632,
      "support": 284.0
    }
  },
  "auc": 0.7664050235478808,
  "sensitivity_referable": 0.3333333333333333
}
```

## Task: glaucoma
- Accuracy: 0.9366
- ROC-AUC (positive class): 0.7646
- Referable sensitivity (label>=1): 0.0000

```json
{
  "accuracy": 0.9366197183098591,
  "confusion_matrix": [
    [
      266,
      0
    ],
    [
      18,
      0
    ]
  ],
  "classification_report": {
    "0": {
      "precision": 0.9366197183098591,
      "recall": 1.0,
      "f1-score": 0.9672727272727273,
      "support": 266.0
    },
    "1": {
      "precision": 0.0,
      "recall": 0.0,
      "f1-score": 0.0,
      "support": 18.0
    },
    "accuracy": 0.9366197183098591,
    "macro avg": {
      "precision": 0.46830985915492956,
      "recall": 0.5,
      "f1-score": 0.48363636363636364,
      "support": 284.0
    },
    "weighted avg": {
      "precision": 0.8772564967268399,
      "recall": 0.9366197183098591,
      "f1-score": 0.9059667093469911,
      "support": 284.0
    }
  },
  "auc": 0.7646198830409356,
  "sensitivity_referable": 0.0
}
```

## Task: cataract
- Accuracy: 0.9155
- ROC-AUC (positive class): 0.9736
- Referable sensitivity (label>=1): 1.0000

```json
{
  "accuracy": 0.9154929577464789,
  "confusion_matrix": [
    [
      241,
      24
    ],
    [
      0,
      19
    ]
  ],
  "classification_report": {
    "0": {
      "precision": 1.0,
      "recall": 0.909433962264151,
      "f1-score": 0.9525691699604744,
      "support": 265.0
    },
    "1": {
      "precision": 0.4418604651162791,
      "recall": 1.0,
      "f1-score": 0.6129032258064516,
      "support": 19.0
    },
    "accuracy": 0.9154929577464789,
    "macro avg": {
      "precision": 0.7209302325581395,
      "recall": 0.9547169811320755,
      "f1-score": 0.782736197883463,
      "support": 284.0
    },
    "weighted avg": {
      "precision": 0.9626596790042582,
      "recall": 0.9154929577464789,
      "f1-score": 0.929845039893832,
      "support": 284.0
    }
  },
  "auc": 0.9735849056603774,
  "sensitivity_referable": 1.0
}
```
