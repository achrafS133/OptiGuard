# OptiGuard evaluation report

## Task: dr
- Accuracy: 0.7887
- ROC-AUC (positive class): 0.7474
- Referable sensitivity (label>=1): 0.4615

```json
{
  "accuracy": 0.7887323943661971,
  "confusion_matrix": [
    [
      206,
      39
    ],
    [
      21,
      18
    ]
  ],
  "classification_report": {
    "0": {
      "precision": 0.9074889867841409,
      "recall": 0.8408163265306122,
      "f1-score": 0.8728813559322034,
      "support": 245.0
    },
    "1": {
      "precision": 0.3157894736842105,
      "recall": 0.46153846153846156,
      "f1-score": 0.375,
      "support": 39.0
    },
    "accuracy": 0.7887323943661971,
    "macro avg": {
      "precision": 0.6116392302341758,
      "recall": 0.6511773940345369,
      "f1-score": 0.6239406779661016,
      "support": 284.0
    },
    "weighted avg": {
      "precision": 0.82623447618239,
      "recall": 0.7887323943661971,
      "f1-score": 0.8045103246598234,
      "support": 284.0
    }
  },
  "auc": 0.7473574045002618,
  "sensitivity_referable": 0.46153846153846156
}
```

## Task: glaucoma
- Accuracy: 0.9366
- ROC-AUC (positive class): 0.7567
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
  "auc": 0.7566833751044277,
  "sensitivity_referable": 0.0
}
```

## Task: cataract
- Accuracy: 0.9401
- ROC-AUC (positive class): 0.9764
- Referable sensitivity (label>=1): 0.9474

```json
{
  "accuracy": 0.9401408450704225,
  "confusion_matrix": [
    [
      249,
      16
    ],
    [
      1,
      18
    ]
  ],
  "classification_report": {
    "0": {
      "precision": 0.996,
      "recall": 0.939622641509434,
      "f1-score": 0.9669902912621359,
      "support": 265.0
    },
    "1": {
      "precision": 0.5294117647058824,
      "recall": 0.9473684210526315,
      "f1-score": 0.6792452830188679,
      "support": 19.0
    },
    "accuracy": 0.9401408450704225,
    "macro avg": {
      "precision": 0.7627058823529411,
      "recall": 0.9434955312810327,
      "f1-score": 0.8231177871405019,
      "support": 284.0
    },
    "weighted avg": {
      "precision": 0.964784589892295,
      "recall": 0.9401408450704225,
      "f1-score": 0.9477397449360018,
      "support": 284.0
    }
  },
  "auc": 0.9763654419066534,
  "sensitivity_referable": 0.9473684210526315
}
```
