# Evaluation on unseen test subjects

7 subjects, 8627 windows. Final model: adaptive.

| Metric | Target (Table 3.2) | Result | Met? |
| --- | --- | --- | --- |
| accuracy | 90% | 74.9% | No |
| precision | 85% | 90.3% | Yes |
| recall | 90% | 55.9% | No |
| f1 | 87% | 69.1% | No |

| Variant | Accuracy | Precision | Recall | F1 | False alarm rate | Missed detection rate |
| --- | --- | --- | --- | --- | --- | --- |
| adaptive_plus_eye | 80.9% | 89.2% | 70.3% | 78.7% | 8.5% | 29.7% |
| adaptive | 74.9% | 90.3% | 55.9% | 69.1% | 6.0% | 44.1% |
| fixed | 61.5% | 57.8% | 86.0% | 69.1% | 63.0% | 14.0% |
| rule: adaptive_threshold | 79.6% | 86.3% | 70.5% | 77.6% | 11.2% | 29.5% |
| rule: fixed_threshold | 51.1% | 52.4% | 25.1% | 34.0% | 22.9% | 74.9% |
