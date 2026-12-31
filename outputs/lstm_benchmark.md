# LSTM forecasting on UTA-RLDD benchmark sessions

History 5 min, horizon 5 min. Subjects: {'train': 34, 'val': 7, 'test': 7}. Epochs run: 8.

| Test result | LSTM | Persistence baseline |
| --- | --- | --- |
| AUC, all sequences (1830) | 0.680 | 0.604 |
| AUC, early warning only (963) | 0.545 | 0.469 |
| MAE | 0.437 | |

Target AUC: 0.85. Positive share in test: 47.4%.

| Test subject | LSTM AUC | LSTM MAE |
| --- | --- | --- |
| UTA-RLDD/23 | 0.369 | 0.521 |
| UTA-RLDD/26 | 0.650 | 0.456 |
| UTA-RLDD/27 | 0.621 | 0.486 |
| UTA-RLDD/34 | 0.518 | 0.473 |
| UTA-RLDD/35 | 0.874 | 0.336 |
| UTA-RLDD/37 | 0.842 | 0.382 |
| UTA-RLDD/45 | 0.867 | 0.409 |
