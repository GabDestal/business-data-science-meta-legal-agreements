# Scope classifier: what fixed the accuracy

All runs use the same rebuilt dataset (280 train / 60 val / 60 test) and the 50-item challenge
set. Produced with `python -m src.classifier.train_minilm_classifier` and the flags shown.
CPU, about 2 minutes per run.

| Base model | Recipe | Seed | Test acc | Test macro-F1 | Challenge acc | Challenge macro-F1 |
|---|---|---|---|---|---|---|
| microsoft/MiniLM-L12-H384-uncased | old: lr 3e-5, 6 epochs, no warmup | 42 | 0.600 | 0.518 | 0.560 | 0.501 |
| microsoft/MiniLM-L12-H384-uncased | new: lr 1e-4, 20 epochs, 10% warmup | 42 | 0.900 | 0.896 | 0.820 | 0.814 |
| sentence-transformers/all-MiniLM-L6-v2 | new | 42 | 0.950 | 0.950 | 0.900 | 0.897 |
| sentence-transformers/all-MiniLM-L6-v2 | new | 1 | 0.917 | 0.916 | 0.920 | 0.920 |
| sentence-transformers/all-MiniLM-L6-v2 | new | 2 | 0.933 | 0.928 | 0.880 | 0.877 |
| **all-MiniLM-L6-v2, mean ± sd over 3 seeds** | new | | **0.933 ± 0.017** | **0.931 ± 0.017** | **0.900 ± 0.020** | **0.898 ± 0.022** |

Reading:
1. **Training recipe**: the old settings (about 108 optimizer steps at lr 3e-5) left the raw
   MiniLM checkpoint underfit. This was the largest single cause of the low accuracy
   (+30 points on test).
2. **Base model**: starting from a MiniLM already trained for sentence similarity adds about
   +3 to +5 points on test and +8 on the challenge set.
3. **Data**: the old dataset had 16 distinct questions per class, padded with "(variant N)"
   copies, and every test question was also in train. Its test score could not measure
   generalisation. With 60 test items, one error moves accuracy by 1.7 points, so quote the
   3-seed mean, not the best seed.
