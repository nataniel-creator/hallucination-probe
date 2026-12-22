# Results

Model `Qwen/Qwen2.5-0.5B`, 3000 questions, 715 answered correctly (23.8%).

AUROC for separating correct from wrong answers on held-out folds. Layer, position and regularisation are selected inside each training fold.

| Signal | Mean | Worst fold | Best fold |
|---|---|---|---|
| Question and answer length | 0.638 | 0.599 | 0.656 |
| Token entropy and log-probability | 0.844 | 0.831 | 0.861 |
| Attention statistics | 0.823 | 0.811 | 0.830 |
| Hidden states | 0.839 | 0.819 | 0.866 |
| Hidden states and attention | 0.853 | 0.829 | 0.880 |
| Hidden states, attention and token entropy | 0.880 | 0.863 | 0.895 |
| Control: hidden states and attention, shuffled labels | 0.507 | 0.478 | 0.539 |

Single scores without a trained classifier:

| Score | AUROC |
|---|---|
| first_entropy | 0.803 |
| mean_entropy | 0.786 |
| max_entropy | 0.816 |
| mean_nll | 0.804 |
| max_nll | 0.844 |

Criterion: hidden states and attention beat token entropy by at least 0.05 AUROC in every fold. Smallest margin: -0.016, largest: +0.040. Result: not passed.

Exploratory, added after the first analysis: adding hidden states and attention to token entropy changes AUROC by +0.025 to +0.053 per fold.

![AUROC by layer](auroc_by_layer.png)
