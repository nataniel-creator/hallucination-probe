# hallucination-probe

Can the wrong answers of a small language model be predicted from its internal state better
than from token entropy? This repository runs that one experiment end to end and reports the
result, including the criterion that was fixed before the data was seen.

## Result

`Qwen/Qwen2.5-0.5B` answered 3000 TriviaQA questions and got 715 right (23.8%). Each signal
was scored by how well a linear classifier separates correct from wrong answers on held-out
questions (AUROC, 0.5 is chance).

| Signal | AUROC | Worst fold | Best fold |
|---|---|---|---|
| Question and answer length | 0.638 | 0.599 | 0.656 |
| Token entropy and log-probability | 0.844 | 0.831 | 0.861 |
| Attention statistics | 0.823 | 0.811 | 0.830 |
| Hidden states | 0.839 | 0.819 | 0.866 |
| Hidden states and attention | 0.853 | 0.829 | 0.880 |
| Hidden states, attention and token entropy | 0.880 | 0.863 | 0.895 |
| Control: shuffled labels | 0.507 | 0.478 | 0.539 |

**The criterion was not met.** Hidden states and attention had to beat token entropy by at
least 0.05 AUROC in every one of five folds. The margin ranged from -0.016 to +0.040, so on
this model internal signals alone are about as informative as entropy, not better.

One comparison was added after seeing that result and is exploratory: adding hidden states
and attention to entropy raised AUROC in every fold, by +0.025 to +0.053. The two kinds of
signal carry partly different information.

![AUROC of a hidden-state probe at every layer](results/auroc_by_layer.png)

The signal builds up through the first half of the network and peaks around layers 13 to 16
of 24. The state that has read the whole answer is more informative than the state before
the first answer token.

Full numbers: [results/report.md](results/report.md), [results/summary.json](results/summary.json).

## How it works

```mermaid
flowchart LR
    A[TriviaQA questions] --> B[Few-shot prompt<br>greedy answer]
    B --> C[Signals per answer<br>entropy, hidden states, attention]
    B --> D[Label<br>answer matches a reference alias]
    C --> E[Logistic regression<br>nested 5-fold cross-validation]
    D --> E
    E --> F[AUROC per signal<br>report and plot]
```

- **Collection.** Forward hooks record every layer's output and every head's attention row
  at two steps: the one that predicts the first answer token, and the one that has read the
  complete answer. Attention is summarised per head as mass on the question, mass on the
  answer so far, and entropy.
- **Labels.** An answer is correct when a reference alias occurs in it as a whole-word
  phrase after normalisation.
- **Evaluation.** Layer, position and regularisation strength are chosen inside each
  training fold, so the reported AUROC never comes from a configuration picked on test data.
- **Controls.** A length-only baseline and a run with shuffled labels.

## Run

```
uv run hallucination-probe run
```

This downloads the model (about 1 GB) and the TriviaQA validation split (7 MB), answers 3000
questions and writes `results/`. On a 16-core laptop CPU collection took about 20 minutes and
the analysis about 10.

```
uv run hallucination-probe run --model HuggingFaceTB/SmolLM2-360M --n 1000
uv run hallucination-probe analyze
uv run pytest
```

## Limitations

- One model, one dataset, one random seed. The folds show the spread within this sample,
  not across models or tasks.
- Labels come from string matching and contain some noise in both directions.
- The model is a base model prompted with eight examples, and answers are capped at 16 tokens.
- Only linear probes were tried.
- Predicting that an answer is wrong is not the same as fixing it. Whether these signals can
  trigger a useful correction during decoding is the next question, not an outcome of this
  experiment.

## Background

The experiment follows the setup of probing work such as
[Semantic Entropy Probes](https://arxiv.org/abs/2406.15927) and was motivated by
[HalluCana](https://arxiv.org/abs/2412.07965), which triggers a factuality check from token
entropy during decoding.

## Layout

```
probe/
  data.py       questions, prompt, answer matching
  collect.py    model run and signal capture
  features.py   entropy and attention features
  train.py      classifiers, nested cross-validation, criterion
  report.py     table and plot
tests/
results/        report, summary and plot of the run described above
```

## License

MIT
