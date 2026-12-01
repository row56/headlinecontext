# Corrective Context Generation for Misleading News Headlines

Grad project for INFO 259 (Natural Language Processing) with Prof. David Bamman at UC Berkeley, spring 2025.

The idea: instead of just flagging a headline as clickbait or not, detect misleading headlines and then generate a short piece of context from the article that fills in what the headline leaves out.

The final report is in `reports/`, together with the proposal and the midterm report.

## Final pipeline

`notebooks/pipeline.ipynb`

1. **Detection.** TF-IDF (uni- and bigrams) plus VADER sentiment features, logistic regression with cross-validated regularization. Trained on 15,000 clickbait headlines and 15,000 reliable Newsroom headlines, 80/20 split.
   Validation accuracy 92.6%, macro F1 0.926.
2. **Generation.** T5-base fine-tuned on 2,000 examples from the Webis Clickbait Spoiling Corpus 2022 (headline + article in, spoiler out), beam search for decoding.
   ROUGE-1 0.155, ROUGE-2 0.073, ROUGE-L 0.144. Named-entity overlap with the gold spoilers: precision 0.177, recall 0.165, F1 0.171.

The report also goes through the typical errors (missing the actual spoiler, hallucinated details, paraphrases that lose nuance).

## Baselines (midterm)

These came before the final pipeline and are what the midterm report describes.

- `notebooks/data_exploration.ipynb`: first look at the datasets
- `notebooks/classification_baseline.ipynb`: logistic regression with TF-IDF and VADER on LIAR (61% accuracy) and the clickbait dataset (95%)
- `notebooks/generation_baseline.ipynb`: pretrained summarization models (BART-large-CNN, T5-small, PEGASUS-XSum) on a Newsroom subset, scored with ROUGE. BART-large-CNN did best.

## Data

```
data/
  clickbait/   clickbait headlines (included)
  liar/        LIAR (included)
  kaggle/      UCI News Aggregator (included, used for exploration)
  newsroom/    Cornell Newsroom, not included
  webis/       Webis Clickbait Spoiling Corpus 2022, not included
```

Newsroom (about 1M articles, several GB) is only available after agreeing to its terms: https://lil.nlp.cornell.edu/newsroom/. Put the training split at `data/newsroom/train.jsonl`.

Webis-Clickbait-22 is on Zenodo: https://zenodo.org/records/6362726. Put the jsonl file at `data/webis/webis.jsonl`.

## Running it

```bash
pip install -r requirements.txt
```

Then open the notebooks from inside `notebooks/` (the data paths are relative to that folder). The generation part needs a GPU, I ran it on Google Colab.
