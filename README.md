# Abstractive Text Summarization with an Attention based Seq2Seq Network

Generating short summaries of Indian news articles with an encoder-decoder LSTM and Bahdanau (additive) attention, implemented in PyTorch.

**Author:** Agampreet Kaur

## Dataset

`NewsSumm Dataset.xlsx` (included, ~355 MB, stored with Git LFS): Indian news articles with human written summaries.

- Input: `article_text`
- Target: `human_summary`
- Only pairs with a summary of at most 50 words are kept (about 56,000 pairs); articles are cut to their first 100 cleaned words.

## Model

- **Encoder:** Embedding (100) + 3 stacked LSTM layers (latent 300, dropout 0.4)
- **Decoder:** Embedding (100) + LSTM (latent 300), initialised with the encoder state
- **Attention:** Bahdanau attention over encoder outputs, padding masked
- **Output:** decoder output + context vector -> Dense softmax over the summary vocabulary
- About 18.4 M trainable parameters, RMSprop, teacher forcing, early stopping, checkpoint every epoch
- Inference: greedy decoding with trigram blocking to reduce repetition

Architecture follows *Text Summarization with Attention based Networks* (Adarsh, Medium, 2021), ported from Keras to PyTorch.

## Results

Trained on 43,630 article-summary pairs for 25 epochs (validation loss 6.05 -> 4.63). On 1,000 unseen test articles:

| Metric | F1 |
|---|---|
| ROUGE-1 | 26.7% |
| ROUGE-2 | 8.2% |
| ROUGE-L | 21.2% |

The notebook also shows example generated summaries and attention heatmaps.

## Files

| File | Description |
|---|---|
| `Text_Summarization_Attention.ipynb` | Full notebook with outputs |
| `Text_Summarization_Attention.pdf` | PDF export of the notebook |
| `NewsSumm Dataset.xlsx` | Dataset (Git LFS) |
| `train_log.txt` | Per-epoch loss log of the final training run |

## How to run

```bash
git lfs install
git clone <this repo>
pip install numpy pandas matplotlib openpyxl scikit-learn torch jupyter
jupyter notebook Text_Summarization_Attention.ipynb
```
