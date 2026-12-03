# geopolitics-in-language

Diachronic Chinese word embeddings (yearly Word2Vec SGNS) for **People's Daily** (1950–2019) and **Google Books Chinese**, with a WEFAT analysis pipeline.

**Project page — paper, findings and context:** <https://zhicongchen.github.io/geopolitics-in-language/> (source: [`index.html`](index.html))
Paper: [doi:10.1111/josi.70025](https://doi.org/10.1111/josi.70025) · Study materials: [osf.io/t8mg9](https://osf.io/t8mg9/)

## Pretrained Models

Both bundles are a pickled Python `dict` keyed by `"year{YYYY}"`. Each value is a Gensim `Word2Vec` model; get the vectors from `.wv`.

| Corpus | Years | BaiduYun | Dropbox |
|--------|-------|----------|---------|
| People's Daily | 1950–2019 | [link](https://pan.baidu.com/s/11kTFJDt7-HUIbrgHIZEKrQ?pwd=9u2s) (code `9u2s`) | [link](https://www.dropbox.com/scl/fi/4zlt5j8voocesnhm0awzx/peoplesdaily_sgns_model_dict.pkl?rlkey=muzi1rqyq92bk7333jlpsylnj&st=4a3s5uw0&dl=0) (passcode `2025`) |
| Google Books Chinese (5-grams) | yearly | [link](https://pan.baidu.com/s/1WRpg1jmI7cIUu9C-Cfl8sA?pwd=5dku) (code `5dku`) | [link](https://www.dropbox.com/scl/fi/lyruo80d9afblf4w3lvjc/google_sgns_model_dict.pkl?rlkey=r45qf30fwkzohstue5kcuhb6o&st=8iag14p4&dl=0) (passcode `2025`) |

The raw People's Daily text is not redistributed (licensing). Google Books Ngram raw data is public: <https://storage.googleapis.com/books/ngrams/books/datasetsv3.html>.

```python
import pickle

with open("Models/peoplesdaily_sgns_model_dict.pkl", "rb") as f:
    models = pickle.load(f)

kv = models["year1980"].wv
kv.most_similar("日本", topn=10)
```

## Installation

Requires Python >= 3.10.

```bash
pip install -r requirements.txt
```

Pinned versions: pandas 2.2.2, numpy 1.26.4, matplotlib 3.8.4, seaborn 0.13.2, gensim 4.3.2, scipy 1.13.1, tqdm 4.66.4, jieba 0.42.1.

## Usage

### WEFAT analysis

1. Place a model bundle at `Models/peoplesdaily_sgns_model_dict.pkl`.
2. Put `positive_words.csv` and `negative_words.csv` (one word per row, column `x`) in the project root. They are available from OSF.
3. Run:

```bash
python -m analysis.run_analysis
```

For Google Books:

```bash
python -m analysis.run_analysis --model Models/google_sgns_model_dict.pkl --label google
```

| Option | Default | Description |
|--------|---------|-------------|
| `--model` | `Models/peoplesdaily_sgns_model_dict.pkl` | Model bundle path |
| `--positive-words` | `positive_words.csv` | Positive lexicon (column `x`) |
| `--negative-words` | `negative_words.csv` | Negative lexicon (column `x`) |
| `--min-years` | `20` | Keep a term only if it is in at least this many yearly vocabularies |
| `--label` | `peoplesdaily` | Suffix for output filenames |

Outputs, written to `Outputs/`:

- `WEFAT_{label}_by_category.csv`: columns `year, word, category, wefat`
- `wefat_trends_{label}_by_category.png`: yearly mean with 95% CI, per category

Validation plots (vocabulary size per year, term-availability heatmaps) are in `analysis/validate.py` (`plot_vocab_sizes`, `plot_availability_heatmaps`).

### Training from scratch

People's Daily, which expects `1950.txt … 2019.txt` in the input directory:

```bash
python -m training.train_peoplesdaily --input-dir /path/to/peoplesdaily_raw/
```

Options: `--output` (default `Models/peoplesdaily_sgns_model_dict.pkl`), `--start-year` (1950), `--end-year` (2020, exclusive).

Google Books, one year per run. It expects `./5grams_merge_by_year/{year}.txt` (`gram\tmatch_count\tvolume_count`) and `top_100000_frequent_words.csv` (column `word`) in the working directory, and writes `word2vec_{year}.model`:

```bash
python -m training.train_google 2019
```

## Method Details

**Preprocessing (People's Daily).** The script removes full-width/non-breaking spaces and Latin letters/digits, splits sentences on `。`, and tokenises with `jieba` (precise mode).

**Preprocessing (Google Books).** Each 5-gram is yielded `match_count` times, with POS suffixes (`_TAG`) stripped. The vocabulary is restricted to the 100k most frequent words through a `trim_rule`.

**SGNS hyperparameters** (`training/common.py`):

| `vector_size` | `window` | `min_count` | `sg` | `hs` | `negative` | `ns_exponent` | `sample` | `epochs` | `seed` |
|---|---|---|---|---|---|---|---|---|---|
| 300 | 4 | 5 | 1 | 0 | 5 | 0.75 | 1e-5 | 5 | 42 (People's Daily) |

**WEFAT** (`analysis/wefat.py`). For a target word *w* with attribute sets *A* (positive) and *B* (negative):

```
s(w) = ( mean_{a∈A} cos(w,a) − mean_{b∈B} cos(w,b) ) / std_{x∈A∪B} cos(w,x)
```

Out-of-vocabulary attribute words are skipped. The score is `NaN` when either set has no in-vocabulary words or when the pooled std is 0.

**Target terms** (`analysis/config.py`): 13 nation-state terms (e.g. 日本, 日本政府, 日军) and 18 people terms (e.g. 日本人, 日侨, 日裔). The people list includes historical slurs, which is used for measurement only.

## Project Structure

```
geopolitics-in-language/
├── index.html                 # Project page (GitHub Pages)
├── README.md
├── requirements.txt
├── training/
│   ├── common.py              # Shared hyperparameters, callback, model builder
│   ├── train_peoplesdaily.py  # People's Daily training pipeline
│   └── train_google.py        # Google Books training pipeline
├── analysis/
│   ├── config.py              # Paths, plot settings, word lists
│   ├── wefat.py               # WEFAT computation (cosine sim, effect size)
│   ├── validate.py            # Vocabulary size plots & availability heatmaps
│   └── run_analysis.py        # Main: WEFAT over time + trend plots
├── Models/                    # (gitignored) model pickles
└── Outputs/                   # (gitignored) CSVs, PNGs
```

## Citation

```bibtex
@article{hamamura2025geopolitics,
  title   = {Geopolitics in Language: A Psychological View of Sino-Japanese Relations Over Time},
  author  = {Hamamura, Takeshi and Kobayashi, Tetsuro and Chen, Zhicong and Chen, Sylvia Xiaohua and Chan, Christian S.},
  journal = {Journal of Social Issues},
  volume  = {81},
  number  = {4},
  pages   = {e70025},
  year    = {2025},
  doi     = {10.1111/josi.70025}
}
```

## License

- Code: MIT
- Model bundles: research use only
- Analysis outputs: CC BY 4.0
