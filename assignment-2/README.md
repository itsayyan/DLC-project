# Assignment 2: Operation Night Shift

Two detectors for a SOC: a character-level CNN for phishing URLs and a GRU for HDFS log anomalies.
Labels: 1 = phishing / anomaly, 0 = legitimate / normal. All models are trained with seed 42.

## Files
| File | What it is |
|---|---|
| `part1_phishing.ipynb` | URL data, domain split, TF-IDF baseline, CNN, red team |
| `part1_extension.ipynb` | extension of Part 1: the same CNN without `https://`, `www.` and the last slash |
| `part2_logs.ipynb` | HDFS logs, block split, count baseline, GRU, order test, three explained blocks |
| `part2_lstm.ipynb` | extra comparison for Part 2: LSTM on the same split |
| `part3_handover.ipynb` | `predict.py` on the red-team URLs and on 20 random test blocks |
| `predict.py` | scores a CSV with a column `url` or `events` |
| `cnn.pt`, `cnn_config.json`, `baseline_url.joblib` | URL models, vocabulary, L and thresholds |
| `rnn.pt`, `rnn_config.json`, `baseline_logs.joblib` | log models, vocabulary, L and thresholds |
| `redteam_urls.csv`, `redteam_scored.csv` | our 10 URLs and their scores |
| `split_manifest.json` | sizes and check data of the splits |
| `test_blocks_20.csv`, `blocks_scored.csv` | 20 random test blocks and their scores |

## Run the tool
```
pip install -r requirements.txt
python predict.py redteam_urls.csv out.csv
python predict.py test_blocks_20.csv out_blocks.csv
```
The output has the same rows plus `score` (0 to 1) and `alert` (0 or 1). A GPU is not needed.

## Run the notebooks
Order: part 1, part 2, part 3. The extension and the LSTM notebook are separate; the extension asks for `redteam_urls.csv`. They were run in Google Colab (Python 3.13, T4 GPU) and save the models to `MyDrive/DLC_A2`.
To run them on a laptop, set `SAVE` to a local folder in the first cell and remove the two Google Drive lines.
On a GPU the last digits can change a little between runs.

## Datasets (not included)
The notebooks download both datasets into the working folder:
- PhiUSIIL Phishing URL Dataset, UCI id 967: `PhiUSIIL_Phishing_URL_Dataset.csv`
- Loghub HDFS_v1, https://zenodo.org/records/8196385: the `preprocessed/` folder

URLs are used only as text. Never open them.
