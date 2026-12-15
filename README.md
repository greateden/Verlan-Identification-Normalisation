# The Art of Reversed French

Can a model recognise *meuf* as verlan for *femme*? What about
*boisesframes*, an invented form of *framboises*?

Verlan is a form of French slang that plays with syllable order. For my
COSC385 project at the University of Otago, I trained models to detect
whether a sentence contains verlan. I also experimented with converting
it back into standard French.

[Read the final report](report/COSC385_YitianLiEden_Report_Final.pdf)

Yitian (Eden) Li, supervised by Lech Szymanski and Veronica Liesaputra, 2025.

## Results

The detector with the highest test F1 recognised only 14% of the invented
verlan examples. With the same BERT-style head and a frozen encoder, that
figure rose to 47.4%.

| Mistral encoder | Classifier | Test F1 | Accuracy | Recall on invented verlan |
| --- | --- | ---: | ---: | ---: |
| Frozen | Logistic regression | 0.759 | 80.7% | 31.0% |
| Frozen | BERT-style head | 0.780 | 82.2% | 47.4% |
| Fine-tuned | Linear | 0.729 | 76.7% | 30.4% |
| Fine-tuned | BERT-style head | 0.805 | 84.9% | 14.0% |

Each row averages 20 seeds at a threshold of 0.5. Each seed has 853 test
sentences. The separate [invented set](data/processed/verlan_test_set_invented.csv)
has 25 positive examples paired with 25 controls. All four detectors use
SFR-Embedding-Mistral. “BERT-style” describes the classifier head.

The table uses the [October runs](experiment_results/). The
[September summaries](experiment_results/preliminary/) cover an earlier
comparison and give different scores.

## Running the code

To train the frozen baseline and score a text file, run these commands from
the repository root on a CUDA machine with access to the encoder weights.

```sh
conda env create -f configs/environment.yml
conda activate verlan
python -m src.detect.detect_train_lr --seed 1 --batch_size 8 --max_length 128 --out_dir runs/lr
python -m src.detect.detect_infer --head_dir runs/lr --infile data/raw/mixed_shuffled.txt --outfile runs/predictions.csv
```

The [Aoraki jobs](scripts/aoraki/) record the cluster settings. Earlier
experiments, including the pooling and calibration ablation, live in
[src/experiments](src/experiments/). The [conversion prototype](src/convert/)
requires a separately trained LoRA adapter.

To redraw the report plots in `runs/figures/` from the saved predictions, run
`python scripts/plot_report_figures.py`. This uses pandas, openpyxl, NumPy,
scikit-learn and Matplotlib. No model download is needed.
