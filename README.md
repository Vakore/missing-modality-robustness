# Missing-Modality Robustness on CMU-MOSEI

Code for a course project measuring how a multimodal emotion recognition model
degrades when audio, visual, or text features are missing at test time, and whether
training with random modality dropout reduces that degradation.

Everything here runs inside Windows 11 with Ubuntu on WSL2, on an ASUS ROG
Zephyrus G14. The models are small and sit on top of pre-extracted features, so
training takes minutes, not hours.

## What's in here

```
missing-modality-robustness/
  README.md              this file
  requirements.txt       python dependencies (except torch)
  LICENSE                MIT
  scripts/
    download_mosei.py    SDK download path (CMU server; often offline)
    load_from_pickle.py  fallback: build features from the pre-aligned MOSEI pickle
    extract_features.py  align modalities, cache one vector per utterance (SDK path)
    dataset.py           dataset wrapper with modality dropout
    model.py             cross-modal attention fusion model
    metrics.py           MAE, Acc-2, Acc-7, weighted F1, Pearson correlation
    train.py             train a single model (baseline or one dropout rate)
    evaluate.py          test two models under the seven missing-modality conditions
    run_experiments.py   main study: sweep dropout x seeds, all conditions + metrics
    plot_results.py      degradation curve for a single run
    plot_experiments.py  degradation bands + robustness/accuracy tradeoff curve
    make_synthetic.py    fake data to test the pipeline before downloading
  results/
    experiment_results.json   numbers behind the paper (18 models, 7 conditions)
    degradation_bands.png     per-condition error, baseline vs dropout
    tradeoff_curve.png        dropout rate vs full and degraded-condition error
```

## 1. GPU setup on WSL2 (do this once)

The GPU is driven from the Windows side. You do not install an NVIDIA driver
inside Ubuntu.

1. On Windows, install the current NVIDIA Game Ready or Studio driver for the
   G14's GPU. This driver already includes WSL CUDA support.
2. Open a WSL Ubuntu terminal and confirm the GPU is visible:

   ```bash
   nvidia-smi
   ```

   If this prints a table with your GPU, WSL can see it. If it says
   `command not found` or shows no GPU, update the Windows driver and restart
   WSL with `wsl --shutdown` from a Windows PowerShell, then reopen Ubuntu.

## 2. Python environment

From the WSL Ubuntu terminal:

```bash
# system tools
sudo apt update
sudo apt install -y python3-venv python3-pip

# move into the project
cd /path/to/mosei-project

# isolated environment
python3 -m venv venv
source venv/bin/activate

# install torch with CUDA support (cu121 works on current G14 drivers)
pip install torch --index-url https://download.pytorch.org/whl/cu121

# install the rest
pip install -r requirements.txt
```

Confirm torch sees the GPU:

```bash
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

This should print `True` and your GPU name. If it prints `False`, the code still
runs on CPU, just slower. For this project CPU is actually fine, since the models
are tiny.

Install the CMU Multimodal SDK, which is not reliably on PyPI:

```bash
pip install CMU-MultimodalSDK
# if that fails:
git clone https://github.com/CMU-MultiComp-Lab/CMU-MultimodalSDK.git
cd CMU-MultimodalSDK && pip install -e . && cd ..
```

## 3. Test the code before downloading anything (optional but recommended)

This confirms training, evaluation, and plotting all work before you spend time
on the download. It writes a fake feature file with the same structure as the
real one.

```bash
cd scripts
python make_synthetic.py
python train.py --dropout_prob 0.0 --out_path variant_a_baseline.pt --epochs 15
python train.py --dropout_prob 0.3 --out_path variant_b_dropout.pt --epochs 15
python evaluate.py
python plot_results.py
```

You should get a `degradation_curve.png`. When you're satisfied the code runs,
delete the fake data so it doesn't get mistaken for real results:

```bash
rm mosei_features.pt variant_a_baseline.pt variant_b_dropout.pt results.json degradation_curve.png
cd ..
```

## 4. Run the real project

All commands run from the `scripts` folder:

```bash
cd scripts
```

Step 1, download (several GB, run once):

```bash
python download_mosei.py
```

Step 2, align and cache features:

```bash
python extract_features.py
```

This produces `mosei_features.pt`. Every later step loads this in seconds and
never touches the SDK again.

### If step 1 times out (recommended fallback)

CMU's download server (`immortal.multicomp.cs.cmu.edu`) is frequently offline,
and `download_mosei.py` will hang then fail with a connection timeout. This is a
known, long-standing problem on CMU's side, not a problem with your setup. When
it happens, use the pre-aligned pickle instead, which skips both step 1 and step
2.

The MOSEI pickle files are hosted on Google Drive, which your WSL network can
reach. Install the downloader and pull the aligned file:

```bash
pip install gdown
gdown --folder https://drive.google.com/drive/folders/1A_hTmifi824gypelGobgl2M-5Rw9VWHv -O mosei_pkl
```

That folder contains `mosei_senti_data.pkl` (the aligned version used here) and
`mosei_raw.pkl`. If the folder download is flaky, open the link in a browser and
download `mosei_senti_data.pkl` by hand into the `scripts` folder.

Then build the feature cache from it:

```bash
python load_from_pickle.py --pickle mosei_pkl/mosei_senti_data.pkl
```

This writes the same `mosei_features.pt` that step 2 would have produced, so you
go straight to training afterward. Nothing else in the pipeline changes.

Step 3, train both models:

```bash
python train.py --dropout_prob 0.0 --out_path variant_a_baseline.pt
python train.py --dropout_prob 0.3 --out_path variant_b_dropout.pt
```

Step 4, evaluate under every missing-modality condition:

```bash
python evaluate.py
```

This prints a table and writes `results.json`.

Step 5, plot:

```bash
python plot_results.py
```

This writes `degradation_curve.png`, the main result figure.

## 4b. Extended experiments (multi-seed, dropout sweep, full metrics)

The single-run steps above establish the core result. These extra scripts turn
it into a stronger study: they repeat each training setup across several random
seeds so the comparison has error bars, sweep the dropout probability to find the
robustness-versus-accuracy tradeoff, and report the standard MOSEI metrics
(binary accuracy, seven-class accuracy, weighted F1, and correlation) alongside
MAE so the numbers can be compared against published work.

Everything reuses the same `mosei_features.pt`, so run these after the feature
cache exists. Nothing here overwrites the single-run outputs.

Run the sweep:

```bash
python run_experiments.py
```

By default this trains every combination of three seeds and six dropout values
(0.0, 0.1, 0.2, 0.3, 0.5, 0.7), evaluates each under all seven conditions, and
writes `experiment_results.json`. On the G14 the whole sweep is a few minutes.
To change the grid:

```bash
python run_experiments.py --seeds 0 1 2 3 4 --dropouts 0.0 0.1 0.3 0.5 --epochs 20
```

Plot the results:

```bash
python plot_experiments.py --compare 0.3
```

This writes two figures. `degradation_bands.png` compares the baseline
(dropout 0.0) against the chosen dropout value across all seven conditions, with
a shaded band for one standard deviation across seeds. `tradeoff_curve.png` plots
dropout probability against both full-modality error and the average error over
the six degraded conditions, which is where the tradeoff shows up: as dropout
rises, degraded-condition error should fall while full-modality error eventually
starts to rise, and the best dropout value sits where the two are balanced.

`experiment_results.json` also holds every metric for every run, so you can pull
binary accuracy or F1 for any condition directly into your write-up.

## 5. Reading the result

The plot shows mean absolute error for each model across seven conditions: all
modalities present, each single modality alone, and each pair. Lower is better.

Two things to look for. First, which single modality carries the most signal.
On MOSEI this is almost always text, since sentiment leans heavily on what was
said. Second, and this is the actual research question, whether the
dropout-trained model stays lower than the baseline in the single-modality and
pairwise conditions while matching it when all modalities are present. That gap
is the effect you are reporting.

## Working with files across Windows and WSL

Your WSL home is at `\\wsl$\Ubuntu\home\<user>` from Windows Explorer, so you can
open `degradation_curve.png` by pasting that path into the Explorer bar. Keep the
project inside the Linux filesystem (`/home/...`) rather than under `/mnt/c/...`,
since disk access is much faster there.

## Troubleshooting

**`nvidia-smi` works but `torch.cuda.is_available()` is False.** You installed
the CPU build of torch. Reinstall with the cu121 index URL shown above.

**Download fails or links time out in `download_mosei.py`.** CMU's server is
often offline. Use the pre-aligned pickle fallback described above under "If step
1 times out." The `load_from_pickle.py` script handles the conversion, and the
rest of the pipeline is unchanged.

**Alignment produces zero samples in `extract_features.py`.** This usually means
one of the `.csd` files did not download fully. Delete the `mosei_data` folder
and rerun `download_mosei.py`.

**`torch.load` complains about weights_only.** The scripts already pass
`weights_only=False` for loading the cached features and checkpoints, which is
safe here because you created those files yourself. If you adapt the code, keep
that argument.

**Out of disk space during install.** The CUDA torch build is large. If space is
tight, install the CPU build instead (`pip install torch`), which is smaller and
still runs this project at a reasonable speed.
