# Human activity recognition with a Hidden Markov Model

Infers four activities (standing, walking, jumping, still) from iPhone accelerometer and gyroscope data. The Gaussian HMM is implemented from scratch in NumPy: log-domain forward–backward, Baum–Welch with a convergence check, and Viterbi decoding.

## Layout

```
data/raw/<recording_id>/        original Sensor Logger exports (Accelerometer, Gyroscope, AccelerometerUncalibrated, Metadata)
data/manifest.csv               activity, train/test split and trim window per recording
data/segments.csv               labelled spans for continuous mixed-activity recordings (optional)
data/clean/<split>/<activity>/  one cleaned 5–10 s file per session at 50 Hz, with timestamp and activity columns
data/clean/files.csv            index of every clean file
har/data.py                     loading, rate harmonization, trimming, one file per session
har/features.py                 2 s windows, 12 time- and frequency-domain features, z-score
har/hmm.py                      Gaussian HMM: forward–backward, Baum–Welch (MAP transitions), Viterbi
har/experiment.py               sequence building, training, evaluation
har/metrics.py                  confusion matrix, sensitivity, specificity, accuracy
HMM_Activity_Recognition.ipynb  the full experiment with figures
figures/, results/              outputs written by the notebook
tests/                          brute-force and synthetic checks
```

## Run

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
jupyter nbconvert --to notebook --execute --inplace HMM_Activity_Recognition.ipynb
```

## Adding recordings

1. Record each session separately (start, 5–10 s of activity, stop); never split one long take. Unzip each export into `data/raw/<activity>_<nn>/` and keep only `Accelerometer.csv`, `Gyroscope.csv`, `AccelerometerUncalibrated.csv` and `Metadata.csv`.
2. Add a row to `data/manifest.csv`. `split` is `train` or `test`; a session is never in both. (`holdout_tail`, which splits one session into a train half and a test half, exists only for the first walking and still sessions.) The trim window drops the start and stop handling; a clean span longer than 10 s keeps its first 10 s.
3. For a continuous recording containing several activities, set `activity` to `mixed` and list its labelled spans in `data/segments.csv`. Mixed sessions keep their full length; windows are formed without looking at labels and each takes the activity at its centre.
4. Re-run the notebook. `prepare()` rebuilds `data/clean/` from scratch each time.

## Data notes

* Phone: iPhone 13, Sensor Logger 1.68, requested 10 ms interval; measured rate 100.2 Hz. Everything is resampled to 50 Hz.
* `Accelerometer.csv` is user acceleration with gravity removed (m/s²). `AccelerometerUncalibrated.csv` includes gravity (g) and is used only for phone tilt and the vertical direction.
* First sessions (`*_01`, `*_02`): phone held at chest height. The brief asks for waist level; later sessions use it. Still: phone flat on a table.
