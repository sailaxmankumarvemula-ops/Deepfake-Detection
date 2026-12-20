# Dataset layout

`python -m ml.prepare_data` creates this structure for you from `raw/real` and `raw/fake`:

```
data/
  train/{real,fake}/*.jpg     ~70 %
  val/{real,fake}/*.jpg       ~15 %   used for early stopping and to choose the decision threshold
  test/{real,fake}/*.jpg      ~15 %   touched only by `python -m ml.evaluate`
  prep_config.json            crop size / margin / detector used (read by ml.train)
```

Folder names must be exactly `real` and `fake`. This directory is git-ignored.
