# Experiment notebooks

Follow the [setup guide](../docs/setup.md) and run cells in order. The notebooks
use the shared code in `brain_mri/`. The [training scripts](../scripts/) also
work without Jupyter or Colab.

| Notebook | Purpose |
| --- | --- |
| [Main pipeline](main_pipeline.ipynb) | ResUNet segmentation, dual-input classification, Grad-CAM and optional model-generated reports |
| [Full-image baseline](pure_classification_baseline.ipynb) | Train and evaluate ResNet50 on whole images |
| [ResUNet comparison](resunet_comparison.ipynb) | Compare U-Net and ResUNet |
| [Three-model comparison](three_model_segmentation_comparison.ipynb) | Evaluate Attention U-Net and export the three-model comparison table |

Both classification notebooks reuse `data/processed/classification_split_v1.json`
or create it on first use. To group by patient, [prepare the split](../docs/setup.md#frozen-classification-splits)
with patient IDs first. The main notebook caches lossless crops under
`data/processed/patches_resunet_roi_v1/` by split and segmentation checkpoint.

New notebook weights go to `outputs/checkpoints/`. Keep each classifier's
`.metadata.json` alongside its weights. The main notebook checks for its own
dual checkpoint first, then installed classifiers. Legacy dual weights require
the full-image classifier for the no-tumor gate. Their training split is unverified.
Set `LOAD_SAVED_MODEL = False` to train a new dual classifier, or enable
`RUN_GRID_SEARCH` to tune and train it. Both replace the previous notebook
checkpoint while preserving the app's weights in `models/`.

New metrics and figures go to `outputs/`. Keep older local plots in
`outputs/archive/` to protect them from reruns. Comparison cells prefer local metrics
and identify when they use [archived results](../docs/results/) instead.
Historical [VLM comparisons](../docs/results/vlm/) and other archived scores
may come from different splits and preprocessing.
