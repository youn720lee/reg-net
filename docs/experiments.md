# REG-Net experiments

[Paper](https://doi.org/10.1109/AVSS61716.2024.10672565) · [Code](https://github.com/youn720lee/reg-net) · [Project page](https://youn720lee.github.io/reg-net/)

This implementation follows Figures 2–4 and Equations 1–4. The paper does not give the original split files, complete layer definitions or optimization schedule. The settings below make those choices explicit. The published tables and the synthetic verification run come from different experiments.

## MVTec AD

1. Download [MVTec AD](https://www.mvtec.com/research-teaching/datasets/mvtec-ad) and extract the desired categories under `data/mvtec`. Keep `train/good`, `test/good`, `test/<defect>` and `ground_truth/<defect>` inside each category. Pair `test/crack/001.png` with `ground_truth/crack/001_mask.png`.
2. Install the project from the repository root. The optional metrics dependencies download pretrained feature extractors on first use.

```bash
python -m pip install -e ".[metrics]"
```

3. Pretrain once on normal images. This step only needs `train/good`.

```bash
python -m regnet.train --root data/mvtec --category hazelnut --pretrain-only
```

4. Fit one binary classifier for each defect type and partition. This Bash loop reuses the same normal-image generator across runs. Remove the outer loop and set `defect=crack` for one defect type.

```bash
for defect in crack cut hole print; do
  for p in 1 2 3 4 5; do
    python -m regnet.train --root data/mvtec --category hazelnut --defect "$defect" \
      --partition "$p" --pretrained-generator output/hazelnut/pretrain/generator.pth \
      --mode joint --imagenet --lr 0.00002
  done
done
```

5. Evaluate the final checkpoint. The classifier takes only RGB images. Adding `--generate` also runs the generator and requires training masks.

```bash
run=output/hazelnut/crack_p1_joint
python -m regnet.evaluate --root data/mvtec --checkpoint "$run/classifier.pth"
python -m regnet.evaluate --root data/mvtec --checkpoint "$run/checkpoint.pth" \
  --generate 100 --output "$run/metrics.json"
```

### Split policy and outputs

The paper uses five random partitions and assigns one third of the defect images to training. In this implementation, P1–P5 shuffle sorted filenames with seeds 42–46 by default. For a class of size `n >= 2`, we keep `max(1, floor(n / 3))` training positives. Different partitions can overlap. Within a partition the held-out defects and all `test/good` images stay out of training. This is a supervised few-shot split of the original test directory. Comparing these scores to an unsupervised anomaly detector would mix evaluation protocols.

| File | Contents |
|---|---|
| `split.json` | Filenames relative to the dataset root, experiment settings and seed |
| `generator.pth` | Stage-1 weights, written only when pretraining runs in this directory |
| `checkpoint.pth` | Last completed stage-2 epoch, model branches, optimizer and experiment definition |
| `classifier.pth` | ConvNeXt and the binary head, with model and split metadata |
| `results.json` | Final accuracy in percent, sample count and confusion matrix |

Confusion matrix rows are true labels and columns are predictions, both ordered `[good, defect]`. Evaluation rejects a changed file list. It does not compare image contents. The final epoch is used without selecting checkpoints on the test set. Each score covers one category and one defect. Table 2 does not specify how results were aggregated across defect types.

Continue joint training to 40 total epochs with the same variant, batch size, resolution, mode, partition, seed and alpha. The optimizer restores both learning rates. Use separate output directories to keep independent runs.

```bash
python -m regnet.train --root data/mvtec --category hazelnut --defect crack --partition 1 \
  --resume output/hazelnut/crack_p1_joint/checkpoint.pth --epochs 40
```

## Method and implementation choices

![Architecture](assets/architecture.svg)

| Paper component | Implementation in this repository |
|---|---|
| Inpainting, §3.1 | [Two encoder–decoders](../regnet/models/generator.py) receive masked RGB plus a binary hole map. Spatially varying 3 × 3 filters operate at quarter resolution on semantic features and at full resolution on RGB. The completed image preserves every unmasked input pixel. |
| Classification, §3.2 | [ConvNeXt-Tiny](../regnet/models/network.py) projects the last stage to 96 channels and adds a first-stage residual at stride 4. The head performs global average pooling, LayerNorm and a two-class linear projection. |
| Fusion, §3.3 | Average pooling aligns the full-resolution 96-channel generation map with the classifier. [Two densely connected blocks](../regnet/models/fusion.py) scan rows and then columns using LSTMs. A sigmoid gate mixes the branches per channel and location. |
| Defect-guided loss, §3.4 | [GAP followed by channel softmax](../regnet/models/criterion.py) turns signed features into distributions. Compute KL(generation ‖ classification) and average over the batch. Gradients flow to both branches. |
| Deployment, §3.5 | [build_model](../regnet/api.py) loads a standalone classifier. The generator, masks and fusion blocks are absent from the forward path. |

The attention blocks use the largest integer `n` for which the layer index is divisible by `2^n`. Hidden widths follow `round(k × 1.6^n)`, with `k = round(C / 1.6²)` and final width `C = 96`. The bottleneck before the fourth convolution uses `sqrt(cin / cout)` as a fraction of the input width. The paper leaves the scan axes, channel rounding and conversion of the bottleneck ratio to a channel count open.

### Training schedule

- **Stage 1.** Random rectangular holes cover parts of normal images. Each side spans 1/8 to 1/2 of the image. The generator minimizes negative mean SSIM over the full image, using an 11 × 11 Gaussian window with σ = 1.5.
- **Stage 2.** Freeze the pretrained generator backbone. Two bounded residual adapters modify the semantic features and the last pre-RGB features. Both classes use the same adapter switch and paired training masks. This keeps the switch and mask shape from encoding the target label. Nonzero annotation pixels indicate a hole. Max pooling preserves small masks when reducing resolution.
- **Joint updates.** For each batch optimize `cross_entropy + negative_ssim + alpha × KL`. The generation term averages SSIM at masked locations on positive samples, including synthesized positives. Otherwise the unchanged background can dominate small defects. The paper specifies negative SSIM but leaves the spatial reduction open.
- **Augmentation.** The first joint epoch uses real data. Each subsequent epoch snapshots the previous generator, freezes it, and synthesizes positives from training normals and training masks. Batches mix original and augmented pairs. Fresh mask assignments are drawn each epoch. The implementation alternates frozen synthesis and joint optimization as in Figure 2.
- **Defaults.** RGB images at 256 × 256, AdamW with weight decay 0.01, 20 pretraining epochs, 30 classifier epochs, batch size 4, classifier and attention learning rate 0.0001, generator learning rate 0.0003, alpha 0.1. The examples with `--imagenet` use a lower classifier learning rate of 0.00002. The offline default initializes ConvNeXt from scratch. Use `--variant smoke` only for small functional checks.

### Ablations

Choose `--mode baseline`, `separate`, `mean` or `joint`. All modes take the same number of classifier steps. Each epoch uses two passes of balanced normal/positive pairs. A pass contains as many pairs as there are samples in the larger training class, repeating the smaller class as necessary. Augmentation replaces the repeated positives in one pass with synthetic defects.

The baseline skips generation and needs no annotations. Separate training first fits the adapters on defects for `--epochs` epochs and then freezes the generator for all classifier epochs. The mean ablation replaces attention with an equal average of aligned features. Joint training uses learned attention. These are operational definitions of the four rows in Table 2.

## Generation metrics

| Hazelnut defect | REG-Net KID ↓ | REG-Net clustered LPIPS ↑ |
|---|---:|---:|
| Crack | 21.99 | 0.2073 |
| Cut | 16.30 | 0.2208 |
| Hole | 20.59 | 0.2653 |
| Print | 31.25 | 0.1932 |

These values are transcribed from Table 1. The paper does not identify the KID scale, exact feature extractor, LPIPS backbone or cluster reduction. Do not assume the raw scores below have the same scale.

The [evaluation script](../regnet/evaluate.py) samples up to `--generate N` distinct training normal/mask pairs without replacement. Real references are held-out defects. [KID](../regnet/metrics.py) uses the full unbiased cubic-kernel estimate on 2,048-dimensional torch-fidelity Inception features, with no scale multiplier. It can be negative on small sets. At least two examples per set are required.

For clustered LPIPS, assign each generated image to the closest real example by AlexNet LPIPS. Within each cluster of size two or more, average all unordered pairwise distances. Average valid cluster means with equal weight. If none qualify, the JSON field is `null`. The report includes the number of valid clusters and the real and generated counts. Pairwise computation scales quadratically, so start with a small sample count.

## Washer demo

The project page uses procedural images from [make_demo.py](../examples/make_demo.py). A fixed seed produces 24 normal training images, 8 normal test images and 15 images with pits. P1 uses 5 of the latter for training and reserves 10 for evaluation. The three examples use the same normal image and masks 006, 007 and 014 from the training split.

```bash
python examples/make_demo.py --root data/demo
python -m regnet.train --root data/demo --category washer --pretrain-only
python -m regnet.train --root data/demo --category washer --defect pit \
  --pretrained-generator output/washer/pretrain/generator.pth \
  --imagenet --lr 0.00002 --epochs 10 --output output/washer-demo

python examples/generate.py data/demo/washer/train/good/000.png \
  data/demo/washer/ground_truth/pit/006_mask.png \
  --checkpoint output/washer-demo/checkpoint.pth --output output/pit.png

python -m regnet.evaluate --root data/demo --checkpoint output/washer-demo/checkpoint.pth \
  --generate 32 --output output/washer-demo/metrics.json
```

Add `--normal` to the generation command to bypass the learned defect residuals. The mask uses white for missing pixels. The generator writes RGB output at model resolution.

In a verification run with PyTorch 2.5.1, torchvision 0.20.1 and an RTX 3060 Ti, the standalone classifier correctly identified 8 normal and 10 pitted washers. With 32 generated images and 10 references, raw KID was 0.01625 and clustered LPIPS was 0.05075 across 7 valid clusters. A short earlier run initialized from scratch predicted every example as defective. The synthetic data helped debug implementation choices, so the final run only checks that the pipeline works. It cannot establish performance on real inspection data.
