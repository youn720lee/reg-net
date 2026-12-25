<div align="center">

<h1>REG-Net (AVSS 2024)</h1>

<h3>Self-Supervised Industrial Image Generation for Defect Recognition Under Limited Data</h3>

<p>
<b>Younkwan Lee</b><br>
Global Technology Research, Samsung Electronics
</p>

<p>
<a href="https://youn720lee.github.io/reg-net/"><img src="https://img.shields.io/badge/Project-Page-1f9d55?style=for-the-badge" alt="Project page"></a>
<a href="https://doi.org/10.1109/AVSS61716.2024.10672565"><img src="https://img.shields.io/badge/Paper-IEEE-b31b1b?style=for-the-badge" alt="Paper on IEEE Xplore"></a>
<a href="docs/experiments.md"><img src="https://img.shields.io/badge/Experiment-Guide-376da3?style=for-the-badge" alt="Experiment guide"></a>
</p>

<table>
<tr>
<td align="center" width="33%"><img src="docs/assets/washer.png" width="320" alt="Procedurally rendered metal washer"><br>Normal image</td>
<td align="center" width="33%"><img src="docs/assets/mask-6.png" width="320" alt="A white region on the upper right of the washer"><br>Defect mask</td>
<td align="center" width="33%"><img src="docs/assets/result-6.png" width="320" alt="REG-Net inpaints a dark pit at the masked location"><br><b>REG-Net output</b></td>
</tr>
</table>
<sub>Synthetic washer demo · 256 × 256 · 20 pretraining epochs and 10 joint epochs. <a href="https://youn720lee.github.io/reg-net/">Try other masks</a> · <a href="docs/experiments.md#washer-demo">Run this example</a></sub>

</div>

> **TL;DR** &nbsp; REG-Net learns to recognize industrial defects with the help of an inpainting network. A classifier guides defect generation during training. At inference, the classifier needs only an RGB image.

## 🔍 How it works

1. **Learn normal appearance.** Two encoder–decoders learn to predict local filters and fill masked regions of defect-free images.
2. **Adapt to one defect type.** ConvNeXt and the generator produce 96-channel feature maps. Attention combines them, and the defect-guided loss aligns their pooled features. A frozen copy of the previous epoch’s generator supplies extra training examples.
3. **Deploy the classifier.** The same binary head reads ConvNeXt features directly. The deployment checkpoint omits the generator, attention module and optimizer.

<details>
<summary><b>View the REG-Net architecture</b></summary>

![Training and inference paths of REG-Net](docs/assets/architecture.svg)

</details>

## 📊 Results

| Training | P1 | P2 | P3 | P4 | P5 | Mean |
|:---|---:|---:|---:|---:|---:|---:|
| Baseline | 71.81 | 74.14 | 76.25 | 78.89 | 69.18 | 74.05 |
| Separate | 45.90 | 48.70 | 47.16 | 42.31 | 42.60 | 45.33 |
| Joint without attention | 81.16 | 80.74 | 81.55 | 75.11 | 79.16 | 79.54 |
| **REG-Net** | **84.17** | **85.51** | **88.35** | **80.74** | **84.88** | **84.73** |

The five accuracy columns (%) come from Table 2 of the [paper](https://doi.org/10.1109/AVSS61716.2024.10672565). The mean is computed across those columns. See [Table 1 and the implementation notes](docs/experiments.md) for generation metrics and choices left open by the paper.

**Release status.** This is a PyTorch reimplementation. The full MVTec AD experiment has yet to be reproduced with this code. Trained REG-Net checkpoints are not included.

## 🚀 Use REG-Net

Install Python 3.10+ and a [PyTorch build](https://pytorch.org/get-started/locally/) for your device.

```bash
python -m pip install git+https://github.com/youn720lee/reg-net.git
```

After training, load the classifier for the corresponding category and defect type.

```python
from regnet import build_model, predict

model = build_model("output/hazelnut/crack_p1_joint/classifier.pth")
result = predict(model, "image.png")
print(result["label"], result["defect_probability"])
```

The label is `good` or `defect`. Set `device="cuda"` in `build_model` for GPU inference. For defect synthesis, see [examples/generate.py](examples/generate.py).

## 🧪 Reproducing the paper

```bash
git clone https://github.com/youn720lee/reg-net.git
cd reg-net
python -m pip install -e .
python -m unittest discover -s tests -v
```

<details>
<summary><b>Try the pipeline without downloading a dataset</b></summary>

```bash
python examples/make_demo.py --root data/demo
python -m regnet.train --root data/demo --category washer --defect pit \
  --variant smoke --image-size 64 --pretrain-epochs 1 --epochs 2 --output output/demo
python examples/predict.py data/demo/washer/test/pit/000.png --checkpoint output/demo/classifier.pth
```

The small preset checks both stages and the frozen-generator update. For the full-size model used in the preview, follow the [washer demo](docs/experiments.md#washer-demo).

</details>

<details>
<summary><b>Data and training</b></summary>

Extract [MVTec AD](https://www.mvtec.com/research-teaching/datasets/mvtec-ad) under `data/mvtec`. Keep the original folder names.

```text
data/mvtec/hazelnut/
├── train/good/000.png
├── test/good/000.png
├── test/crack/000.png
└── ground_truth/crack/000_mask.png
```

```bash
python -m regnet.train --root data/mvtec --category hazelnut --defect crack --partition 1 \
  --imagenet --lr 0.00002
```

This trains a normal-image generator, then a binary model for `crack`. The optional `--imagenet` flag downloads torchvision weights once. Omit it to initialize ConvNeXt from scratch. This supervised few-shot protocol trains on one third of the specified defect folder. Evaluation uses the remaining defects and the normal test images.

</details>

<details>
<summary><b>Evaluation, synthesis and ablations</b></summary>

```bash
run=output/hazelnut/crack_p1_joint
python -m regnet.evaluate --root data/mvtec --checkpoint "$run/classifier.pth"

python -m pip install -e ".[metrics]"
python -m regnet.evaluate --root data/mvtec --checkpoint "$run/checkpoint.pth" \
  --generate 100 --output "$run/metrics.json"
```

| Experiment | Training option |
|---|---|
| Classifier only | `--mode baseline` |
| Train the generator separately | `--mode separate` |
| Joint training with feature averaging | `--mode mean` |
| Joint training with attention | `--mode joint` (default) |

The [experiment guide](docs/experiments.md) covers P1–P5, checkpoint reuse, resuming training, mask selection and the KID and clustered LPIPS estimators.

</details>

## 📝 Citation

```bibtex
@inproceedings{lee2024self,
  title={Self-Supervised Industrial Image Generation for Defect Recognition Under Limited Data},
  author={Lee, Younkwan},
  booktitle={2024 IEEE International Conference on Advanced Video and Signal Based Surveillance (AVSS)},
  pages={1--7},
  year={2024},
  doi={10.1109/AVSS61716.2024.10672565}
}
```

## 🙏 Acknowledgements

REG-Net builds on [MISF](https://openaccess.thecvf.com/content/CVPR2022/html/Li_MISF_Multi-Level_Interactive_Siamese_Filtering_for_High-Fidelity_Image_Inpainting_CVPR_2022_paper.html) and [ConvNeXt](https://github.com/facebookresearch/ConvNeXt). We thank the [MVTec AD](https://www.mvtec.com/research-teaching/datasets/mvtec-ad) authors. Evaluation uses [torch-fidelity](https://github.com/toshas/torch-fidelity) and [LPIPS](https://github.com/richzhang/PerceptualSimilarity). See [NOTICE](NOTICE) for attribution.
