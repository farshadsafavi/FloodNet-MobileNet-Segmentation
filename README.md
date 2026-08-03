# FloodNet MobileNet: Real-Time and Efficient UAV Segmentation on Edge Devices

[![Paper](https://img.shields.io/badge/IEEE%20Big%20Data-Paper-00629B?logo=ieee)](https://doi.org/10.1109/BigData52589.2021.9671314)
[![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

UMBV2 and UMBV3 follow a lightweight **U-Net encoder–decoder architecture**. The encoder extracts hierarchical features at multiple spatial resolutions, while the decoder progressively upsamples these features to generate a full-resolution semantic-segmentation map. Skip connections transfer features from the encoder stages to the corresponding decoder stages, helping preserve spatial details and object boundaries.

- **UMBV2** uses MobileNetV2 inverted residual MBConv blocks with depthwise-separable convolutions.
- **UMBV3** uses MobileNetV3-Small MBConv blocks with squeeze-and-excitation attention and hardware-aware activation functions.
- Features extracted at approximately **1/2, 1/4, 1/8, and 1/16** of the input resolution support multiscale reconstruction in the U-Net decoder.

These lightweight blocks reduce parameters and computation compared with conventional convolutions, making the architectures promising for further optimization and deployment on UAV and edge platforms.
The models were introduced in:

> **Comparative Study Between Real-Time and Non-Real-Time Segmentation Models on Flooding Events**  
> Farshad Safavi, Tashnim Chowdhury, and Maryam Rahnemoonfar  
> *2021 IEEE International Conference on Big Data*, 2021  
> [Read the paper](https://doi.org/10.1109/BigData52589.2021.9671314) · [Citation](#citation)

> [!NOTE]
> This repository is a clean reimplementation based on the published paper. It is not an archival copy of the original training environment. Exact reproduction of the published results may depend on the original dataset split, preprocessing, initialization, software versions, and hardware.

## Model architecture

<p align="center">
  <img src="assets/test13.png"
       width="850"
       alt="U-Net architecture with MobileNetV2, MobileNetV3, or EfficientNet encoders and MBConv blocks">
</p>

## Highlights

- Provides U-Net implementations with **MobileNetV2** and **MobileNetV3-Small** encoders.
- Supports training, validation, checkpointing, and dataset-level segmentation metrics.
- Saves the experimental configuration, dataset split, training history, and best validation checkpoint.
- Includes a compact [quick-start notebook](mobilenet_quickstart.ipynb).
- Uses lightweight encoders intended for efficient real-time semantic segmentation.
- UMBV3’s compact architecture makes it a promising candidate for further optimization and deployment on resource-constrained UAV and edge platforms.

## Real-time segmentation demo

<p align="center">
  <b>UMBV3 semantic-segmentation prediction on post-flood UAV footage</b>
</p>

<p align="center">
  <img src="assets/video_mobilenetv3.gif"
       width="600"
       alt="UMBV3 semantic-segmentation prediction on post-flood UAV footage">
</p>

## FloodNet dataset

This implementation uses **FloodNet**, a high-resolution UAV imagery dataset collected after Hurricane Harvey for post-flood scene understanding.

The semantic-segmentation annotations contain **nine object classes plus background**, represented by ten label IDs:

| ID | Class | ID | Class |
|---:|---|---:|---|
| 0 | Background | 5 | Water |
| 1 | Flooded building | 6 | Tree |
| 2 | Non-flooded building | 7 | Vehicle |
| 3 | Flooded road | 8 | Pool |
| 4 | Non-flooded road | 9 | Grass |

The dataset is not redistributed in this repository. Download it from the [official FloodNet repository](https://github.com/BinaLab/FloodNet-Supervised_v1.0).

Organize the semantic-segmentation images and masks as follows:

```text
FloodNet/
├── images/
│   ├── 0001.jpg
│   └── ...
└── masks/
    ├── 0001_lab.png
    └── ...
```

The implementation expects integer masks with class IDs from 0 to 9. Masks are resized using nearest-neighbor interpolation to preserve their class labels.

## Published model comparison

The following results were reported in the 2021 paper. They are provided as reference benchmarks and are **not presented as newly reproduced results from this cleaned implementation**.

| Model | mIoU ↑ | Parameters ↓ | MACs ↓ | Inference time ↓ |
|---|---:|---:|---:|---:|
| UMBV2 | 55.9% | 6.63M | 26.2G | **9.91 ms** |
| **UMBV3** | **59.3%** | **2.88M** | **19.2G** | 9.94 ms |

Compared with UMBV2, UMBV3:

- Improved mIoU by **3.4 percentage points**
- Reduced the parameter count by approximately **56.6%**
- Reduced MACs by approximately **26.7%**
- Maintained nearly identical inference latency

UMBV3 therefore provides the stronger accuracy–efficiency balance of the two lightweight models.

> **Evaluation note:** The reported inference times were measured on an NVIDIA GeForce RTX 3090. Performance on embedded devices and onboard UAV computers will depend on the hardware, inference framework, precision, input resolution, and model optimization. Edge-device performance has not been established by these measurements alone.

## Installation

Clone the repository and create a Python environment:

```bash
git clone https://github.com/farshadsafavi/FloodNet-MobileNet-Segmentation.git
cd FloodNet-MobileNet-Segmentation

python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Training

Train UMBV2:

```bash
python floodnet_mobilenet.py \
  --image-dir /path/to/FloodNet/images \
  --mask-dir /path/to/FloodNet/masks \
  --architecture umbv2 \
  --output-dir outputs/umbv2
```

Train UMBV3:

```bash
python floodnet_mobilenet.py \
  --image-dir /path/to/FloodNet/images \
  --mask-dir /path/to/FloodNet/masks \
  --architecture umbv3 \
  --output-dir outputs/umbv3
```

Run the following command to view all available options:

```bash
python floodnet_mobilenet.py --help
```

Each experiment saves:

```text
output-directory/
├── best.pt
├── config.json
├── history.json
└── split.json
```

## Quick-start notebook

The [MobileNet quick-start notebook](mobilenet_quickstart.ipynb) provides a concise interactive example for understanding and adapting the models before launching a complete experiment.

## Repository structure

```text
FloodNet-MobileNet-Segmentation/
├── CITATION.cff
├── LICENSE
├── README.md
├── floodnet_mobilenet.py
├── mobilenet_quickstart.ipynb
└── requirements.txt
```

## Companion repository

The SegFormer models evaluated in the extended 2023 real-time benchmark are available in:

> [FloodNet-SegFormer-RealTime](https://github.com/farshadsafavi/FloodNet-SegFormer-RealTime)

## Citation

If you use the MobileNetV2 or MobileNetV3 implementation, please cite the 2021 paper:

```bibtex
@inproceedings{safavi2021comparative,
  author    = {Farshad Safavi and Tashnim Chowdhury and Maryam Rahnemoonfar},
  title     = {Comparative Study Between Real-Time and Non-Real-Time Segmentation Models on Flooding Events},
  booktitle = {2021 IEEE International Conference on Big Data (Big Data)},
  year      = {2021},
  doi       = {10.1109/BigData52589.2021.9671314}
}
```

The models were also included in the extended 2023 benchmark:

```bibtex
@article{safavi2023comparative,
  author  = {Farshad Safavi and Maryam Rahnemoonfar},
  title   = {Comparative Study of Real-Time Semantic Segmentation Networks in Aerial Images During Flooding Events},
  journal = {IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing},
  volume  = {16},
  pages   = {15--31},
  year    = {2023},
  doi     = {10.1109/JSTARS.2022.3219724}
}
```

If you use the FloodNet dataset, please also cite its original publication:

GitHub also provides a **Cite this repository** option using [CITATION.cff](CITATION.cff).

## Acknowledgments

This repository uses the **FloodNet dataset**. The dataset and usage instructions are available from the [official FloodNet repository](https://github.com/BinaLab/FloodNet-Supervised_v1.0).

## License

The source code in this repository is available under the [MIT License](LICENSE).

The FloodNet dataset, published papers, pretrained weights, and third-party components remain subject to their respective licenses and terms of use.
