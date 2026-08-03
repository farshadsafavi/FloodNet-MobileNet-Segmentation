# FloodNet MobileNetV2/V3 Segmentation

Reusable PyTorch reimplementations of the two real-time semantic-segmentation configurations introduced in our 2021 IEEE Big Data paper:

> F. Safavi, T. Chowdhury, and M. Rahnemoonfar, “Comparative Study Between Real-Time and Non-Real-Time Segmentation Models on Flooding Events,” *2021 IEEE International Conference on Big Data (Big Data)*, 2021. https://doi.org/10.1109/BigData52589.2021.9671314

- **UMBV2:** U-Net decoder with a MobileNetV2 encoder
- **UMBV3:** U-Net decoder with a MobileNetV3-Small encoder

This is a clean **reimplementation based on the paper**, not an archival copy of the original training code. Exact reproduction of published numbers may depend on the original software versions, split, preprocessing, initialization, and hardware.

The UMBV2 and UMBV3 models were also included in our larger 2023 benchmark of real-time segmentation networks. That study additionally evaluates SegFormer and other real-time architectures. The companion SegFormer repository is:

> [FloodNet-SegFormer-RealTime](https://github.com/farshadsafavi/FloodNet-SegFormer-RealTime)

## Installation

```bash
pip install -r requirements.txt
```

Download FloodNet separately and arrange the semantic-segmentation images and labels as follows:

```text
FloodNet/
├── images/
│   └── 0001.jpg
└── masks/
    └── 0001_lab.png
```

The code expects integer masks with class IDs 0–9. Masks are resized with nearest-neighbor interpolation.

## Training

```bash
# MobileNetV2 + U-Net
python floodnet_mobilenet.py --image-dir /path/to/images --mask-dir /path/to/masks \
  --architecture umbv2 --output-dir outputs/umbv2

# MobileNetV3-Small + U-Net
python floodnet_mobilenet.py --image-dir /path/to/images --mask-dir /path/to/masks \
  --architecture umbv3 --output-dir outputs/umbv3
```

Each run saves `config.json`, `split.json`, `history.json`, and the best validation checkpoint (`best.pt`). See `mobilenet_quickstart.ipynb` for a concise Python example.

## Citation

```bibtex
@inproceedings{safavi2021comparative,
  author    = {Farshad Safavi and Tashnim Chowdhury and Maryam Rahnemoonfar},
  title     = {Comparative Study Between Real-Time and Non-Real-Time Segmentation Models on Flooding Events},
  booktitle = {2021 IEEE International Conference on Big Data (Big Data)},
  year      = {2021},
  doi       = {10.1109/BigData52589.2021.9671314}
}
```

The same MobileNet models also appear in the extended real-time benchmark:

```bibtex
@article{safavi2023comparative,
  author  = {Farshad Safavi and Maryam Rahnemoonfar},
  title   = {Comparative Study of Real-Time Semantic Segmentation Networks in Aerial Images During Flooding Events},
  journal = {IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing},
  year    = {2023},
  doi     = {10.1109/JSTARS.2022.3219724}
}
```

If you use only the MobileNetV2/V3 implementation, cite the 2021 paper. If you use this code as part of the wider real-time model comparison, cite both papers.

Before publishing, choose a repository license.
