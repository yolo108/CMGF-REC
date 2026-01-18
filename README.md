# CMGF-REC

Official implementation of the paper **"Cross-Modal Gated Fusion for Referring Expression Comprehension"**.

## Introduction

Referring Expression Comprehension (REC) aims to localize a specific region in an image based on a natural language description.  
In this work, we propose a novel **Cross-Modal Gated Fusion (CMGF)** module to effectively integrate linguistic and visual features.

## Datasets

This project supports standard REC benchmarks: **RefCOCO**, **RefCOCO+**, and **RefCOCOg**.

### Directory Structure

Please organize your dataset directory as follows to match the configuration:

```
CMGF-REC/
|-- configs/
|-- lib/
|-- tools/
|-- data/
    |-- glove/
    |   |-- glove.6B.300d.txt
    |   |-- glove.840B.300d.txt
    |-- images/
    |   |-- train2014/       <-- MS COCO 2014 Train images
    |   |-- val2014/         <-- MS COCO 2014 Val images
    |-- rec/                 <-- Annotations (JSON files)
    |   |-- refcoco.json
    |   |-- refcoco+.json
    |   |-- refcocog.json
    |-- weights/
        |-- cspdarknet_coco.pth
```

## Dataset Instructions

- **Images**: Download [MS COCO 2014](https://cocodataset.org/#home) (`train2014` and `val2014`) and extract them to `data/images/`.
- **Annotations**: Place the standard REC JSON files in `data/rec/`.
- **GloVe**: Download [GloVe embeddings](https://nlp.stanford.edu/projects/glove/) and place them in `data/glove/`.
- **Weights**: Download the pretrained backbone (`cspdarknet_coco.pth`) from [SimREC Data Prep](https://github.com/luogen1996/SimREC/blob/main/DATA_PRE_README.md) and place it in `data/weights/`.

## Environment Installation

The code is developed and tested with **Python 3.8+**, **PyTorch 2.1.2**, and **CUDA 12.1**.

### 1. Clone the repository:

```bash
git clone https://github.com/yolo108/CMGF-REC.git
cd CMGF-REC
```
### 2. Install dependencies

```bash
pip install -r requirements.txt
```
### 3. Download spaCy language model

Required for linguistic feature extraction:

`python -m spacy download en_core_web_lg`

## Training and Evaluation

### 1. Training

To train the model on the RefCOCO dataset using the default configuration:

**Single GPU**
```bash
    python tools/train.py --config configs/refcoco_config.py
```
**Multi-GPU (Distributed Data Parallel)**  
To train on 2 GPUs:
```bash
    python -m torch.distributed.launch --nproc_per_node=2 tools/train.py --config configs/refcoco_config.py
```
### 2. Evaluation

To evaluate a pretrained model on the validation set:
```bash
    python tools/eval.py --config configs/refcoco_config.py --eval-weights ./output/default/det_best_model.pth
```



## License

This project is released under the [MIT License](https://opensource.org/licenses/MIT).

## Acknowledgement

Thanks a lot for the nicely organized code from the following repos:

- [SimREC](https://github.com/luogen1996/SimREC)
- [CREC](https://github.com/Glacier0012/CREC)