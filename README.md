# HUM4D: Processing and Visualization Tools
Code repository for the paper:  
**A Dataset and Evaluation for Complex 4D Markerless Human Motion Capture**  
[Yeeun Park](https://parkyeeun23.github.io/ParkYeeun23/), [Miqdad Naduthodi](https://github.com/MiqdadN), [Suryansh Kumar](https://suryanshkumar.com/)

![teaser](assets/teaser.jpg)

This repository contains the code used in the HUM4D pipeline. 

## Installation and Setup
First, clone the repo. Then create a clean Python environment, install the dependencies, and activate the environment:

```bash
git clone https://github.com/ParkYeeun23/hum4d-processing.git
cd hum4d-processing
conda create --name hum4d python=3.10
conda activate hum4d
pip install -r requirements.txt
```

Besides these packages, you will also need the **SMPL** model files. These are **not distributed** with this repository. Please obtain the required SMPL assets from the official source and place them in the path expected by the scripts.


## Export FBX animation to SMPL PKL
The export script converts FBX animation sequences into SMPL-style PKL files containing pose and translation data. This is the preprocessing step used to move from animation exports to a compact format suitable for downstream rendering and analysis.

**Important:** this script uses Autodesk Maya APIs and must be run inside a Maya Python environment.

```bash
python scripts/export/fbx_to_smpl_pkl.py
```

## Render PKL motions to MP4
The rendering script reconstructs the SMPL mesh from PKL motion files and renders each sequence to MP4. This is useful for visual inspection, quick debugging, and creating motion videos for presentations or supplementary material.

```bash
python scripts/render/render_smpl_mp4.py
```

## Data and Assets
This repository does **not** include:
- the full HUM4D dataset,
- SMPL model files,
- large rendered videos,
- private or restricted annotations.

## Citation
```bibtex
@inproceedings{park2026hum4d,
title={A Dataset and Evaluation for Complex 4D Markerless Human Motion Capture},
author={Park, Yeeun and Naduthodi, Miqdad and Kumar, Suryansh},
booktitle={Proceedings of the IEEE/CVF conference on computer vision and pattern recognition (CVPR)},
year={2026}
}
```

