🗓️ **Last updated:** August 4, 2025 

# **Graph Variational State-Space Model for Probabilistic Spatiotemporal Inference of Dynamic Exposure and Vulnerability for Regional Disaster Resilience Assessment**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://opensource.org/licenses/MIT)


## **1. Installation**

This code depends on [MATLAB R2025b](https://uk.mathworks.com/), [QGIS 3.40.5-Brastislava](https://www.qgis.org/en/site/forusers/download.html), or any newer versions. The MATLAB toolboxes for [Mapping](https://uk.mathworks.com/products/mapping.html), [Financial](https://uk.mathworks.com/products/finance.html), [Statistics and Machine Learning](https://uk.mathworks.com/help/stats/getting-started-12.html), and [Deep Learning](https://uk.mathworks.com/help/deeplearning/ug/deep-learning-in-matlab.html) must also be installed to enable the data import and export of GeoTIFF files (*.tif) and perform the deep learning training. Educational license is available for schools and universities.

## **2. Data**

Due to the large storage requirement (especially for the 46 countries of METEOR 2.5D), the training data (i.e., tiles) across the three case studies will be made available in the future. However, we provide the resulting maps below.

| Data Repository  | Link |
| ------------- | ------------- |
| A City-Scale Dataset of Annual Spatiotemporal Maps of Building Exposure and Physical Vulnerability in Quezon City, Philippines (2016–2030) via Graph Variational State-Space Model (GraphVSSM)  | [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.16655873.svg)](https://doi.org/10.5281/zenodo.16655873)  |
| A Local-Scale Dataset of Annual Spatiotemporal Maps of Physical Vulnerability in the Cyclone-Impacted Coastal Khurushkul Community (Bangladesh) and Mudslide-Affected Freetown (Sierra Leone) (2016–2023) via Graph Variational State-Space Model (GraphVSSM)  | [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.16656471.svg)](https://doi.org/10.5281/zenodo.16656471)  |
| METEOR 2.5D: An Open Geospatial Dataset of Spatiotemporal Evolution of Physical Vulnerability in UN-recognized Least Developed Countries (as of 2020) at Five-year Intervals, 1975-2030 (Part 1 of 2)  | [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.16608380.svg)](https://doi.org/10.5281/zenodo.16608380)  |
| METEOR 2.5D: An Open Geospatial Dataset of Spatiotemporal Evolution of Physical Vulnerability in UN-recognized Least Developed Countries (as of 2020) at Five-year Intervals, 1975-2030 (Part 2 of 2)  | [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.16695059.svg)](https://doi.org/10.5281/zenodo.16695059)  |

## **3. Code**

There are three main modules in this repository, which correspond to three case studies presented in our paper. While the training data are currently unavailable due to large storage requirement, we provide the relevant codes, scripts, and modules, so that anyone can still review the step-by-step implementation of GraphVSSM.

1. In `code\main\`:
   - `QuezonCityPHL_Train.m` - a script for training of Case Study 1.
   - `QuezonCityPHL_Infer.m` - a script for downstream inference of Case Study 1.
   - `KhurushkulBGD.m` - a script for training and inference of Case Study 2 (Khurushkul).
   - `FreetownSLE.m` - a script for training and inference of Case Study 2 (Khurushkul).
   - `METEOR25D.m` - a script for training and inference of Case Study 3 (METEOR 2.5D).
2. In `code\models\<OE/TE/OV/TV>\`:
   - `decoder<OE/TE/OV/TV>.m` - a function for decoder network
   - `encoder<OE/TE/OV/TV>.m` - a function for encoder network
   - `initializeP<OE/TE/OV/TV>.m` - a function that initializes the encoder-decoder architecture
   - `model<OE/TE/OV/TV>loss.m` - a function that computes losses
3. In `code\helper\`
   - `getWeight\` - a set of functions for computing weights for loss calculations
   - `manuscriptFigures\` - a set of functions for Figures 2 and 3 of manuscript
   - `prepInput\` - a set of functions to reorganize the structure to be suitable as inputs
   - `trainingFigs\` - a set of functions to initialize figures for training
   - `utility\` - a set of functions for various purposes like construction of grid-based adjacency matrices
4. In `gnn\`: contains the trained GraphVSSM models across the three case studies
5. In `plot\`: contains the corresponding loss plots across the three case studies

## **4. Repository Structure**
```
.
├── LICENSE
├── code
│   ├── helper
│   │   ├── getWeight
│   │   │   ├── getOVInputWeights.m
│   │   │   ├── getTEInputWeights.m
│   │   │   └── getTVInputWeights.m
│   │   ├── manuscriptFigures
│   │   │   ├── figure2.m
│   │   │   └── figure3.m
│   │   ├── prepInput
│   │   │   ├── prepareData.m
│   │   │   ├── prepareOE4TE.m
│   │   │   ├── prepareOV4TV.m
│   │   │   ├── prepareReducedAdj4OVTV.m
│   │   │   └── prepareTE4OV.m
│   │   ├── trainingFigs
│   │   │   ├── initializeOEfig.m
│   │   │   ├── initializeOVfig.m
│   │   │   ├── initializeTEfig.m
│   │   │   └── initializeTVfig.m
│   │   └── utility
│   │       ├── dataSplit.m
│   │       ├── initializeGlorot.m
│   │       ├── masked_grid_adjacency.m
│   │       ├── modelOVlossOSB.m
│   │       ├── modelOVlossSHOCK.m
│   │       ├── nanfilter2.m
│   │       ├── normalizeAdjacency.m
│   │       ├── sparse_dilate_ultra.m
│   │       └── wQReconLoss.m
│   ├── main
│   │   ├── FreetownSLE.m
│   │   ├── KhurushkulBGD.m
│   │   ├── METEOR25D.m
│   │   ├── QuezonCityPHL_Infer.m
│   │   └── QuezonCityPHL_Train.m
│   └── models
│       ├── OE
│       │   ├── decoderOE.m
│       │   ├── encoderOE.m
│       │   ├── initializePOE.m
│       │   └── modelOEloss.m
│       ├── OV
│       │   ├── decoderOV.m
│       │   ├── encoderOV.m
│       │   ├── initializePOV.m
│       │   └── modelOVloss.m
│       ├── TE
│       │   ├── decoderTE.m
│       │   ├── encoderTE.m
│       │   ├── initializePTE.m
│       │   └── modelTEloss.m
│       └── TV
│           ├── decoderTV.m
│           ├── encoderTV.m
│           ├── initializePTV.m
│           └── modelTVloss.m
├── gnn
│   ├── 1-QuezonCityPHL
│   │   ├── GraphVSSM_OEparameters.mat
│   │   ├── GraphVSSM_OVparameters.mat
│   │   ├── GraphVSSM_TEparameters.mat
│   │   └── GraphVSSM_TVparameters.mat
│   ├── 2-FreetownSLE
│   │   └── GraphVSSM_OVparameters.mat
│   ├── 2-KhurushkulBGD
│   │   └── GraphVSSM_OVparameters.mat
│   └── 3-METEOR25D
│       ├── GraphVSSM_OVparameters_AFG.mat
│       ├── GraphVSSM_OVparameters_AGO.mat
│       ├── ...
│       ├── GraphVSSM_OVparameters_YEM.mat
│       └── GraphVSSM_OVparameters_ZMB.mat
├── plot
│   ├── 1-QuezonCityPHL
│   │   ├── OE
│   │   │   ├── OE_KL_BH.fig
│   │   │   ├── OE_KL_BP.fig
│   │   │   └── OE_ReconLoss.fig
│   │   ├── OV
│   │   │   ├── OV_KL.fig
│   │   │   └── OV_ReconLoss.fig
│   │   ├── TE
│   │   │   ├── TE_KL_BH.fig
│   │   │   ├── TE_KL_BP.fig
│   │   │   ├── TE_ReconLoss_BH.fig
│   │   │   └── TE_ReconLoss_BP.fig
│   │   └── TV
│   │       ├── TV_CEL.fig
│   │       ├── TV_KL.fig
│   │       ├── TV_ReconLoss_P.fig
│   │       └── TV_ReconLoss_X.fig
│   ├── 2-FreetownSLE
│   │   ├── OV_KL.fig
│   │   └── OV_ReconLoss.fig
│   ├── 2-KhurushkulBGD
│   │   ├── OV_KL.fig
│   │   └── OV_ReconLoss.fig
│   └── 3-METEOR25D
│       ├── OV-KLloss
│       │   ├── OV_KL_AFG.fig
│       │   ├── OV_KL_AGO.fig
│       │   ├── ...
│       │   ├── OV_KL_YEM.fig
│       │   └── OV_KL_ZMB.fig
│       └── OV-Reconloss
│           ├── OV_ReconLoss_AFG.fig
│           ├── OV_ReconLoss_AGO.fig
│           ├── ...
│           ├── OV_ReconLoss_YEM.fig
│           └── OV_ReconLoss_ZMB.fig
└── README.md
```