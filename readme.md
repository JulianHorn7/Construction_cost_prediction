## Dependencies
```bash
pip install numpy pandas matplotlib seaborn rasterio scikit-learn torch tqdm tabpfn
```

## TabPFN Authentication
TabPFN requires a one-time license acceptance before use:
1. Register at https://ux.priorlabs.ai and accept the license
2. Copy your API key from https://ux.priorlabs.ai/account
3. Add the following before any imports:
   import os
   os.environ["TABPFN_TOKEN"] = "your-api-key"

# Datasets
Can be installed from the data slide on Solafunes competition site, both the training and the evaluation data consist of 17gb of data each.

## How To Run
Open the notebook and run all cells in order. The notebook is 
structured as follows

- EDA
- Feature Engineering NDVI, NDBI, VIIRS extraction (group)
- Personal implementations
- Model Selection
- Submission file creation

# Output
Running the full notebook produces `submission_final.csv` containing 
predicted construction costs for the evaluation set.

# Competition overview
# Construction-cost prediction:
This task focuses on predicting construction cost per square meter using a combination of economic data and sattelite data.
The goal of the project is to create a machine learning model that can estimate costs accurately given new economic data and satelite images. The datasets include information about GDP, inflation, infrastructure access (airports and highways), environmental risks, as well as satelite data from sources like sentinel-2 and VIIRS. These images gives information about land use, developments, vegetation and activity levels, all giving inside to how the landscape looks.

# Julian's implementation of ImpliSat
This implementation adapts ImpliSat which is a framework for compressing Sentinel-2 multispectral satellite images using Implicit Neural Representations (INR). The core idea is to train a small neural network to map spatial coordinates (x, y) to pixel values, compressing the image into network weights. The key contribution is a hypernetwork-based Fourier modulation technique that conditions the backbone's weights on band resolution (η ∈ {10, 20, 60}) and band identity (ψ), ensuring each spectral band is represented with frequency characteristics appropriate to its GSD.

Rather than using ImpliSat for compression, we adapted it here as a scene complexity feature extractor. We fit a 4×4 patch grid across each image and a per-patch PSNR is computed, yielding mean, std, min and max per band across three GSD tiers (B2, B5, B1), 12 features per location. The hypothesis is that scenes that are harder to compress are more spatially complex, and that this complexity correlates with construction costs. Features are computed at the location level (125 locations rather than 1024 observations, where only the last observation is used for each location). Due to CPU constraints the architecture is reduced from the paper's n=256, m=32 and 10,000 iterations to n=32, m=8 and 50 iterations.

# What was also attempted
My initial approach was to use the trained weight vectors (W_alpha, W_beta) as scene embeddings and reduce them via dimensionality reduction like PCA. This failed, or the PCA explained only 14.1% of the variance, which is not really informative. I believe this happened because the noise from initialization dominated the learned scene features, which was likely caused by the smaller architecture implementation. Therefore I decided to abandon this in favour of the PSNR approach. Given more time and more computational power this could potentially have been a better approach. 

# Endre's NAM implementation

This project implements a Neural Additive Model (NAM) for regression, where the prediction is expressed as a sum of neural networks for each feature. Each input feature is modeled by a small neural network, allowing the model to capture non-linear relationships while maintaining interpretability.

Each feature is passed through a two-layer MLP with 64 hidden units and ReLU activations. The final prediction is obtained by summing all neural networks with a global bias term.

The model is trained using Adam optimizer with mean squared error loss, using mini-batches over multiple epochs. Hyperparameters are tuned using 5-fold cross-validation, with the best model selected based on RMSLE.

Experiments with exponential units (EXU) resulted in unstable training, so the final model uses ReLU activations for more stable and consistent performance.