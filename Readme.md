1. Data preprocessing
2. Create seperate python environment so that the project has its own packages
python -m pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install numpy pandas scikit-learn opencv-python matplotlib pillow

# To activate the environment:

C:\venvs\plantdg\Scripts\activate

# Plant Disease Recognition (Rice, Cotton, Groundnut)

This project trains a deep learning model to recognise leaf diseases in rice, cotton and groundnut (16 classes). Models are trained on one group of public datasets and tested on completely different datasets, to check how well they work on photos they have never seen (domain generalization). We compared traditional augmentation, GAN and conditional GAN augmentation and three CNN models, studied why models fail on new datasets, and packaged the best model with a photo-quality check as a module for an app.

**Deployed model:** pooled v2 (EfficientNet-B0, trained on internal + external + Paddy Doctor data) with a photo-quality gate, in `models\pooled_v2`. On valid close-up photos from new sources it is correct for about 78% of cotton and 73% of groundnut photos, or 86% and 81% when the user selects the crop. Rice is experimental.

---

## Technologies used and why

**Python 3.12** is the programming language for the whole project, because almost all deep learning tools are built for Python.

**Virtual environment (venv)** keeps this project's packages separate from the rest of the computer. We used it instead of Anaconda because the Anaconda installation only had a CPU version of PyTorch.

**PyTorch with CUDA 12.8** is the deep learning framework used to build, train and run all models. The CUDA build uses the NVIDIA RTX 4090 GPU, which makes training many times faster.

**torchvision** provides the pre-trained models and basic image augmentation functions.

**ResNet-50, EfficientNet-B0 and MobileNetV3** are the three CNN models we compared. All start with ImageNet weights (transfer learning) and are fine-tuned on our data. EfficientNet-B0 was chosen for deployment because it is as accurate as ResNet-50 but six times smaller.

**MobileNetV3-Small** is used for the photo-quality gate, a small extra model that checks whether a photo is a close-up of a leaf or a far-away field view.

**GAN and conditional GAN (written in PyTorch)** generate artificial leaf images, to test whether synthetic data helps.

**NumPy, pandas and scikit-learn** are used for calculations, result tables and evaluation metrics (accuracy, macro-F1, confusion matrices).

**Pillow (PIL) and matplotlib** are used to open, resize and save images and to draw graphs, previews and heatmaps.

**Grad-CAM** shows which part of an image the model looked at. We used it to check whether the model looks at the disease spots or at the background.

**dHash (perceptual hashing)** turns each image into a 64-bit fingerprint so near-identical images can be found quickly. We made it flip- and rotation-invariant and used it to remove duplicates and check for data leakage.

**VS Code, Command Prompt and a Kaggle Notebook** were used to write and run the code. The Kaggle Notebook was used to extract only the needed part of the very large COT-AD dataset.

---

## Datasets

We used nine public datasets in three groups.

**Internal (training):** cotton from Ripon et al. (Mendeley), groundnut from Sasmal et al. (West Bengal, Mendeley), rice from Kaggle user anshulm257. 16 classes, 6,642 images after cleaning.

**External (first unseen test, later added to training for the pooled models):** groundnut from Aishwarya and Reddy (Koppal, Karnataka), rice from Sethy et al. (Odisha) with healthy rice probably from RiceLeafBD, cotton from Kaggle. 10 classes, 13,539 images (6,788 distinct photos).

**Third (final independent test):** rice from Paddy Doctor (Tamil Nadu), cotton from COT-AD DSLR leaf images (IIT Gandhinagar team), groundnut from a Kenya dataset on Zenodo. 7,548 images, stored as `dataset\third_dataset\<Crop>\<Disease>`.

Six training classes do not exist in the external set: cotton Alternaria and Verticillium, groundnut Alternaria and Rosette, rice Leaf Scald and Sheath Blight.

---

## Files we created and why

### Project root

**check_duplicates.py** checks how many validation images have a near-identical copy in the training set. It found 150, so the validation score was too optimistic.

**group_split.py** creates a training/validation split where all copies of the same photo stay on the same side, so copies cannot leak into validation.

### src

**prepare_data.py** cleans and organises the raw data: standard class names, duplicate removal, removal of test images that copy training images, resizing to 256×256 and the split files.

### src\traditional_augumentation

**common.py** contains everything shared by the classifier experiments: data loading, the augmentation methods (baseline, traditional and tradv2 with background swap), the training loop, early stopping and all metrics. It makes the three models directly comparable.

**train_resnet50.py, train_efficientnet.py, train_mobilenetv3.py** each define one model and start training with the shared code.

**preveiw_augumentations.py** saves a picture of augmented images, to check visually that augmentation keeps the disease spots and looks realistic.

**compare_results.py** collects the results of all runs into one summary table and chart.

**diagnose_external.py** shows the score of each class on the external dataset and where wrong predictions go.

### src\gan_augumentation

**gan_common.py** contains the shared GAN building blocks: generator, discriminator, weight initialisation and DiffAugment.

**train_gan.py** trains one GAN per disease class.

**train_cgan.py** trains one conditional GAN that can generate any class.

**generate_gan.py** generates synthetic images and keeps only good ones (recognised by classifiers and with a realistic lesion area).

**train_with_synthetic.py** trains the classifiers on real plus synthetic images.

### src\deploy

**select_best_model.py** picks the best forward-direction model, packages it into `models\final` and re-tests it to confirm the package works.

**plant_disease_model.py** is the module for the app. It predicts the disease, gives a confidence and the top three guesses, marks uncertain results, accepts a crop hint, runs the photo-quality gate and draws Grad-CAM heatmaps.

**evaluate_uncertainity.py** measures how accuracy changes with the confidence threshold and with the crop hint.

**cam_grid.py** makes Grad-CAM pictures of correct and wrong predictions for the final model; **cam_grid_pooled.py** does the same for the pooled model on its validation images.

**dedup_external.py** finds hidden copies (flipped, rotated or shifted) inside the external set and re-tests the model on distinct photos only.

**rescore_unique.py** re-tests all 63 trained models on distinct external photos.

**check_leakage.py** checks with flip-proof hashing whether validation or test images have copies in the training set.

**cross_dataset.py** trains the reverse model (external → internal) and the pooled model (internal + external), with tradv2 for lab images.

**package_pooled.py** packages the best pooled model into `models\pooled` and verifies it.

**test_third_dataset.py** tests the final and pooled models on the independent third dataset, after an overlap check.

**diagnose_rice.py** investigates why rice fails on Paddy Doctor, with a tiling test and Grad-CAM.

**rice_loso.py** runs leave-one-source-out tests for rice: train on two rice sources, test on the third.

**train_photo_gate.py** trains the photo-quality gate (blur, brightness and close-up vs field-view check) and copies it into the model folders.

**eval_gate_confidence.py** measures accuracy in real use: with the photo gate, with confidence and with the crop hint.

**train_pooled_v2.py** trains pooled v2 (internal + external + Paddy Doctor rice), packages it into `models\pooled_v2` with the photo gate, and tests it on the independent cotton and groundnut data.

---

## Folders

**dataset** stores the raw data; **dataset\third_dataset** the independent test set.
**processed** stores the cleaned 256×256 images.
**splits** stores the image lists for training, validation and test; **splits\dedup** the duplicate groups (external and Paddy Doctor).
**synthetic** stores the filtered GAN and cGAN images.
**runs** stores all experiments, results, charts and reports (`traditional_augmentation`, `gan_models`, `final_model`, `cross_dataset`, `third_dataset`, `rice_loso`, `pooled_v2`).
**models** stores the packaged models: `final` (forward model), `pooled`, `pooled_v2` (deployed) and `photo_gate`.

---

## How to use the deployed model

Hand over the folder `models\pooled_v2` (it has its own developer README). In Python:

```python
from plant_disease_model import PlantDiseaseModel

model = PlantDiseaseModel("models/pooled_v2")
result = model.predict("leaf.jpg", crop="Cotton")   # "Rice", "Cotton" or "Groundnut"
```

The result contains the disease, the confidence, the top three guesses, `uncertain`, and `retake` with a message for the farmer when the photo is blurry, too dark or too far away. In the app, the farmer selects the crop, takes a close-up of one affected leaf, and rice results are shown as preliminary.

---

## Experiments and results

All classifier scores are **macro-F1** (mean ± standard deviation over 3 seeds) unless stated otherwise. "In-domain" means validation photos from the training sources; "unseen" means a dataset the model never trained on.

### 1. Data splits

| Experiment | Train (images) | Validation (images) | Test (images) |
|---|---|---|---|
| Main study (forward), 16 classes | Internal 5,646 | Internal 996 | External 13,539 (6,788 distinct) |
| Reverse, 10 classes | External 11,472 | External 2,067 | Internal 4,379 (10 shared classes) |
| Pooled, 16 classes | Internal 5,646 + external 11,472 = 17,118 | 996 + 2,067 = 3,063 | Third dataset 7,295 clean |
| Pooled v2, 16 classes | 5,646 + 11,472 + Paddy Doctor 4,201 = 21,319 | 996 + 2,067 + 745 = 3,808 | COT-AD 2,035 + Kenya 323 clean |
| Rice LOSO, test Kaggle | External 3,092 + Paddy Doctor 4,201 | 1,317 | Kaggle 2,542 |
| Rice LOSO, test external | Kaggle 2,160 + Paddy Doctor 4,201 | 1,127 | External rice 3,664 |
| Rice LOSO, test Paddy Doctor | Kaggle 2,160 + external 3,092 | 954 | Paddy Doctor 4,946 |
| Photo-quality gate | 9,000 close-ups + 4,201 field views | 2,870 + 745 | COT-AD 2,089 and Kenya 513 (acceptance) |

Internal: group-aware split. External and Paddy Doctor: 85% / 15% by duplicate group, stratified by class, fixed split seed 12345. Third dataset: images with a near-copy in our data removed (7,548 → 7,295).

### 2. Accuracy at each stage

| Stage | Model | Evaluated on | Accuracy | Macro-F1 |
|---|---|---|---|---|
| 1. Baseline (no augmentation) | EfficientNet-B0 | External, unseen | 52.4% | 0.380 |
| 2. Traditional augmentation | EfficientNet-B0 | External, unseen | 59.1% | 0.449 |
| 3. Tradv2 (background swap) | EfficientNet-B0 | External, unseen | 64.4% | 0.533 |
| 4. Tradv2 + GAN images | EfficientNet-B0 | External, unseen | 63.9% | 0.513 |
| 5. Tradv2 + cGAN images | EfficientNet-B0 | External, unseen | 62.9% | 0.506 |
| 6. Final model, confident answers only (≥ 0.5) | Tradv2 EfficientNet-B0 | External, 67.7% of images | 75.7% | 0.602 |
| 7. Reverse direction | EfficientNet-B0 trained on external | Internal, 10 shared classes | 49.6% | 0.459 |
| 8. Pooled | Internal + external | Validation, in-domain | 96.1% | 0.955 |
| 9. Third dataset, forward model | Final model | COT-AD, Kenya, Paddy Doctor | 33.3% | 0.231 |
| 10. Third dataset, pooled model | Pooled | COT-AD, Kenya, Paddy Doctor | 48.8% | 0.474 |
| 11. Rice leave-one-source-out (mean of 3 folds) | Two rice sources | Third rice source, unseen | 44.4% | 0.346 |
| 12. Pooled + photo gate | Pooled | Valid cotton + groundnut photos, unseen | 74.8% (83.2% with crop hint) | 0.687 |
| 13. Pooled v2, in-domain | Pooled v2 | Validation, in-domain | 97.0% | 0.968 |
| 14. Pooled v2 + photo gate (deployed) | Pooled v2 | Valid cotton + groundnut photos, unseen | 77.4% (85.7% with crop hint) | 0.700 |

Stages 13–14 use one seed; the others are means over 3 seeds (stages 9, 10, 12 use the packaged models).

### 3. Main study: augmentation × model (trained on internal, tested on external)

| Augmentation | Model | Internal val F1 | External F1 (all images) | External F1 (distinct photos) | External accuracy |
|---|---|---|---|---|---|
| Baseline | ResNet-50 | 0.984 | 0.406 ± 0.067 | 0.388 ± 0.060 | 47.4% |
| Baseline | EfficientNet-B0 | 0.983 | 0.380 ± 0.006 | 0.370 ± 0.003 | 52.4% |
| Baseline | MobileNetV3 | 0.984 | 0.317 ± 0.021 | 0.326 ± 0.021 | 44.1% |
| GAN | ResNet-50 | 0.984 | 0.389 ± 0.038 | 0.363 ± 0.036 | 46.9% |
| GAN | EfficientNet-B0 | 0.978 | 0.396 ± 0.008 | 0.387 ± 0.005 | 56.9% |
| GAN | MobileNetV3 | 0.983 | 0.311 ± 0.007 | 0.313 ± 0.010 | 44.1% |
| cGAN | ResNet-50 | 0.984 | 0.346 ± 0.018 | 0.341 ± 0.023 | 43.3% |
| cGAN | EfficientNet-B0 | 0.980 | 0.380 ± 0.011 | 0.368 ± 0.013 | 55.8% |
| cGAN | MobileNetV3 | 0.983 | 0.295 ± 0.013 | 0.311 ± 0.011 | 42.6% |
| Traditional | ResNet-50 | 0.989 | 0.460 ± 0.015 | 0.420 ± 0.027 | 55.9% |
| Traditional | EfficientNet-B0 | 0.983 | 0.449 ± 0.006 | 0.431 ± 0.008 | 59.1% |
| Traditional | MobileNetV3 | 0.989 | 0.409 ± 0.006 | 0.412 ± 0.007 | 56.1% |
| **Tradv2** | ResNet-50 | 0.987 | 0.521 ± 0.016 | **0.527 ± 0.006** | 63.9% |
| **Tradv2** | **EfficientNet-B0** | 0.981 | **0.533 ± 0.006** | 0.521 ± 0.006 | **64.4%** |
| Tradv2 | MobileNetV3 | 0.988 | 0.455 ± 0.007 | 0.490 ± 0.014 | 60.8% |
| Tradv2 + GAN | ResNet-50 | 0.985 | 0.515 ± 0.005 | 0.512 ± 0.011 | 62.4% |
| Tradv2 + GAN | EfficientNet-B0 | 0.977 | 0.513 ± 0.011 | 0.511 ± 0.005 | 63.9% |
| Tradv2 + GAN | MobileNetV3 | 0.980 | 0.436 ± 0.020 | 0.464 ± 0.020 | 59.2% |
| Tradv2 + cGAN | ResNet-50 | 0.983 | 0.500 ± 0.003 | 0.500 ± 0.013 | 62.0% |
| Tradv2 + cGAN | EfficientNet-B0 | 0.975 | 0.506 ± 0.009 | 0.505 ± 0.007 | 62.9% |
| Tradv2 + cGAN | MobileNetV3 | 0.981 | 0.447 ± 0.008 | 0.485 ± 0.011 | 61.8% |

Tradv2 is the best augmentation for every model; adding GAN or cGAN images lowers it. The ranking on distinct photos is almost the same (Spearman ρ = 0.977).

### 4. Augmentation effect per crop (EfficientNet-B0)

| Augmentation | External F1 | Cotton F1 | Groundnut F1 | Rice F1 | Cross-crop error |
|---|---|---|---|---|---|
| Baseline | 0.380 | 0.172 | 0.751 | 0.369 | 20.4% |
| GAN | 0.396 | 0.161 | 0.798 | 0.347 | 15.5% |
| cGAN | 0.380 | 0.153 | 0.790 | 0.330 | 16.1% |
| Traditional | 0.449 | 0.263 | 0.798 | 0.424 | 14.3% |
| **Tradv2** | **0.533** | **0.426** | **0.822** | **0.448** | **8.1%** |
| Tradv2 + GAN | 0.513 | 0.369 | 0.826 | 0.440 | 8.8% |
| Tradv2 + cGAN | 0.506 | 0.356 | 0.812 | 0.443 | 9.2% |

### 5. Final forward model (`models\final`)

| Item | Value |
|---|---|
| Model | EfficientNet-B0 + Tradv2, seed 0 |
| Internal val F1 | 0.982 |
| External F1 / accuracy | 0.528 / 63.9% |
| External F1 on distinct photos | 0.520 (95% CI 0.499–0.539) |
| Confidence ≥ 0.5 | 67.7% of images answered, 75.7% accuracy |
| With crop hint | F1 0.593 (cotton accuracy 32.8% → 55.9%) |

### 6. Cross-dataset experiments (EfficientNet-B0)

| Experiment | Trained on | Tested on | Macro-F1 | Accuracy |
|---|---|---|---|---|
| Forward, traditional | Internal | External | 0.449 ± 0.006 | 59.1% |
| Forward, tradv2 | Internal | External | 0.533 ± 0.006 | 64.4% |
| Reverse | External | Internal (10 shared classes) | 0.459 ± 0.013 | 49.6% |
| Pooled | Internal + 85% external | Validation (in-domain) | 0.955 ± 0.004 | 96.1% |
| Pooled v2 | Internal + external + Paddy Doctor | Validation (in-domain) | 0.968 (1 seed) | 97.0% |

| Class (recall on the other dataset) | Forward (Tradv2) | Reverse | Pooled (external val) |
|---|---|---|---|
| Cotton Fusarium Wilt | 0.5% | 2.4% | 87–92% |
| Rice Leaf Blast | 18–22% | 20% | 98–100% |
| Rice Bacterial Leaf Blight | 1% | 63% | 50–61% |
| Rice Brown Spot | 85–87% | 24% | 97–98% |
| Cotton Healthy | 51–61% | 100% | 100% |

Fusarium Wilt and Leaf Blast fail in both directions but work once both datasets are in training: the sources define these diseases differently.

### 7. Independent third dataset (no gate, no crop hint)

| Third dataset (clean images) | n | Final model F1 | Final model acc | Pooled model F1 | Pooled model acc |
|---|---|---|---|---|---|
| Cotton – COT-AD | 2,035 | 0.360 | 25.4% | **0.834** | **75.5%** |
| Groundnut – Kenya | 323 | 0.552 | 46.4% | **0.742** | **72.8%** |
| Rice – Paddy Doctor | 4,937 | 0.167 | 35.7% | 0.154 | 36.2% |
| **All** | 7,295 | 0.231 | 33.3% | **0.474** | **48.8%** |
| All, with crop hint | 7,295 | 0.400 | 38.8% | **0.546** | **51.5%** |

Almost all diseased Paddy Doctor images were predicted Healthy: its photos show whole canopies with small lesions, while all rice training images are single-leaf close-ups.

### 8. Rice diagnosis and leave-one-source-out

| Pooled model on Paddy Doctor | Macro-F1 | BLB | Brown Spot | Leaf Blast | Healthy |
|---|---|---|---|---|---|
| Whole image | 0.119 | 1% | 1% | 1% | 99% |
| Tiles 2×2, any disease ≥ 0.5 | 0.265 | 14% | 12% | 10% | 95% |
| Tiles 3×3, any disease ≥ 0.5 | 0.383 | 21% | 28% | 26% | 81% |

| Rice LOSO: unseen test source | Trained on | Val F1 | Test F1 | Test accuracy |
|---|---|---|---|---|
| Kaggle | External + Paddy Doctor | 0.96 | 0.384 ± 0.015 | 42.7% |
| External (Sethy) | Kaggle + Paddy Doctor | 0.98 | 0.489 ± 0.005 | 53.3% |
| Paddy Doctor | Kaggle + External | 0.97 | 0.165 ± 0.006 | 37.3% |
| **Mean** | | | **0.346** | **44.4%** |

Adding Paddy Doctor raised Leaf Blast recall on the Sethy set from 22% to 67%. Close-up training data does not transfer to canopy photos.

### 9. Real-use accuracy with the photo gate (valid photos, unseen cotton and groundnut)

| Model | Crop (new source) | Passed gate | Accuracy | With crop hint | Accuracy when confident | Confident + crop hint |
|---|---|---|---|---|---|---|
| Pooled | Cotton – COT-AD | 98.1% | 75.1% | 83.7% | 81.7% | 87.2% |
| Pooled | Groundnut – Kenya | 100% | 72.8% | 79.9% | 81.1% | 83.1% |
| **Pooled v2** | Cotton – COT-AD | 98.1% | **78.2%** | **86.4%** | **85.3%** | **89.5%** |
| **Pooled v2** | Groundnut – Kenya | 100% | **72.8%** | **81.1%** | **81.2%** | **85.0%** |
| **Pooled v2** | Cotton + groundnut | 98.4% | **77.4%** | **85.7%** | **84.8%** | **88.9%** |

The gate rejected all Paddy Doctor field photos and accepted all COT-AD and Kenya close-ups. Rice has no independent test for pooled v2 because Paddy Doctor is in its training data.

### 10. Validity checks

| Check | Result |
|---|---|
| Packaged final model reproduces training | Accuracy 63.87% vs 63.89% |
| Packaged pooled model reproduces training | F1 0.9586 vs 0.9586 |
| Hidden copies in external set | 13,539 images → 6,788 distinct photos |
| Final model on distinct photos | F1 0.520 vs 0.528 on all images |
| Ranking on distinct photos | Spearman ρ = 0.977 |
| Val images with a copy in train removed | Internal val F1 0.9825 vs 0.9820 (no inflation) |
| External images copied from training | 0 same-class copies (no leakage) |
| Distinct photos in training set | ~4,911 of 5,646 |

---

## Limitations and future work

- Independent tests cover only some classes (cotton Bacterial Blight and Healthy, four groundnut and four rice classes); COT-AD's "Leaf Spot/Bacterial Blight" is an approximate match.
- Rice is experimental: about 45–50% accuracy on close-up photos from new sources.
- Some rice labels (Bacterial Leaf Blight vs Sheath Blight) may be inconsistent between datasets and need expert review.
- The photo gate's field-view examples are rice only; its blur check is lenient for phone photos.
- Pooled v2 was trained with one seed.
- Next steps: expert-labelled field photos from Indian farms as a final test, label review by a plant pathologist, zoom-out and glare augmentation, and retraining on all sources once a new test set exists.

---

## Dataset citations

### Training (internal)

**Cotton:** Ripon, S., et al. (2025). *Cotton Leaf Image Dataset for Disease Classification* (Version 1) [Data set]. Mendeley Data. https://doi.org/10.17632/t9hgvk2h9p.1 (original subset: Alternaria Leaf Spot 173, Bacterial Blight 218, Fusarium Wilt 337, Healthy Leaf 333, Verticillium Wilt 312).

**Groundnut:** Sasmal, B., Das, A., Dhal, K. G., Saheb, S. K. B., Abu Khurma, R., & Castillo-Valdivieso, P. A. (2024). *A novel groundnut leaf dataset for detection and classification of groundnut leaf diseases* (Version 2) [Data set]. Mendeley Data. https://doi.org/10.17632/x6x5jkk873.2. Article: *Data in Brief, 55*, 110763.

**Rice:** anshulm257. *Rice Disease Dataset* [Data set]. Kaggle. https://www.kaggle.com/datasets/anshulm257/rice-disease-dataset

### External

**Groundnut:** Aishwarya, M. P., & Reddy, A. P. (2023). Dataset of groundnut plant leaf images for classification and detection. *Data in Brief, 48*, 109185. https://doi.org/10.1016/j.dib.2023.109185 (early and late leaf spot merged; rust and early rust merged).

**Rice:** Sethy, P. K., Barpanda, N. K., Rath, A. K., & Behera, S. K. (2020). Deep feature based rice leaf disease identification using support vector machine. *Computers and Electronics in Agriculture, 175*, 105527. Dataset: *Rice Leaf Disease Image Samples*, Mendeley Data. https://doi.org/10.17632/fwcj7stb8r.1 (Tungro not used).

**Rice (Healthy), probable source:** *RiceLeafBD* [Data set]. Mendeley Data. https://doi.org/10.17632/kx9rx8p2mz.1

**Cotton:** Kaggle; Serosh Karim Noon's *Cotton Leaf Disease Dataset*.

### Third (independent test)

**Rice:** Petchiammal A., Briskline Kiruba S., Murugan D., & Arjunan P. (2023). *Paddy Doctor: A Visual Image Dataset for Automated Paddy Disease Classification and Benchmarking*. CODS-COMAD 2023. https://arxiv.org/abs/2205.11108 ; IEEE DataPort https://doi.org/10.21227/hz4v-af08

**Cotton:** *COT-AD: Cotton Analysis Dataset* (2025), IIT Gandhinagar team. https://arxiv.org/abs/2507.18532 ; Kaggle https://www.kaggle.com/datasets/aamaanakbar/cot-ad1 ; IEEE DataPort https://doi.org/10.21227/bpqn-9a12 (DSLR classification: Fresh_Leaf and Leaf_Spot_Bacterial_Blight used).

**Groundnut:** University of Nairobi (2025). *Image dataset of healthy and pathogen-affected peanut leaves with suggested control measures*. Zenodo, CC BY 4.0. https://zenodo.org/records/17053222

