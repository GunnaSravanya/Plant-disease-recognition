1. Data preprocessing
2. Create seperate python environment so that the project has its own packages
python -m pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install numpy pandas scikit-learn opencv-python matplotlib pillow

# To activate the environment:

C:\venvs\plantdg\Scripts\activate

# Datasets:
train:
cotton:mendely
rice:kaggle
groundnut:mendely
external:
cotton:kaggle
rice:mendely
grondnut:kaggle

# Plant Disease Recognition (Rice, Cotton, Groundnut)

This project trains a deep learning model to recognise leaf diseases in rice, cotton and groundnut. The model is trained on one group of public datasets and tested on a completely different group, to check how well it works on photos it has never seen (domain generalization). We compared traditional augmentation, GAN and conditional GAN augmentation, and three CNN models, and packaged the best one as a Python module.

---

## Technologies used and why

**Python 3.12** is the programming language for the whole project, because almost all deep learning tools are built for Python.

**Virtual environment (venv)** keeps this project's packages separate from the rest of the computer, so versions do not clash. We used it instead of Anaconda because the Anaconda installation only had a CPU version of PyTorch.

**PyTorch with CUDA 12.8** is the deep learning framework used to build, train and run all models. The CUDA build lets it use the NVIDIA RTX 4090 GPU, which makes training many times faster than on the CPU.

**torchvision** provides the pre-trained models (ResNet-50, EfficientNet-B0, MobileNetV3) and the basic image augmentation functions.

**ResNet-50, EfficientNet-B0 and MobileNetV3** are the three CNN architectures we compared. ResNet-50 is a large, widely used model; EfficientNet-B0 is accurate and small; MobileNetV3 is the lightest and is designed for phones. All of them start with ImageNet weights (transfer learning) and are then fine-tuned on our data.

**GAN and conditional GAN (written in PyTorch)** generate artificial leaf images, to test whether synthetic data helps the model generalize.

**NumPy** is used for fast array calculations, for example in image hashing and duplicate detection.

**pandas** is used to collect results from many experiments into summary tables and CSV files.

**scikit-learn** is used to calculate the evaluation metrics (accuracy, macro-F1, confusion matrices).

**Pillow (PIL)** is used to open, resize, flip and save images.

**matplotlib** is used to draw graphs, augmentation previews, Grad-CAM heatmaps and image grids.

**Grad-CAM** is an explainability method that shows which part of an image the model looked at. We used it to check whether the model looks at the disease spots or at the background.

**dHash (perceptual hashing)** turns each image into a small 64-bit fingerprint, so near-identical images can be found quickly. We used it to remove duplicates and to check for data leakage.

**VS Code and Command Prompt** were used to write and run the code on Windows.

---

## Files we created and why

### Project root

**check_duplicates.py** checks how many validation images have a near-identical copy in the training set. We created it because we suspected the validation score was too optimistic, and it found 150 such images.

**group_split.py** creates a new training/validation split where all copies of the same photo stay on the same side. We created it to stop copies from leaking into validation and making the score look better than it is.

### src

**prepare_data.py** cleans and organises all raw data. It renames folders to 16 standard class names, removes duplicate files, removes test images that are copies of training images, resizes images to 256×256, and writes the split files. We created it so that every later step starts from clean, consistent data.

### src\traditional_augumentation

**common.py** contains everything shared by the classifier experiments: data loading, the augmentation methods (baseline, traditional and tradv2 with background swap), the training loop, early stopping, and all evaluation metrics. We created it so that the three models are trained in exactly the same way and can be compared fairly.

**train_resnet50.py, train_efficientnet.py, train_mobilenetv3.py** each define one model and start training with the shared code. We created separate files so each model can be run on its own with different augmentations and seeds.

**preveiw_augumentations.py** saves a picture showing what the augmented images look like. We created it to check visually that augmentation keeps the disease spots and does not create unrealistic images.

**compare_results.py** collects the results of all runs and makes a summary table and comparison chart. We created it to compare all augmentation and model combinations in one place.

**diagnose_external.py** shows the score of each class on the external dataset and where wrong predictions go. We created it to understand why the models fail on unseen data.

### src\gan_augumentation

**gan_common.py** contains the shared GAN code: generator and discriminator networks, weight initialisation, DiffAugment and helper functions. We created it so both GAN types use the same building blocks.

**train_gan.py** trains one GAN for each disease class. We created it to generate extra images per class.

**train_cgan.py** trains one conditional GAN that can generate any class on request. We created it to compare a single class-aware generator with separate per-class GANs.

**generate_gan.py** generates synthetic images and keeps only good ones (recognised by classifiers and with a realistic lesion area). We created it so that poor-quality fake images do not harm training.

**train_with_synthetic.py** trains the classifiers on real plus synthetic images. We created it to measure whether GAN or cGAN images improve performance on unseen data.

### src\deploy

**select_best_model.py** picks the best model from all experiments, copies it into `models\final` with its settings, and re-tests it to confirm it works correctly. We created it so model selection is fair and repeatable.

**plant_disease_model.py** is the final module for an application. It predicts the disease from a photo, gives a confidence score, marks uncertain results, accepts a crop hint, and can produce a Grad-CAM heatmap. We created it so the model can be used directly in a project or app.

**evaluate_uncertainity.py** measures how accuracy changes when uncertain predictions are flagged and when the user tells the crop. We created it to decide the best settings for a real application.

**cam_grid.py** makes Grad-CAM pictures of correct and wrong predictions for every class. We created it to see what the model looks at and to understand its mistakes.

**dedup_external.py** finds hidden copies (flipped, rotated or shifted versions of the same photo) in the test dataset and re-tests the model on distinct photos only. We created it after noticing repeated images in the Grad-CAM pictures.

**rescore_unique.py** re-tests all 63 trained models on distinct test photos only. We created it to confirm that the hidden copies did not change our comparison results.

**check_leakage.py** checks with flip-proof hashing whether validation or test images have copies in the training set. We created it to prove that our scores are not inflated by leakage.

**cross_dataset.py** trains models on other dataset combinations: trained on the external dataset and tested on the internal one (reverse), or trained on both together (pooled). We created it to check whether the problem is in the model or in the datasets, and to build a stronger final model.

**package_pooled.py**  picks the best of the three pooled runs (seed 1), copies its weights into models\pooled with a settings file (model_info.json) and the prediction module, then re-tests the package to confirm it gives the same score as in training. The result is a ready-to-use pooled model.

---

## Folders created by the scripts

**splits** stores the lists of training, validation and test images, plus the duplicate groups.
**processed** stores the cleaned and resized images.
**synthetic** stores the filtered GAN and cGAN images.
**runs** stores all trained models, results, charts and reports.
**models\final** stores the final packaged model ready for use.

# third data set overlap check
===== third dataset: C:\Projects\Plant disease Recognition\dataset\third_dataset =====
  Cotton___Bacterial_Blight            1303   (COT-AD)
  Cotton___Healthy                      786   (COT-AD)
  Groundnut___Healthy                   172   (Kenya (Zenodo))
  Groundnut___Leaf_Spot_Early_Late      208   (Kenya (Zenodo))
  Groundnut___Rosette                    42   (Kenya (Zenodo))
  Groundnut___Rust                       91   (Kenya (Zenodo))
  Rice___Bacterial_Leaf_Blight          479   (Paddy Doctor)
  Rice___Brown_Spot                     965   (Paddy Doctor)
  Rice___Healthy                       1764   (Paddy Doctor)
  Rice___Leaf_Blast                    1738   (Paddy Doctor)
  TOTAL 7548

===== overlap check =====
  hashed third        7548 images in 70s
  hashed internal     6642 images in 6s
  hashed external    13539 images in 12s
thr 4: copies of internal    50 (same label 1) | copies of external    73 (same label 25)
thr 6: copies of internal   145 (same label 1) | copies of external   206 (same label 58)
thr 8: copies of internal   383 (same label 15) | copies of external   494 (same label 83)
clean images (no near-copy at thr 6): 7295 / 7548

class                               images  clean  distinct
Cotton___Bacterial_Blight             1303   1275      1273
Cotton___Healthy                       786    760       758
Groundnut___Healthy                    172     80        66
Groundnut___Leaf_Spot_Early_Late       208    134       128
Groundnut___Rosette                     42     38        32
Groundnut___Rust                        91     71        70
Rice___Bacterial_Leaf_Blight           479    478       399
Rice___Brown_Spot                      965    961       725
Rice___Healthy                        1764   1760      1553
Rice___Leaf_Blast                     1738   1738      1365

===== model: final (tradv2_efficientnet_b0_s0) =====
subset                            n     acc      F1 |  acc+hint  F1+hint
clean | ALL                    7295  0.3328  0.2314 |    0.3883   0.4004
clean | Cotton (COT-AD)        2035  0.2536  0.3602 |    0.4364   0.4731
clean | Groundnut (Kenya (Zenodo))    323  0.4644  0.5518 |    0.5666   0.5971
clean | Rice (Paddy Doctor)    4937  0.3569  0.1674 |    0.3569   0.1673
distinct | ALL                 6369  0.3461  0.2292 |    0.4092   0.4031
distinct | Cotton (COT-AD)     2031  0.2536  0.3605 |    0.4362   0.4732
distinct | Groundnut (Kenya (Zenodo))    296  0.4662  0.5512 |    0.5709   0.5972
distinct | Rice (Paddy Doctor)   4042  0.3837  0.1740 |    0.3837   0.1740
  per class (clean, no hint): recall | top predictions
    Cotton___Bacterial_Blight          n  1275 recall 0.023 | Gro:Alternaria_Lea 24%, Gro:Leaf_Spot_Earl 22%, Cot:Healthy 15%
    Cotton___Healthy                   n   760 recall 0.641 | Cot:Healthy 64%, Gro:Healthy 30%, Gro:Alternaria_Lea 3%
    Groundnut___Healthy                n    80 recall 0.438 | Gro:Healthy 44%, Gro:Rosette 42%, Gro:Leaf_Spot_Earl 14%
    Groundnut___Leaf_Spot_Early_Late   n   134 recall 0.299 | Gro:Leaf_Spot_Earl 30%, Cot:Bacterial_Blig 22%, Gro:Rosette 16%
    Groundnut___Rosette                n    38 recall 0.632 | Gro:Rosette 63%, Gro:Leaf_Spot_Earl 16%, Gro:Alternaria_Lea 10%
    Groundnut___Rust                   n    71 recall 0.718 | Gro:Rust 72%, Cot:Bacterial_Blig 20%, Gro:Leaf_Spot_Earl 4%
    Rice___Bacterial_Leaf_Blight       n   478 recall 0.000 | Ric:Healthy 92%, Ric:Sheath_Blight 5%, Ric:Leaf_Scald 2%
    Rice___Brown_Spot                  n   961 recall 0.026 | Ric:Healthy 76%, Ric:Sheath_Blight 19%, Ric:Brown_Spot 3%
    Rice___Healthy                     n  1760 recall 0.981 | Ric:Healthy 98%, Ric:Sheath_Blight 2%
    Rice___Leaf_Blast                  n  1738 recall 0.006 | Ric:Healthy 56%, Ric:Sheath_Blight 34%, Ric:Brown_Spot 6%

===== model: pooled (pooled_tradv2_efficientnet_b0_s1) =====
subset                            n     acc      F1 |  acc+hint  F1+hint
clean | ALL                    7295  0.4876  0.4736 |    0.5145   0.5461
clean | Cotton (COT-AD)        2035  0.7553  0.8342 |    0.8398   0.8777
clean | Groundnut (Kenya (Zenodo))    323  0.7276  0.7420 |    0.7988   0.7728
clean | Rice (Paddy Doctor)    4937  0.3616  0.1536 |    0.3618   0.1537
distinct | ALL                 6369  0.5206  0.4709 |    0.5511   0.5458
distinct | Cotton (COT-AD)     2031  0.7558  0.8347 |    0.8400   0.8780
distinct | Groundnut (Kenya (Zenodo))    296  0.7196  0.7312 |    0.7939   0.7648
distinct | Rice (Paddy Doctor)   4042  0.3879  0.1605 |    0.3882   0.1608
  per class (clean, no hint): recall | top predictions
    Cotton___Bacterial_Blight          n  1275 recall 0.613 | Cot:Bacterial_Blig 61%, Gro:Leaf_Spot_Earl 20%, Cot:Healthy 12%
    Cotton___Healthy                   n   760 recall 0.993 | Cot:Healthy 99%, Gro:Healthy 1%
    Groundnut___Healthy                n    80 recall 1.000 | Gro:Healthy 100%
    Groundnut___Leaf_Spot_Early_Late   n   134 recall 0.619 | Gro:Leaf_Spot_Earl 62%, Gro:Rust 11%, Cot:Fusarium_Wilt 9%
    Groundnut___Rosette                n    38 recall 0.395 | Gro:Rosette 40%, Gro:Healthy 29%, Gro:Leaf_Spot_Earl 13%
    Groundnut___Rust                   n    71 recall 0.803 | Gro:Rust 80%, Cot:Bacterial_Blig 18%, Gro:Leaf_Spot_Earl 1%
    Rice___Bacterial_Leaf_Blight       n   478 recall 0.006 | Ric:Healthy 97%, Ric:Brown_Spot 2%, Ric:Bacterial_Leaf 1%
    Rice___Brown_Spot                  n   961 recall 0.012 | Ric:Healthy 90%, Ric:Sheath_Blight 6%, Ric:Bacterial_Leaf 2%
    Rice___Healthy                     n  1760 recall 0.993 | Ric:Healthy 99%, Ric:Sheath_Blight 1%
    Rice___Leaf_Blast                  n  1738 recall 0.013 | Ric:Healthy 85%, Ric:Sheath_Blight 7%, Ric:Bacterial_Leaf 3%

saved C:\Projects\Plant disease Recognition\runs\third_dataset\third_dataset_results.json
