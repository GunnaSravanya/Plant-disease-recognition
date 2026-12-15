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