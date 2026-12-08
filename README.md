# Traffic Sign Recognition

A deep learning project for classifying German traffic signs using CNN.

**Final result:** 94.59% accuracy on the official GTSRB test set (12,630 images), macro-average F1 = 0.92.

## Project Idea

I am building a traffic sign recognition model using a Convolutional Neural Network (CNN). The model will take an image of a traffic sign and predict which of the 43 classes it belongs to.

This is a supervised, multiclass image classification project because the training images have labels, and the model needs to choose one class for each image. My goal is to train the model using labeled images and then test how well it recognizes signs it has not seen before.

## Dataset

For this project, I am using the German Traffic Sign Recognition Benchmark (GTSRB), a dataset of German traffic sign images divided into 43 classes.

The dataset includes:

- `Train/` and `Train.csv` for the training images and their labels.
- `Test/` and `Test.csv` for evaluating the model on test images.
- `Meta/` and `Meta.csv` with reference images and information about the traffic sign classes.


## Data Preprocessing
- Converted the images to RGB.
- Resized each image to 32 × 32 pixels.
- Normalized pixel values from 0–255 to 0–1.
- Split `Train.csv` into training ([number] images) and validation ([number] images) sets **by physical sign** (see the next section).
- Processed the 12,630 test images the same way and kept them for the final evaluation only.

## Why a Grouped Split?
In GTSRB, each physical sign appears in about 30 consecutive frames. A random split puts frames of the same sign in both the training and validation sets, so the validation set was too easy: validation accuracy was about 99%, but test accuracy was about 95%.

I split the data by sign ID (class + sign number, taken from the file name) using `GroupShuffleSplit`, so all frames of one sign stay on the same side. Validation accuracy dropped to about 94–96%, which is close to the test accuracy, so it became a reliable guide for decisions.

## Model
A sequential CNN with about 100K parameters:
- Data augmentation (training only): `RandomRotation(0.05)`, `RandomZoom(0.1)`, `RandomTranslation(0.1, 0.1)`, `RandomBrightness(0.1)`
- `Conv2D(32, 3×3, ReLU)` → `MaxPooling2D(2×2)`
- `Conv2D(64, 3×3, ReLU)` → `MaxPooling2D(2×2)`
- `Conv2D(64, 3×3, ReLU)`
- `Flatten` → `Dropout(0.4)` → `Dense(43, softmax)`

## Training
- Optimizer: Adam. Loss: sparse categorical crossentropy. Batch size: 64. Up to 40 epochs.
- EarlyStopping on `val_loss` (patience 5, best weights restored).
- Random seed: 77.
- The trained model is saved as `traffic_sign_model.keras`.

## Experiments

| Experiment | Split | Val accuracy | Test accuracy |
|---|---|---|---|
| Baseline CNN | random | ~98.9% | - |
| + Augmentation | random | ~99.5% (too optimistic, frames of the same sign leaked) | 94.97% |
| + Augmentation | grouped | 94.3% | 92.97% |
| + Augmentation + Dropout | grouped | 96.25% | **94.59%** |

Test accuracy varies by about 1% between runs, so the difference between the first and last rows is not significant. The grouped split gave a trustworthy validation set, which made the decision to add Dropout possible.

## Results
- Test accuracy: **94.59%**, macro F1: 0.92, weighted F1: 0.95.
- Weakest classes by recall: class 19 (0.50), class 0 (0.63), class 21 (0.64), class 27 (0.67). Most weak classes are warning triangles with small pictograms, and several have very few distinct signs in the training data.

## Limitations and Future Work
- 32 × 32 images lose the small details inside warning signs. Try 48 × 48.
- Rare classes have few distinct signs. Try class weights or stronger augmentation.
- Try Batch Normalization, and retrain the final model on training + validation data.
- Build a small web app to upload a sign image and show the prediction.

## How to Run
```
py -m pip install kagglehub pandas pillow numpy scikit-learn matplotlib tensorflow
py "Traffic Sign Recognition.py"
```
The dataset is downloaded automatically with `kagglehub`. Training takes a few minutes.