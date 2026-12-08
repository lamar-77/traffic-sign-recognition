# Traffic Sign Recognition

A deep learning project for classifying German traffic signs using CNN.

**Live demo:** [traffic-sign-lamar.streamlit.app](https://traffic-sign-lamar.streamlit.app/) (it may take a minute to wake up if nobody visited it recently)

**Final result:** 94.59% accuracy on the GTSRB test set (12,630 images).

![App screenshot](assets/screenshot.png)ٍ

## Project Idea

I built a traffic sign recognition model using a Convolutional Neural Network (CNN). The model takes an image of a traffic sign and predicts which of the 43 classes it belongs to.

This is a supervised, multiclass image classification project because the training images have labels, and the model needs to choose one class for each image. My goal was to train the model using labeled images and then test how well it recognizes signs it has not seen before.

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
- Split the 39,209 training images into 31,349 for training and 7,860 for validation.
- Processed the 12,630 test images the same way and kept them for the final evaluation only.

## The Split Problem

At first I split the data randomly, and the validation accuracy was about 99%, but the test accuracy was only about 95%. I found out that each sign in GTSRB appears in about 30 similar frames, so the model saw the same sign in both training and validation.

To fix this, I split the data by sign ID (taken from the file name) using `GroupShuffleSplit`. The validation accuracy dropped to about 94–96%, which is close to the test accuracy, so I could trust it when making decisions.

## Model

A small CNN with three Conv layers, MaxPooling, Dropout and a softmax layer with 43 outputs. I added data augmentation (rotation, zoom, shift and brightness) and used EarlyStopping with a fixed random seed.

## Experiments

| Experiment | Split | Val accuracy | Test accuracy |
|---|---|---|---|
| Baseline CNN | random | ~98.9% | - |
| + Augmentation | random | ~99.5% | 94.97% |
| + Augmentation | grouped | 94.3% | 92.97% |
| + Augmentation + Dropout | grouped | 96.25% | **94.59%** |

The random split numbers are too optimistic. Test accuracy changes by about 1% between runs.

## Results

- Test accuracy: **94.59%**, macro F1: 0.92.
- The weakest classes are 19, 0, 21 and 27. Most of them are warning triangles with small pictures inside and have few examples in the training data.

## Web App

I built a Streamlit app where you can upload or take a photo of a sign. It shows the top 3 guesses, the closest reference sign, and a warning when the model is not confident (threshold: 0.80, a starting value that I did not tune).

## Limitations and Next Steps

- The model only knows the 43 German classes, so it always returns one of them, even for a non-sign image.
- It works on close-up photos of one sign, not on full street photos.
- Next steps: try 48 × 48 images, class weights for rare classes, and an "unknown" class.

## How to Run

Train the model:
```
py -m pip install kagglehub pandas pillow numpy scikit-learn matplotlib tensorflow
py "Traffic Sign Recognition.py"
```

Run the web app:
```
py -m pip install streamlit
py -m streamlit run app.py
```