import kagglehub # To download dataset
import os # Helps with files
import pandas as pd # To handle data
from PIL import Image # To show and proccess images
import numpy as np # To work with arrays and numerical operations
from sklearn.model_selection import train_test_split # To split the data
import matplotlib.pyplot as plt #To draw charts
from tensorflow import keras # To build and train the neural network
from tensorflow.keras import layers # To add layers (Conv2D, Dense, ...) to the model
import tensorflow as tf # To use TensorFlow tools (like setting the random seed)
from sklearn.metrics import classification_report # To show precision and recall for each class
from sklearn.metrics import confusion_matrix # To count the real classes vs the predicted ones
from sklearn.model_selection import GroupShuffleSplit # To split the data without separating images of the same sign

keras.utils.set_random_seed(77) # To make the training results repeatable (same seed as the split)
# Download latest version
path = kagglehub.dataset_download("meowmeowmeowmeowmeow/gtsrb-german-traffic-sign")

print("Path to dataset files:", path)

# Create paths for the CSV files
train_csv = os.path.join(path , "Train.csv")
test_csv = os.path.join(path, "Test.csv")
meta_csv = os.path.join(path, "Meta.csv")

train_data = pd.read_csv(train_csv)
test_data = pd.read_csv(test_csv)
print(train_data.head())


def load_images(data, path):
    X = []  # for images
    y = []  # for labels
    for row in data.itertuples(index=False):
        image_path = os.path.join(path, row.Path)  # full path to the image
        image = Image.open(image_path).convert("RGB").resize((32, 32))
        X.append(np.array(image))  # convert the image into a numpy array and store it
        y.append(row.ClassId)      # store the label for this image
    return np.array(X), np.array(y)

# 1- resize step

X, y = load_images(train_data, path) # To load the training images and their labels
print(X.shape , y.shape)

# 2- normalization step

X = X.astype(np.float32) / 255.0

print("Max:", X.max())
print("Min:", X.min())


# 3- split the training data into train and validation sets (each sign stays on one side)
groups = train_data["Path"].str.split("/").str[-1].str[:11] # To get the sign ID from the file name (class + sign number)
print(groups.head()) # To check the sign IDs
print(groups.nunique()) # To count how many different signs we have

gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=77) # To split 80% / 20% by signs, not by images
train_idx, val_idx = next(gss.split(X, y, groups=groups)) # To get the positions of the train and validation images

X_train, y_train = X[train_idx], y[train_idx] # To take the training images and labels
X_val, y_val = X[val_idx], y[val_idx] # To take the validation images and labels

print("Training:", X_train.shape, y_train.shape)
print("Validation:", X_val.shape, y_val.shape)

# 4- test dataset

X_test, y_test = load_images(test_data, path)  # To load the test images and their labels
X_test = X_test.astype(np.float32) / 255.0 

print("Test:", X_test.shape, y_test.shape)
print("Max :", X_test.max())
print("Min:", X_test.min())


# 5- Count how many images are in each class

series = pd.Series(y) # To convert the labels array into a pandas Series
print(series.head())

counts = series.value_counts().sort_index() # To count each class and sort them by class number
print(counts)

counts.plot(kind="bar", figsize=(12, 4)) # To draw the counts as a bar chart
plt.title("Images per class") # To add a title to the chart
plt.xlabel("Class ID") # To name the x-axis
plt.ylabel("Number of images") # To name the y-axis
plt.show() # To display the chart


# 6- Show 10 random images with their class IDs
idx = np.random.choice(len(X), 10) 

for i, j in enumerate(idx): #To loop over the chosen images (i = grid position, j = image number)
    plt.subplot(2, 5, i+1) # To make a 2x5 grid and select the next cell (starts from 1)
    plt.imshow(X[j]) # To show the image number j
    plt.title(y[j]) # To write the class ID of this image above it
    plt.axis("off") # To hide the axis numbers around the image


plt.show()


# # 7- Build the CNN model

# model = keras.Sequential([
#     layers.Input(shape=(32, 32, 3)), # To define the shape of each input image
#     layers.Conv2D(32, (3, 3), activation="relu"), # To detect simple features like edges
#     layers.MaxPool2D((2, 2)), # To shrink the image and keep the strongest values
#     layers.Conv2D(64, (3, 3), activation="relu"), # To detect more complex features like shapes
#     layers.MaxPool2D((2, 2)), # To shrink the image again
#     layers.Conv2D(64, (3, 3), activation="relu"), # To detect even more detailed features
#     layers.Flatten(), # To turn the feature maps into one long row
#     layers.Dense(43, activation="softmax") # To give the probability of each of the 43 classes
# ])

# model.summary() # To print the layers and the number of parameters


# # 8- Compile the model
# model.compile(
#     optimizer="adam", # To update the weights and reduce the loss
#     loss="sparse_categorical_crossentropy", # To measure the error (labels are numbers, not one-hot)
#     metrics=["accuracy"] # To track the percentage of correct predictions
# )


# # 9- Train the model
# history = model.fit(
#     X_train, y_train, # To train the model on the training images and their labels
#     validation_data=(X_val, y_val), # To check the model on images it did not learn from
#     epochs=10, # To pass over all the training images 10 times
#     batch_size=64 # To give the model 64 images at a time
# )

# # 10- Plot the training results

# plt.figure(figsize=(12, 4)) # To make a wide window for two charts

# plt.subplot(1, 2, 1) # To select the left chart
# plt.plot(history.history["accuracy"], label="Train") # To draw the training accuracy
# plt.plot(history.history["val_accuracy"], label="Validation") # To draw the validation accuracy
# plt.title("Accuracy") # To add a title to the left chart
# plt.xlabel("Epoch") # To name the x-axis
# plt.legend() # To show the names of the lines

# plt.subplot(1, 2, 2) # To select the right chart
# plt.plot(history.history["loss"], label="Train") # To draw the training accuracy
# plt.plot(history.history["val_loss"], label="Validation") # To draw the validation accuracy
# plt.title("Loss") # To add a title to the left chart
# plt.xlabel("Epoch") # To name the x-axis
# plt.legend() # To show the names of the lines

# plt.show() # To display the charts


# # 11- Analyze the model errors on the validation set
# y_prob = model.predict(X_val) # To get 43 probabilities for each validation image
# y_pred = np.argmax(y_prob, axis=1) # To pick the class with the highest probability

# print(classification_report(y_val, y_pred)) # To compare the real classes with the predicted ones

# # # 12- Check where the model confuses class 29
# # cm = confusion_matrix(y_val, y_pred) # To count the real classes vs the predicted ones
# # print(cm.shape) # To check that the matrix is 43x43
# # print(cm[29]) # To see how the model predicted the images of class 29

# # wrong = np.where((y_val == 29) & (y_pred != 29))[0] # To find the images of class 29 that the model got wrong
# # print(len(wrong)) # To count the wrong images

# # # 13- Show the images of class 29 that the model got wrong
# # for i, j in enumerate(wrong[:10]): # To loop over the first 10 wrong images
# #     plt.subplot(2, 5, i+1) # To make a 2x5 grid and select the next cell
# #     plt.imshow(X_val[j]) # To show the wrong image number j
# #     plt.title(f"True: {y_val[j]} / Pred: {y_pred[j]}") # To write the real class and the predicted class
# #     plt.axis("off") # To hide the axis numbers around the image

# # plt.show() # To display all the images

# 14- Build the CNN model with data augmentation
model_aug = keras.Sequential([
    layers.Input(shape=(32, 32, 3)),
    layers.RandomRotation(0.05), # To rotate the image a little
    layers.RandomZoom(0.1), # To zoom in and out a little
    layers.RandomTranslation(0.1, 0.1), # To move the image up/down and left/right a little
    layers.RandomBrightness(0.1, value_range=(0, 1)), # To make the image darker or brighter
    layers.Conv2D(32, (3, 3), activation="relu"), # To detect simple features like edges
    layers.MaxPool2D((2, 2)), # To shrink the image and keep the strongest values
    layers.Conv2D(64, (3, 3), activation="relu"), # To detect more complex features like shapes
    layers.MaxPool2D((2, 2)), # To shrink the image again
    layers.Conv2D(64, (3, 3), activation="relu"), # To detect even more detailed features
    layers.Flatten(), # To turn the feature maps into one long row
    layers.Dropout(0.4), # To turn off some neurons randomly so the model cannot just memorize the training signs
    layers.Dense(43, activation="softmax") # To give the probability of each of the 43 classes
    ])

# 15- Compile the augmented model
model_aug.compile(
    optimizer="adam", # To update the weights and reduce the loss
    loss="sparse_categorical_crossentropy", # To measure the error (labels are numbers, not one-hot)
    metrics=["accuracy"] # To track the percentage of correct predictions
)

# 16- Stop training when the model stops improving
early_stop = keras.callbacks.EarlyStopping(
    monitor="val_loss", # To watch the validation loss (the training numbers always improve)
    patience=5, # To wait 5 epochs without improvement before stopping
    restore_best_weights=True, # To go back to the weights of the best epoch
    verbose=1 # To print a message when training stops early
    )

# 17- Train the augmented model
history_aug = model_aug.fit(
    X_train, y_train, # To train the model on the training images and their labels
    validation_data=(X_val, y_val), # To check the model on images it did not learn from
    epochs=40, # To set the maximum number of passes (early stopping may stop it sooner)
    batch_size=64, # To give the model 64 images at a time
    callbacks=[early_stop] # To stop training automatically when the model stops improving
)

# 18- Save the final model
model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "traffic_sign_model.keras") # To save the model in the same folder as this script
model_aug.save(model_path) # To save the trained model so we do not have to train it again

# 19- Evaluate the final model on the test set
test_loss, test_acc = model_aug.evaluate(X_test, y_test) # To measure the loss and accuracy on images the model has never seen
print("Test accuracy:", test_acc) # To print the final accuracy

# 20- Analyze the model errors on the test set
y_test_prob = model_aug.predict(X_test) # To get 43 probabilities for each test image
y_test_pred = np.argmax(y_test_prob, axis=1) # To pick the class with the highest probability

print(classification_report(y_test, y_test_pred)) # To compare the real classes with the predicted ones