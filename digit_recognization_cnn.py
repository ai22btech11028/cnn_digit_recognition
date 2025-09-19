import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from tensorflow.keras.applications import ResNet50
from tensorflow.keras import layers, models
from tensorflow.keras.layers import Input, Dense, Activation, Flatten, Conv2D
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import EarlyStopping

# converts label vector Y to one hot matrices
def convert_to_one_hot(Y, C):
    # same as tf.keras.utils.to_categorical(Y_train_original , num_classes=10)
    # Convert Pandas Series to a NumPy array
    Y = np.array(Y)
    Y = np.eye(C)[Y.reshape(-1)].T
    return Y

# plots a random sample of images from the training dataset
def plot_sample_images():
    # Randomly select 9 sample indices
    sample_indices = np.random.choice(len(X_train), 9, replace=False)
    fig, axes = plt.subplots(3, 3, figsize=(10, 10))
    
    # Loop through each subplot
    for i, ax in enumerate(axes.flat):
        # Get the sample image and label
        sample_image = X_train[sample_indices[i], :, :, 0]  # Grayscale images, so only 1 channel
        sample_label = Y_train_visualization[sample_indices[i]]
        
        # Display the image
        ax.imshow(sample_image, cmap='gray')
        # Set the title with the label
        ax.set_title(f'Label: {sample_label}')
        # Hide the axes
        ax.axis('off')

    # Adjust layout
    plt.tight_layout()
    plt.show()
    
# plots the loss and accuracy of a trained model
def plot_loss_and_accuracy(history):
    history_dict = history.history
    # Extract the loss and accuracy from the history
    loss = history_dict['loss']
    accuracy = history_dict['accuracy']

    # Extract the number of epochs
    epochs = range(1, len(loss) + 1)

    # Plot the training loss
    plt.figure(figsize=(12, 4))

    # Loss plot
    plt.subplot(1, 2, 1)
    plt.plot(epochs, loss, 'bo-', label='Training Loss')  # 'bo-' = blue dots with lines
    plt.title('Training Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()

    # Accuracy plot
    plt.subplot(1, 2, 2)
    plt.plot(epochs, accuracy, 'go-', label='Training Accuracy')  # 'go-' = green dots with lines
    plt.title('Training Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()

    # Show the plots
    plt.tight_layout()
    plt.show()
    
def plot_predictions(X, predicted_classes):
    fig, axes = plt.subplots(3, 3, figsize=(10, 10))
    
    # Randomly select 9 sample indices
    sample_indices = np.random.choice(len(X_test), 9, replace=False)
    
    # Loop through each subplot
    for i, ax in enumerate(axes.flat):
        # Get the sample image and predicted label
        sample_image = X[sample_indices[i], :, :, 0]  # Greyscale images (1 channel)
        predicted_label = predicted_classes[sample_indices[i]]
        
        # Display the image
        ax.imshow(sample_image, cmap='gray')
        # Set the title with the predicted label
        ax.set_title(f'Predicted: {predicted_label}')
        # Hide the axes
        ax.axis('off')

    # Adjust layout
    plt.tight_layout()
    plt.show()
    
def plot_pixel_values(X_flatten):
    # Plot the distribution of pixel values
    plt.figure(figsize=(10, 6))
    plt.hist(X_flatten, bins=100, range=(0, 1), color='red', alpha=0.7)
    plt.title("Distribution of Pixel Intensities Across All Images")
    plt.xlabel("Pixel Intensity (0-1)")
    plt.ylabel("Frequency")
    plt.show()
    
def top_pixel_intensities(X_flatten):
    # Compute the histogram using numpy with a higher number of bins
    hist_values, bin_edges = np.histogram(X_flatten, bins=10000, range=(0, 1))

    # Find the indices of the top 3 values
    top_5_indices = np.argsort(hist_values)[-5:][::-1]  # Sort and get the top 3 indices in descending order

    # Extract the top 3 pixel intensities and their corresponding frequencies
    top_5_values = []
    for idx in top_5_indices:
        intensity_value = (bin_edges[idx] + bin_edges[idx + 1]) / 2  # Find the middle of the bin
        frequency = hist_values[idx]
        top_5_values.append((intensity_value, frequency))

    # Convert the result to a pandas DataFrame for a table display
    top_5_df = pd.DataFrame(top_5_values, columns=['Pixel Intensity', 'Frequency'])

    # Display the table
    print(top_5_df)
    
X_train_original = X_train_original / 255. # as per competition details, max grayscale value is 255
X_test_original = X_test_original / 255.
#print(X_train.iloc[2000,400])

# Training dataset
X_train = X_train_original.to_numpy()
X_train_visualization = X_train.copy()
X_train = X_train.reshape(-1, 28, 28, 1)
Y_train_visualization = Y_train_original.copy()
# Convert training labels to one hot matrices
Y_train = convert_to_one_hot(Y_train_original, classes).T

# Test dataset
X_test = X_test_original.to_numpy()
X_test = X_test.reshape(-1, 28, 28, 1)

m = X_train.shape[0]
print(f'Number of training images, m: {m}')
print(f'Number of test images: {X_test.shape[0]}')
print(f'X_train shape: {X_train.shape}')
print(f'X_train_vis shape: {X_train_visualization.shape}')
print(f'Y_train shape: {Y_train.shape}')
print(f'X_test shape: {X_test.shape}')

# plot random sample images with their labels as per training set
plot_sample_images()

labels_count = Y_train_visualization.value_counts()
labels_count_dict = {} # useful for the next step
for i in range(classes): # label values are [0,9]
    count = labels_count.get(i, 0)  # returns 0 if the number doesn't exist
    print(f"{i} occurs {count} times in training set.")
    labels_count_dict[i] = count
    
labels_min_value, labels_max_value = np.min(labels_count), np.max(labels_count)
key = next((k for k, v in labels_count_dict.items() if v == labels_min_value), None)
print(f'Label {key} has the least samples in training dataset.')
key = next((k for k, v in labels_count_dict.items() if v == labels_max_value), None)
print(f'Label {key} has the most samples in training dataset.')
labels_mean, labels_std_dev = np.mean(labels_count), np.std(labels_count)
print(f'Labels count has a mean={labels_mean} and std deviation={labels_std_dev}')

total = X_train_original.isnull().sum().sort_values(ascending=False)
percent = (X_train_original.isnull().sum()/X_train_original.isnull().count()).sort_values(ascending=False)
missing_data = pd.concat([total, percent], axis=1, keys=['Total', 'Percent'])
missing_data.head(5)

# Create the Sequential model.
model_cnn1 = models.Sequential()

# Add a Conv2D layer for grayscale images with input shape (28, 28, 1). This is the input layer.
model_cnn1.add(layers.Conv2D(filters=32, kernel_size=(3, 3), strides=(1, 1), padding='same', activation='relu', input_shape=(28, 28, 1)))

# Add hidden layers to the CNN.
model_cnn1.add(layers.MaxPooling2D((2, 2)))
model_cnn1.add(layers.Conv2D(64, (3, 3), padding='same', activation='relu'))
model_cnn1.add(layers.MaxPooling2D((2, 2)))
model_cnn1.add(layers.Conv2D(128, (3, 3), padding='same', activation='relu'))

# Flatten and Dense layers. Last layer uses a softmax activation to perform the classification.
model_cnn1.add(layers.Flatten())
model_cnn1.add(layers.Dense(128, activation='relu'))
model_cnn1.add(layers.Dense(classes, activation='softmax'))

# compile the model
#opt = tf.keras.optimizers.Adam(learning_rate=0.00015)
model_cnn1.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# summary of the model
model_cnn1.summary()

# early stopping settings. to be applied to all fit methods
early_stopping = EarlyStopping(monitor='val_loss', patience=12, restore_best_weights=True)

# let's train the model now using our training dataset
#history_cnn1 = model_cnn1.fit(X_train, Y_train, epochs = 25, batch_size = 128, validation_split=0.2, callbacks=[early_stopping])
history_cnn1 = model_cnn1.fit(X_train, Y_train, epochs = 30, batch_size = 128)

# And let's now check the accuracy of the trained model on the training set. 
plot_loss_and_accuracy(history_cnn1)

# Make predictions using the trained CNN above.
predictions_cnn1 = model_cnn1.predict(X_test, batch_size=128, verbose=2)

# predictions_seq contains the predicted probabilities for each class
# argmax returns the class with the highest predicted probability
predicted_classes_cnn1 = np.argmax(predictions_cnn1, axis=1)

# Call the function to visualize predictions
plot_predictions(X_test, predicted_classes_cnn1)

# write the submission file with the predicted values and then submit to the competition.
submission_df = pd.DataFrame({
    'ImageId': range(1, len(predicted_classes_cnn1) + 1),
    'Label': predicted_classes_cnn1
})
submission_df.to_csv('submission1.csv', index=False)

# OPTIONAL
model_cnn1.save('/kaggle/working/mnist-cnn1.h5')

# Modify the input layer to accept greyscale images of size 28x28 (1 channel)
input_layer = layers.Input(shape=(28, 28, 1))  # Grayscale images
# Create 3 replicas of the greyscale channel to simulate RGB input (3 channels)
X = layers.Lambda(lambda x: tf.tile(x, [1, 1, 1, 3]))(input_layer)

X = layers.Conv2D(filters=32, kernel_size=(3, 3), strides=(1, 1), padding='same', activation='relu')(X)
X = layers.MaxPooling2D((2, 2))(X)
X = layers.Conv2D(64, (3, 3), padding='same', activation='relu')(X)
X = layers.MaxPooling2D((2, 2))(X)
X = layers.Conv2D(128, (3, 3), padding='same', activation='relu')(X)

X = layers.Flatten()(X)
X = layers.Dense(128, activation='relu')(X)
output_layer = layers.Dense(10, activation='softmax')(X)

# Create the final model
model_cnn2 = models.Model(inputs=input_layer, outputs=output_layer)

# Compile the model
model_cnn2.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# Summary of the model
model_cnn2.summary()

# let's train the model now using our training dataset
history_cnn2 = model_cnn2.fit(X_train, Y_train, epochs = 50, batch_size = 128, validation_split=0.2, callbacks=[early_stopping])

plot_loss_and_accuracy(history_cnn2)

# Make predictions using the trained model
predictions_cnn2 = model_cnn2.predict(X_test, batch_size=128, verbose=2)
# The output `predictions` will be a NumPy array containing the predicted probabilities for each class
# take the argmax to get the class with the highest predicted probability
predicted_classes_cnn2 = np.argmax(predictions_cnn2, axis=1)
# Call the function to visualize predictions
plot_predictions(X_test, predicted_classes_cnn2)

submission_df = pd.DataFrame({
    'ImageId': range(1, len(predicted_classes_cnn2) + 1),
    'Label': predicted_classes_cnn2
})
submission_df.to_csv('submission2.csv', index=False)

# OPTIONAL
model_cnn2.save('/kaggle/working/mnist-cnn2.h5')

# Load the ResNet50 model with weights, but without the top classification layer because we want to use ours
base_model = ResNet50(weights='imagenet', include_top=False)
# Modify the input layer to accept greyscale images of size 28x28 (1 channel)
input_layer = layers.Input(shape=(28, 28, 1))  # Grayscale images
# Create 3 replicas of the greyscale channel to simulate RGB input (3 channels)
X = layers.Conv2D(filters=3, kernel_size=(3,3), strides=(1,1), padding='same')(input_layer)
# Pass this through the ResNet50 base model
X = base_model(X)
# Output layer
X = Flatten()(X)
output_layer = Dense(classes, activation='softmax')(X)
# Create the final ResNet model
model_resnet = Model(inputs=input_layer, outputs=output_layer)
# Summary of the model
model_resnet.summary()

# Compile the model
opt = tf.keras.optimizers.Adam(learning_rate=0.00015)
model_resnet.compile(optimizer=opt, loss='categorical_crossentropy', metrics=['accuracy'])

# let's train the model now using the training dataset
#history_resnet = model_resnet.fit(X_train, Y_train, epochs = 50, batch_size = 128, validation_split=0.2, callbacks=[early_stopping])
history_resnet = model_resnet.fit(X_train, Y_train, epochs = 25, batch_size = 128)

# And let's now check the accuracy of the trained model against the training set. 
plot_loss_and_accuracy(history_resnet)

##### Make predictions using the trained model
predictions_resnet = model_resnet.predict(X_test, batch_size=128, verbose=2)
predicted_classes_resnet = np.argmax(predictions_resnet, axis=1)
# visualize predictions
plot_predictions(X_test, predicted_classes_resnet)

submission_df = pd.DataFrame({
    'ImageId': range(1, len(predicted_classes_resnet) + 1),
    'Label': predicted_classes_resnet
})
submission_df.to_csv('submission3.csv', index=False)

# OPTIONAL
model_resnet.save('/kaggle/working/mnist-resnet50.h5')    
    
    
    
        
    