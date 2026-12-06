from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Input, Dense, Flatten, Conv2D, MaxPooling2D
from tensorflow.keras.utils import to_categorical, load_img, img_to_array
from tensorflow.keras.optimizers import SGD
from numpy import argmax
import matplotlib.pyplot as plt
(x_train, y_train), (x_test, y_test) = mnist.load_data()
print('Train Dataset (x):', x_train.shape)
print('Train Dataset (y):', y_train.shape)
print('Test Dataset (x):', x_test.shape)
print('Test Dataset (y):', y_test.shape)
for i in range(9):
    plt.subplot(330 + 1 + i)
    plt.imshow(x_train[i], cmap=plt.get_cmap('gray'))
plt.show()
train_size = 80000
test_size = 20000
x_train = x_train[:train_size]
y_train = y_train[:train_size]
x_test = x_test[:test_size]
y_test = y_test[:test_size]
x_train = x_train.reshape(x_train.shape[0], 28, 28, 1)
x_test = x_test.reshape(x_test.shape[0], 28, 28, 1)
input_shape = (28, 28, 1)
num_classes = 10
y_train = to_categorical(y_train, num_classes)
y_test = to_categorical(y_test, num_classes)
x_train = x_train.astype('float32') / 255
x_test = x_test.astype('float32') / 255
print('x_train shape:', x_train.shape)
print(x_train.shape[0], 'train samples')
print(x_test.shape[0], 'test samples')
batch_size = 250
epochs = 10
model = Sequential()
model.add(Input(shape=input_shape))
model.add(Conv2D(32, kernel_size=(3, 3), activation='relu'))
model.add(MaxPooling2D(pool_size=(2, 2)))
model.add(Flatten())
model.add(Dense(256, activation='relu'))
model.add(Dense(num_classes, activation='softmax'))
opt = SGD(learning_rate=0.01)
model.compile(loss='categorical_crossentropy', optimizer=opt, metrics=['accuracy'])
model.summary()
#create functions to predict digits using the model.
from tensorflow.keras.preprocessing import image
from tensorflow.keras.models import load_model
import numpy as np
from numpy import argmax
from tensorflow.keras.utils import load_img, img_to_array

# Function to predict digit from image
def predict_digit(model, img_path):
    # Load the image
    img = load_img(img_path, target_size=(28, 28), color_mode='grayscale')
    # Convert the image to array
    img_array = img_to_array(img)
    # Reshape the array for the model
    img_array = img_array.reshape(1, 28, 28, 1)
    # Normalize the image
    img_array = img_array.astype('float32') / 255
    # Predict the digit
    prediction = model.predict(img_array)
    # Get the index of the highest probability
    digit = argmax(prediction)
    return digit

print("Training the model...")
print("This may take a few minutes...")
# Train the model
fit = model.fit(x_train, y_train, batch_size=batch_size, epochs=epochs, verbose=1, validation_data=(x_test, y_test))
# Save the model
model.save('mnist_cnn_model.h5')
# Load the model
model = load_model('mnist_cnn_model.h5')
# Test the model on a sample image
sample_image_path = 'sample_image.png'  # Replace with the path to your sample image
# Predict the digit
predicted_digit = predict_digit(model, sample_image_path)
print(f"The predicted digit is: {predicted_digit}")
# Plot training & validation accuracy values
plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.plot(fit.history['accuracy'])
plt.plot(fit.history['val_accuracy'])
plt.title('Model accuracy')
plt.ylabel('Accuracy')
plt.xlabel('Epoch')
plt.legend(['Train', 'Test'], loc='upper left')
# Plot training & validation loss values
plt.subplot(1, 2, 2)
plt.plot(fit.history['loss'])
plt.plot(fit.history['val_loss'])
plt.title('Model loss')
plt.ylabel('Loss')
plt.xlabel('Epoch')
plt.legend(['Train', 'Test'], loc='upper left')
plt.show()
# Evaluate the model on the test dataset
test_loss, test_accuracy = model.evaluate(x_test, y_test, verbose=0)
#PRINT TEST LOSS AND ACCURACY IN PERCENTAGE values
print(f'Test Loss: {test_loss * 100:.4f}%')
print(f'Test Accuracy: {test_accuracy * 100:.2f}%')
# Save the model
model.save('mnist_cnn_model.h5')
