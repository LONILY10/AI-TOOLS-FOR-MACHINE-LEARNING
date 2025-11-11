# TASK 2: MNIST DIGITS - CNN WITH TENSORFLOW

# 1. Import necessary libraries
import tensorflow as tf
from tensorflow.keras import layers, models
import matplotlib.pyplot as plt
import numpy as np

# 2. Load and prepare the MNIST dataset
mnist = tf.keras.datasets.mnist
(X_train, y_train), (X_test, y_test) = mnist.load_data()

# Normalize the pixel values from 0-255 to 0-1
X_train, X_test = X_train / 255.0, X_test / 255.0

# 3. Build the CNN model architecture
model = models.Sequential([
    layers.Conv2D(32, (3,3), activation='relu', input_shape=(28, 28, 1)),
    layers.MaxPooling2D((2,2)),
    layers.Conv2D(64, (3,3), activation='relu'),
    layers.MaxPooling2D((2,2)),
    layers.Flatten(),
    layers.Dense(64, activation='relu'),
    layers.Dense(10, activation='softmax')
])

# 4. Compile the model
model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

# 5. Train the model
history = model.fit(X_train, y_train, 
                    epochs=5, 
                    validation_data=(X_test, y_test))

# 6. Evaluate the model
test_loss, test_acc = model.evaluate(X_test, y_test, verbose=2)
print(f"\nTest accuracy: {test_acc:.4f}")

# 7. Make predictions and visualize 5 samples
predictions = model.predict(X_test)

# Plot 5 test images, their predicted label, and the true label
fig, axes = plt.subplots(1, 5, figsize=(15,3))
for i in range(5):
    axes[i].imshow(X_test[i], cmap='gray')
    axes[i].set_title(f"True: {y_test[i]}\nPred: {np.argmax(predictions[i])}")
    axes[i].axis('off')
plt.show()
