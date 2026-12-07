from pathlib import Path
from sklearn.model_selection import train_test_split
from PIL import Image
import tensorflow as tf
from tensorflow.keras import layers, models
import os
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix

source_directory = Path('/data/csci460/BTD')

# get img dimensions from PIL to determine HxW from one img to resize to a standard
with Image.open('/data/csci460/BTD/yes/y0.jpg') as img:
    img_height, img_width = img.size[1], img.size[0]
    
file_paths = []
labels = []

label_map = {'yes':1,'no':0} # mapping for labels
# enumerate through each (yes,no) directory, assign label_map to imgs
for clss, label in label_map.items():
    for file_path in (source_directory / clss).glob('*.jpg'):
        file_paths.append(str(file_path))
        labels.append(label)

# train/test/validation split (70-15-15 split)
pre_val_training_paths, testing_paths, pre_val_training_labels, testing_labels = train_test_split(
        file_paths,
        labels,
        test_size = 0.15,
        stratify = labels,
        random_state = 43021)

training_paths, validation_paths, training_labels, validation_labels = train_test_split(
        pre_val_training_paths,
        pre_val_training_labels,
        test_size = 0.1765,
        stratify = pre_val_training_labels,
        random_state = 12345)

# load and preprocess imgs then using tensorflows dataset feature along with caching to cache preprocess
# items referenced: https://github.com/GoogleCloudPlatform/training-data-analyst/blob/master/courses/machine_learning/deepdive2/introduction_to_tensorflow/solutions/load_images_tf.data.ipynb
# and: https://www.tensorflow.org/tutorials/load_data/images#configure_the_dataset_for_performance
def load_and_preprocess_img(path, label):
    img = tf.io.read_file(path)
    img = tf.image.decode_jpeg(img, channels = 3)
    img = tf.image.convert_image_dtype(img, tf.float32)
    img = tf.image.resize(img, [img_height, img_width])
    #parts = tf.strings.split(path, os.path.sep)
    #label = tf.argmax(parts[-1] == ['yes','no'])
    return img, label

def create_dataset(paths, labels, is_training = False):
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    # if training data, shuffle data
    if is_training:
        ds.shuffle(buffer_size=len(paths), seed = 45431)
    ds = ds.map(load_and_preprocess_img, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(32).prefetch(tf.data.AUTOTUNE)
    return ds

training_ds = create_dataset(training_paths, training_labels, is_training=True)
validation_ds = create_dataset(validation_paths, validation_labels)
testing_ds = create_dataset(testing_paths, testing_labels)

# referenced from: https://www.tensorflow.org/tutorials/images/cnn
# and the example code provided in bb.
model = models.Sequential()
model.add(layers.Conv2D(32, (3,3), activation = 'relu', input_shape=(img_height, img_width, 3)))
model.add(layers.MaxPooling2D((2,2)))
model.add(layers.Conv2D(64,(3,3), activation = 'relu'))
model.add(layers.MaxPooling2D((2,2)))
model.add(layers.Conv2D(64,(3,3), activation = 'relu'))

model.add(layers.Flatten())
model.add(layers.Dense(64, activation='relu'))
model.add(layers.Dense(2, activation='softmax'))

loss_function = tf.keras.losses.SparseCategoricalCrossentropy() # changed from Categorical to keep integer labels

opt = tf.keras.optimizers.SGD(learning_rate=0.01)
model.compile(optimizer=opt,
              loss=loss_function,
              metrics=['accuracy'])

history = model.fit(training_ds, epochs = 9, 
                    validation_data = validation_ds)
testing_loss, testing_acc = model.evaluate(testing_ds, verbose=2)

def evaluate_classes(model, dataset):
    true_labels = []
    predicted_labels = []
    for images, labels in dataset:
        predictions = model.predict(images, verbose=0)
        predicted_labels.extend(
            np.argmax(predictions, axis=1)
        )
        true_labels.extend(labels.numpy())
    print(classification_report(
        true_labels,
        predicted_labels,
        labels=[0, 1],
        target_names=['no', 'yes'],
        zero_division=0
    ))
    print("Confusion Matrix:")
    print(confusion_matrix(true_labels, predicted_labels))

evaluate_classes(model, testing_ds)

plt.figure(figsize=(10, 6))
plt.plot(
    history.history['accuracy'],
    label='Training accuracy'
)
plt.plot(
    history.history['val_accuracy'],
    label='Validation accuracy'
)
plt.axhline(
    y=testing_acc,
    color='red',
    linestyle='--',
    label='Testing accuracy'
)
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.title('CNN Training and Validation Accuracy')
plt.ylim([0, 1])
plt.legend(loc='lower right')
plt.grid(True)
plt.savefig('training_results.pdf', format='pdf', bbox_inches='tight')
plt.close()
#print(testing_acc)
