import tensorflow as tf
from tensorflow.keras import layers, models
import numpy as np
from tensorflow.keras.metrics import MeanIoU
import matplotlib.pyplot as plt
import os
from tensorflow.keras.utils import Sequence
from tensorflow.keras.callbacks import ModelCheckpoint, TensorBoard
import albumentations as A
import cv2

def double_conv_block(x, n_filters):
    x = layers.Conv2D(n_filters, 3, padding='same', activation='relu', kernel_initializer='he_normal')(x)
    x = layers.Conv2D(n_filters, 3, padding='same', activation='relu', kernel_initializer='he_normal')(x)
    return x

def downsample_block(x, n_filters):
    f = double_conv_block(x, n_filters)
    p = layers.MaxPool2D(2)(f)
    p = layers.Dropout(0.3)(p)
    return f, p

def upsample_block(x, conv_features, n_filters):
    x = layers.Conv2DTranspose(n_filters, 3, 2, padding='same')(x)
    x = layers.concatenate([x, conv_features])
    x = layers.Dropout(0.3)(x)
    x = double_conv_block(x, n_filters)
    return x

def build_unet_model(input_shape, output_channels):
    # input layer
    inputs = layers.Input(shape=input_shape)

    # encoder - downsample
    f1, p1 = downsample_block(inputs, 64)
    f2, p2 = downsample_block(p1, 128)
    f3, p3 = downsample_block(p2, 256)
    f4, p4 = downsample_block(p3, 512)

    # intermediate block
    intermediate_block = double_conv_block(p4, 1024)

    # decoder - upsample
    u6 = upsample_block(intermediate_block, f4, 512)
    u7 = upsample_block(u6, f3, 256)
    u8 = upsample_block(u7, f2, 128)
    u9 = upsample_block(u8, f1, 64)

    # output layer
    outputs = layers.Conv2D(output_channels, 1, activation='sigmoid')(u9)

    # unet model
    unet_model = tf.keras.models.Model(inputs, outputs, name='U-Net')

    return unet_model

class SegmentationDataGenerator(Sequence):
    def __init__(self, img_dir, mask_dir, img_size=(128, 128), batch_size=4, shuffle=True, augment=True):
        self.img_dir = img_dir
        self.mask_dir = mask_dir
        self.img_size = img_size
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.augment = augment

        # Keep only those image files that have corresponding masks
        all_files = [f for f in os.listdir(img_dir) if f.endswith((".jpg", ".png"))]
        self.filenames = [
            f for f in all_files if os.path.exists(os.path.join(mask_dir, os.path.splitext(f)[0] + ".png"))
        ]

        if len(self.filenames) == 0:
            raise ValueError(f"No valid image-mask pairs found in {img_dir} and {mask_dir}")
        
        # Define the augmentation pipeline
        self.transform = A.Compose([
            A.HorizontalFlip(p=0.5),
            A.ShiftScaleRotate(shift_limit=0.0625, scale_limit=0.1, rotate_limit=15, p=0.5),
            A.RandomBrightnessContrast(p=0.2),
            A.GaussNoise(p=0.1),
        ])

        self.on_epoch_end()

    def __len__(self):
        return int(np.ceil(len(self.filenames) / self.batch_size))

    def on_epoch_end(self):
        if self.shuffle:
            np.random.shuffle(self.filenames)

    def __getitem__(self, index):
        batch_files = self.filenames[index * self.batch_size:(index + 1) * self.batch_size]
        X, Y = [], []

        for fname in batch_files:
            img_path = os.path.join(self.img_dir, fname)
            mask_path = os.path.join(self.mask_dir, os.path.splitext(fname)[0] + ".png")

            if not os.path.exists(mask_path):
                continue

            img = cv2.imread(img_path)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

            if self.augment:
                transformed = self.transform(image=img, mask=mask)
                img = transformed['image']
                mask = transformed['mask']

            img = cv2.resize(img, self.img_size) / 255.0
            mask = cv2.resize(mask, self.img_size)
            mask = np.expand_dims(mask, axis=-1) / 255.0

            X.append(img)
            Y.append(mask)

        if len(X) == 0:
            next_index = (index + 1) % self.__len__()
            return self.__getitem__(next_index)

        return np.array(X), np.array(Y)

if __name__ == "__main__":
    # Paths and settings
    img_size = (128, 128)
    batch_size = 32
    EPOCHS = 20
    train_img_dir = "segmentation-splits/train/data"
    train_mask_dir = "segmentation-splits/train/masks"
    val_img_dir = "segmentation-splits/validation/data"
    val_mask_dir = "segmentation-splits/validation/masks"

    log_dir = "logs/unet2"
    os.makedirs("unet2_checkpoints", exist_ok=True)

    # Data generators
    train_gen = SegmentationDataGenerator(train_img_dir, train_mask_dir, img_size, batch_size)
    # Disable augmentation for the validation set
    val_gen = SegmentationDataGenerator(val_img_dir, val_mask_dir, img_size, batch_size, shuffle=False, augment=False)

    output_channels = 1

    model = build_unet_model(input_shape=(*img_size, 3), output_channels=output_channels)
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy', MeanIoU(num_classes=2)])
    model.summary()

    callbacks = [
        ModelCheckpoint(filepath="unet2_checkpoints/best_unet.keras", monitor="val_loss", mode="min", save_best_only=True, verbose=1),
        ModelCheckpoint(filepath="unet2_checkpoints/epoch_{epoch:02d}.keras", save_best_only=False, verbose=0),
        tf.keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=10, 
            restore_best_weights=True
        ),
        TensorBoard(log_dir=log_dir, histogram_freq=1)
    ]

    model.fit(train_gen,
          validation_data=val_gen,
          epochs=EPOCHS,
          callbacks=callbacks)

