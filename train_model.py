import os
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.utils import Sequence
from tensorflow.keras.metrics import MeanIoU
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import (
    Input, Conv2D, BatchNormalization, ReLU, MaxPool2D,
    Conv2DTranspose, concatenate
)
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import ModelCheckpoint, TensorBoard
import albumentations as A

# --- U-NET HELPER FUNCTIONS ---
def double_conv_block(inputs, out_channels):
    """A standard U-Net double convolutional block."""
    
    # First Conv -> BatchNorm -> ReLU
    x = Conv2D(out_channels, 3, padding='same', use_bias=False)(inputs)
    x = BatchNormalization()(x)
    x = ReLU()(x)
    
    # Second Conv -> BatchNorm -> ReLU
    x = Conv2D(out_channels, 3, padding='same', use_bias=False)(x)
    x = BatchNormalization()(x)
    x = ReLU()(x)
    
    return x

# --- MODIFIED BUILD MODEL FUNCTION WITH U-NET SKIP CONNECTIONS ---
def build_unet(input_shape, out_channels=1, features=[64, 128, 256, 512]):
    """
    Builds the U-Net model using the Keras Functional API.
    
    Args:
        input_shape (tuple): The shape of the input image (H, W, C).
        out_channels (int): The number of output channels (e.g., 1 for binary segmentation).
        features (list): The number of filters for the double conv blocks.
    
    Returns:
        tf.keras.Model: The compiled U-Net model.
    """
    inputs = Input(input_shape)
    
    # Store outputs for skip connections
    skip_connections = []
    x = inputs
    
    # --- Downsampling (Encoder) ---
    for feature in features:
        # 1. DoubleConv Block
        x = double_conv_block(x, feature)
        
        # 2. Store for Skip Connection
        skip_connections.append(x)
        
        # 3. Max Pooling
        x = MaxPool2D(pool_size=2, strides=2)(x)
        
    # --- Bottleneck ---
    # The bottleneck block uses the last feature size and doubles the output channels
    bottleneck_feature = features[-1] * 2
    x = double_conv_block(x, bottleneck_feature)
    
    # Reverse the skip connections list to go from largest to smallest feature map
    skip_connections = skip_connections[::-1]
    
    # --- Upsampling (Decoder) ---
    for idx, feature in enumerate(reversed(features)):
        # 1. Transposed Convolution (Upsampling)
        # Note: PyTorch uses ConvTranspose2d(feature*2, feature, kernel=2, stride=2)
        x = Conv2DTranspose(feature, kernel_size=2, strides=2, padding='same')(x)
        
        # Get the corresponding skip connection
        skip = skip_connections[idx]
        
        # 2. Skip Connection Concatenation
        # TensorFlow channels are on the last axis (-1), PyTorch on dim 1
        x = concatenate([skip, x], axis=-1)
        
        # 3. DoubleConv Block
        x = double_conv_block(x, feature)

    # --- Final Output Layer ---
    # The final Conv2D layer reduces features to the desired number of output channels
    # The final activation depends on the task (sigmoid for binary, softmax for multi-class)
    # Since your original output is 1 channel, we use sigmoid for binary segmentation (palm/not-palm)
    outputs = Conv2D(out_channels, 1, activation='sigmoid')(x)
    
    # Build the model
    model = Model(inputs=inputs, outputs=outputs)
    model.compile(
        optimizer='adam', 
        # Use binary_crossentropy for a single output channel (binary mask)
        loss='binary_crossentropy', 
        metrics=['accuracy', MeanIoU(num_classes=2)]
    )
    model.summary()
    return model


# --- ORIGINAL SCRIPT CONTINUES ---

class SegmentationDataGenerator(Sequence):
# ... (The rest of your SegmentationDataGenerator class code is unchanged)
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


# Paths and settings
img_size = (128, 128)
batch_size = 64
train_img_dir = "segmentation-splits/train/data"
train_mask_dir = "segmentation-splits/train/masks"
val_img_dir = "segmentation-splits/validation/data"
val_mask_dir = "segmentation-splits/validation/masks"

log_dir = "logs/unet"
os.makedirs("unet_checkpoints", exist_ok=True)

# Data generators
train_gen = SegmentationDataGenerator(train_img_dir, train_mask_dir, img_size, batch_size)
# Disable augmentation for the validation set
val_gen = SegmentationDataGenerator(val_img_dir, val_mask_dir, img_size, batch_size, shuffle=False, augment=False)

# Model setup: USING THE NEW UNET ARCHITECTURE
# Note: The original MobileNet input size should be divisible by 32. 
# While 128 is divisible by 32, using 160x160 often works better with MobileNetV2.
model = build_unet((*img_size, 3)) 
checkpoint_best = ModelCheckpoint(filepath="unet_checkpoints/best_unet.keras", monitor="val_loss", mode="min", save_best_only=True, verbose=1)
checkpoint_epoch = ModelCheckpoint(filepath="unet_checkpoints/epoch_{epoch:02d}.keras", save_best_only=False, verbose=0)
early_stopping = tf.keras.callbacks.EarlyStopping(
    monitor='val_loss',
    patience=10, 
    restore_best_weights=True
)

# Training
model.fit(train_gen,
          validation_data=val_gen,
          epochs=20,
          callbacks=[checkpoint_best, checkpoint_epoch, early_stopping, TensorBoard(log_dir=log_dir, histogram_freq=1)])