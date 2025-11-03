import fiftyone as fo
import cv2
from PIL import Image
from pathlib import Path
import os
import tensorflow as tf
import numpy as np
import fiftyone.types as fot
from tqdm import tqdm

def export_from_dataset(dataset, mask_field: str, output_dir: str):
    # if dataset_name in fo.list_datasets():
    #     dataset = fo.load_dataset(dataset_name)
    # else:
    #     print(f"No dataset exists with the name {dataset_name}")

    # Create a view that only contains samples with a 'mask_field' field
    # This ensures you're only exporting the data you want
    view = dataset.exists(mask_field)

    view.export(
        export_dir=output_dir,
        dataset_type=fo.types.ImageSegmentationDirectory,
        label_field=mask_field,
        labels_path="masks",
    )

def create_train_test_split(raw_data_dir: str, raw_mask_dir: str, split_output_dir: str, train_size: float=0.9, val_size: float=0.05):
    """
    Split the data into train, test and validation splits.

    Args:
    raw_data_dir: path to the "data" folder containing your images.
    raw_mask_dir: path to the "masks" folder containing your masks.
    split_output_dir: path to the directory where you want the "train", "test" and "validation" folder.
    train_size: size of training split (in decimal, 0.90 for 90%) 
    val_size: size of validation split (in decimal, 0.05 for 5%)
    """

    os.makedirs(split_output_dir, exist_ok=True)

    image_mask_pairs = []
    for image_name_with_ext in os.listdir(raw_data_dir):
        img_name = os.path.splitext(Path(image_name_with_ext))[0]
        
        image_path = os.path.join(raw_data_dir, image_name_with_ext)
        mask_path = os.path.join(raw_mask_dir, img_name + ".png")

        if not os.path.exists(mask_path):
            # Skip this image if the mask is not found
            continue

        image_mask_pairs.append((image_path, mask_path))
    
    np.random.shuffle(image_mask_pairs)
    total_valid_pairs = len(image_mask_pairs)
    print(f"Found {total_valid_pairs} valid image-mask pairs")

    train_pairs = image_mask_pairs[: int(total_valid_pairs*train_size)]
    val_pairs = image_mask_pairs[len(train_pairs): len(train_pairs) + int(total_valid_pairs*val_size)]
    test_pairs = image_mask_pairs[len(train_pairs) + len(val_pairs): ]

    print(f"Splited into {len(train_pairs)} training pairs, {len(val_pairs)} validation pairs, {len(test_pairs)} test pairs")
    splits = {"train": train_pairs,
              "validation": val_pairs,
              "test": test_pairs}
    
    for split_name in splits.keys():
        image_folder_path = os.path.join(split_output_dir, split_name, "data")
        mask_folder_path = os.path.join(split_output_dir, split_name, "masks")
        os.makedirs(image_folder_path, exist_ok=True)
        os.makedirs(mask_folder_path, exist_ok=True)
        pairs = splits[split_name]

        for img_path, mask_path in tqdm(pairs):
            # Use Path to get the filename from the path and os.path.splitext to get the base name
            img_name_with_ext = Path(img_path).name
            img_base_name = os.path.splitext(img_name_with_ext)[0]
            
            # Read the images
            img = cv2.imread(img_path)
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            
            # Construct the save paths using a robust method
            img_save_path = os.path.join(image_folder_path, f"{img_base_name}.jpg")
            mask_save_path = os.path.join(mask_folder_path, f"{img_base_name}.png")
            
            # Check if the images were read correctly and then save
            if img is not None and mask is not None:
                cv2.imwrite(img_save_path, img)
                cv2.imwrite(mask_save_path, mask)
            else:
                print(f"Warning: Failed to read image or mask for {img_base_name}")      

def create_coco_dataset(root_path: str, dataset_name: str):
    SPLITS = ["train", "valid", "test"]
    datasets = []

    for split in SPLITS:
        split_dir = os.path.join(root_path, split)
        ds_name = f"{dataset_name}_{split}"
        if ds_name in fo.list_datasets():
            fo.delete_dataset(ds_name)
        
        dataset = fo.Dataset.from_dir(
            dataset_type=fot.COCODetectionDataset,
            data_path=split_dir,                          # where the images are
            labels_path=os.path.join(split_dir, "_annotations.coco.json"),  # COCO file
            label_types=["segmentations"], 
            tags=[split],
            name=ds_name,
        )
        datasets.append(dataset)
        print(f"Loaded {split} with {len(dataset)} samples")

    if not datasets:
        print("No datasets were loaded, nothing to merge. Please check paths.")
    else:
        if dataset_name in fo.list_datasets():
            print("Dataset exists")
            fo.delete_dataset(dataset_name)
            
            # Take the first dataset as the base for our final dataset
            final_dataset = datasets.pop(0)
            final_dataset.name = dataset_name
            final_dataset.persistent = True # Make it permanent

            # Now, merge the rest of the datasets into the final one
            for d in datasets:
                print(f"Merging '{d.name}'...")
                final_dataset.merge_samples(d)
                
                # Delete the temporary dataset now that it's merged
                d.delete()
                
        print(f"\nSuccessfully created final dataset '{dataset_name}' with {len(final_dataset)} total samples.")
        print("Sample tag counts:", final_dataset.count_sample_tags())
    return final_dataset

if __name__ == "__main__":
    COCO_DATASET_NAME = "PalmCOCODataset"
    PALM_DATASET_NAME = "palm-vein"
    PALM_MASK_FIELD = "corrected"
    COCO_MASK_FIELD = "ground_truth"
    COCO_ROOT_DIR = "data"
    OUTPUT_DIR = "raw-segmentation-data"
    SPLIT_OUTPUT_DIR = "segmentation-splits"

    datasets = []
    if COCO_DATASET_NAME not in fo.list_datasets():
        print("COCO Dataset not found, creating COCO dataset...")
        coco_ds = create_coco_dataset(root_path=COCO_ROOT_DIR, dataset_name=COCO_DATASET_NAME)
        print(f"COCO dataset created with {len(coco_ds)} samples")
    else:
        coco_ds = fo.load_dataset(COCO_DATASET_NAME)
        coco_ds.persistent = True
        print(f"Loaded {COCO_DATASET_NAME} dataset")
    
    if coco_ds:
        datasets.append(
            {
                "dataset": coco_ds,
                "name": COCO_DATASET_NAME,
                "mask_field": COCO_MASK_FIELD
            }
        )

    if PALM_DATASET_NAME not in fo.list_datasets():
        palm_ds = None
        print(f"{PALM_DATASET_NAME} dataset not found..")
    else:
        palm_ds = fo.load_dataset(PALM_DATASET_NAME)
        palm_ds.persistent = True
        print(f"Loaded {PALM_DATASET_NAME} dataset")
        palm_ds_filtered = palm_ds.match_tags(["training_v1.0", "training_v1.1"])

    if palm_ds:
        datasets.append(
            {
                "dataset": palm_ds_filtered,
                "name": PALM_DATASET_NAME,
                "mask_field": PALM_MASK_FIELD
            }
        )
    
    os.makedirs(name=OUTPUT_DIR, exist_ok=True)

    print("Exporting datasets...")
    for dataset in tqdm(datasets):
        print(f"---- Exporting {dataset["name"]} ----")
        export_from_dataset(dataset=dataset["dataset"], mask_field=dataset["mask_field"], output_dir=OUTPUT_DIR)
    print("Export Completed.")

    print("Spliting data into train, test and validation...")
    create_train_test_split(raw_data_dir=OUTPUT_DIR + "/data", raw_mask_dir=OUTPUT_DIR + "/masks", split_output_dir=SPLIT_OUTPUT_DIR)
    print("Splits completed...")

    # create_train_test_split(raw_data_dir=OUTPUT_DIR + "/data", raw_mask_dir=OUTPUT_DIR + "/masks", split_output_dir="segmentation-splits")
    
    # if DATASET_NAME in fo.list_datasets():
    #     dataset = fo.load_dataset(DATASET_NAME)
    #     print("Dataset loaded successfully..")
    #     print("Exporting Dataset...")
    #     export_from_dataset(dataset_name=DATASET_NAME, mask_field=MASK_FIELD, output_dir=OUTPUT_DIR)

    #     print("Spliting data into train, test and validation...")
    #     create_train_test_split(raw_data_dir=OUTPUT_DIR + "/data", raw_mask_dir=OUTPUT_DIR + "/masks", split_output_dir="segmentation-splits")
    #     print("Splits completed...")
    # else:
    #     print("Dataset not found")








