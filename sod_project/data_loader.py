"""Dataset utilities for the Salient Object Detection project."""

from pathlib import Path
from typing import Dict, List, Sequence, Tuple, Union
from urllib.request import urlretrieve
import zipfile

import numpy as np
import tensorflow as tf
from PIL import Image
from sklearn.model_selection import train_test_split


IMG_SIZE = 128
BATCH_SIZE = 16
RANDOM_SEED = 42

PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_BASE_DIR = PROJECT_DIR

IMAGES_URL = "https://www.cse.cuhk.edu.hk/leojia/projects/hsaliency/data/ECSSD/images.zip"
MASKS_URL = "https://www.cse.cuhk.edu.hk/leojia/projects/hsaliency/data/ECSSD/ground_truth_mask.zip"

try:
    RESAMPLING = Image.Resampling
except AttributeError:
    RESAMPLING = Image


def create_folders(base_dir: Union[str, Path] = DEFAULT_BASE_DIR) -> Dict[str, Path]:
    """Create the project folder structure and return the important paths."""
    base = Path(base_dir)
    paths = {
        "base": base,
        "data": base / "data",
        "raw": base / "data" / "raw",
        "processed": base / "data" / "processed",
        "checkpoints": base / "checkpoints",
        "results": base / "results",
    }

    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)

    return paths


def download_file(url: str, destination: Path) -> Path:
    """Download a file only when it is missing."""
    if destination.exists():
        if zipfile.is_zipfile(destination):
            print(f"Using cached file: {destination}")
            return destination
        print(f"Cached file is invalid, redownloading: {destination}")
        destination.unlink()

    destination.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {url} -> {destination}")
    urlretrieve(url, destination)
    if not zipfile.is_zipfile(destination):
        raise ValueError(
            f"Downloaded file is not a valid zip archive: {destination}. "
            "Try downloading the ECSSD files manually in Colab and placing them in the raw data folder."
        )
    return destination


def download_ecssd(base_dir: Union[str, Path] = DEFAULT_BASE_DIR) -> Tuple[Path, Path]:
    """Download the ECSSD image and mask archives."""
    paths = create_folders(base_dir)
    images_zip = paths["raw"] / "ecssd_images.zip"
    masks_zip = paths["raw"] / "ecssd_masks.zip"

    download_file(IMAGES_URL, images_zip)
    download_file(MASKS_URL, masks_zip)

    return images_zip, masks_zip


def extract_zip_once(zip_path: Path, extract_dir: Path) -> Path:
    """Extract a zip file if the target folder does not already contain files."""
    if extract_dir.exists() and any(extract_dir.rglob("*")):
        print(f"Using extracted contents in: {extract_dir}")
        return extract_dir

    extract_dir.mkdir(parents=True, exist_ok=True)
    print(f"Extracting {zip_path.name} -> {extract_dir}")
    with zipfile.ZipFile(zip_path, "r") as zip_ref:
        zip_ref.extractall(extract_dir)

    return extract_dir


def unzip_dataset(base_dir: Union[str, Path] = DEFAULT_BASE_DIR) -> Tuple[Path, Path]:
    """Extract the ECSSD image and mask archives."""
    paths = create_folders(base_dir)
    images_zip, masks_zip = download_ecssd(base_dir)

    images_dir = extract_zip_once(images_zip, paths["raw"] / "images")
    masks_dir = extract_zip_once(masks_zip, paths["raw"] / "masks")

    return images_dir, masks_dir


def collect_files(root_dir: Path, suffixes: Sequence[str]) -> List[Path]:
    """Collect files under a directory by extension."""
    files: List[Path] = []
    suffixes = tuple(s.lower() for s in suffixes)
    for path in root_dir.rglob("*"):
        if path.is_file() and path.suffix.lower() in suffixes:
            files.append(path)
    return sorted(files)


def find_image_mask_files(images_dir: Union[str, Path], masks_dir: Union[str, Path]) -> Tuple[List[Path], List[Path]]:
    """Match ECSSD image files to saliency mask files by filename stem."""
    image_paths = collect_files(Path(images_dir), [".jpg", ".jpeg", ".png"])
    mask_paths = collect_files(Path(masks_dir), [".jpg", ".jpeg", ".png", ".bmp"])

    image_map = {path.stem: path for path in image_paths}
    mask_map = {path.stem: path for path in mask_paths}

    shared_names = sorted(set(image_map) & set(mask_map))
    if not shared_names:
        raise ValueError("No matched image and mask pairs were found.")

    missing_images = sorted(set(mask_map) - set(image_map))
    missing_masks = sorted(set(image_map) - set(mask_map))
    if missing_images or missing_masks:
        print(f"Skipped unmatched files. Missing images: {len(missing_images)}, missing masks: {len(missing_masks)}")

    matched_images = [image_map[name] for name in shared_names]
    matched_masks = [mask_map[name] for name in shared_names]

    print(f"Matched {len(matched_images)} image/mask pairs.")
    return matched_images, matched_masks


def load_and_preprocess(
    image_files: Sequence[Path],
    mask_files: Sequence[Path],
    img_size: int = IMG_SIZE,
) -> Tuple[np.ndarray, np.ndarray]:
    """Load, resize, normalize, and binarize images and masks."""
    x_data: List[np.ndarray] = []
    y_data: List[np.ndarray] = []

    for image_path, mask_path in zip(image_files, mask_files):
        image = Image.open(image_path).convert("RGB")
        image = image.resize((img_size, img_size), RESAMPLING.BILINEAR)
        image_array = np.asarray(image, dtype=np.float32) / 255.0

        mask = Image.open(mask_path).convert("L")
        mask = mask.resize((img_size, img_size), RESAMPLING.NEAREST)
        mask_array = np.asarray(mask, dtype=np.float32) / 255.0
        mask_array = (mask_array > 0.5).astype(np.float32)
        mask_array = np.expand_dims(mask_array, axis=-1)

        x_data.append(image_array)
        y_data.append(mask_array)

    return np.asarray(x_data, dtype=np.float32), np.asarray(y_data, dtype=np.float32)


def split_dataset(
    x_data: np.ndarray,
    y_data: np.ndarray,
    random_seed: int = RANDOM_SEED,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Split the data into train, validation, and test sets using 70/15/15."""
    x_train, x_temp, y_train, y_temp = train_test_split(
        x_data,
        y_data,
        test_size=0.30,
        random_state=random_seed,
        shuffle=True,
    )

    x_val, x_test, y_val, y_test = train_test_split(
        x_temp,
        y_temp,
        test_size=0.50,
        random_state=random_seed,
        shuffle=True,
    )

    return x_train, x_val, x_test, y_train, y_val, y_test


def _joint_random_crop(image: tf.Tensor, mask: tf.Tensor, padding: int = 20) -> Tuple[tf.Tensor, tf.Tensor]:
    """Apply a shared crop so the image and mask stay aligned."""
    combined = tf.concat([image, mask], axis=-1)
    combined = tf.image.resize_with_crop_or_pad(combined, IMG_SIZE + padding, IMG_SIZE + padding)
    combined = tf.image.random_crop(combined, size=[IMG_SIZE, IMG_SIZE, 4])
    return combined[:, :, :3], combined[:, :, 3:]


def augment_image(image: tf.Tensor, mask: tf.Tensor) -> Tuple[tf.Tensor, tf.Tensor]:
    """Baseline augmentation used for the first experiment."""
    image, mask = _joint_random_crop(image, mask)

    if tf.random.uniform(()) > 0.5:
        image = tf.image.flip_left_right(image)
        mask = tf.image.flip_left_right(mask)

    image = tf.image.random_brightness(image, max_delta=0.15)
    image = tf.clip_by_value(image, 0.0, 1.0)

    return image, mask


def augment_image_v2(image: tf.Tensor, mask: tf.Tensor) -> Tuple[tf.Tensor, tf.Tensor]:
    """Stronger augmentation used for the improved experiment."""
    image, mask = _joint_random_crop(image, mask)

    if tf.random.uniform(()) > 0.5:
        image = tf.image.flip_left_right(image)
        mask = tf.image.flip_left_right(mask)

    if tf.random.uniform(()) > 0.5:
        image = tf.image.flip_up_down(image)
        mask = tf.image.flip_up_down(mask)

    image = tf.image.random_brightness(image, max_delta=0.20)
    image = tf.image.random_contrast(image, lower=0.8, upper=1.2)
    image = tf.image.random_saturation(image, lower=0.8, upper=1.2)
    image = tf.clip_by_value(image, 0.0, 1.0)

    return image, mask


def create_tf_datasets(
    x_train: np.ndarray,
    x_val: np.ndarray,
    x_test: np.ndarray,
    y_train: np.ndarray,
    y_val: np.ndarray,
    y_test: np.ndarray,
    batch_size: int = BATCH_SIZE,
    improved: bool = False,
) -> Tuple[tf.data.Dataset, tf.data.Dataset, tf.data.Dataset]:
    """Create TensorFlow datasets for training, validation, and testing."""
    augmentation_fn = augment_image_v2 if improved else augment_image

    train_ds = tf.data.Dataset.from_tensor_slices((x_train, y_train))
    train_ds = train_ds.shuffle(len(x_train), seed=RANDOM_SEED, reshuffle_each_iteration=True)
    train_ds = train_ds.map(augmentation_fn, num_parallel_calls=tf.data.AUTOTUNE)
    train_ds = train_ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)

    val_ds = tf.data.Dataset.from_tensor_slices((x_val, y_val))
    val_ds = val_ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)

    test_ds = tf.data.Dataset.from_tensor_slices((x_test, y_test))
    test_ds = test_ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)

    return train_ds, val_ds, test_ds


def prepare_ecssd_arrays(
    base_dir: Union[str, Path] = DEFAULT_BASE_DIR,
    img_size: int = IMG_SIZE,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run the full ECSSD data pipeline and return the array splits."""
    images_dir, masks_dir = unzip_dataset(base_dir)
    image_files, mask_files = find_image_mask_files(images_dir, masks_dir)
    x_data, y_data = load_and_preprocess(image_files, mask_files, img_size=img_size)
    return split_dataset(x_data, y_data)


def prepare_ecssd_data(
    base_dir: Union[str, Path] = DEFAULT_BASE_DIR,
    img_size: int = IMG_SIZE,
    batch_size: int = BATCH_SIZE,
    improved: bool = False,
) -> Tuple[tf.data.Dataset, tf.data.Dataset, tf.data.Dataset, np.ndarray, np.ndarray]:
    """Return ready-to-train datasets plus test arrays for visualization."""
    x_train, x_val, x_test, y_train, y_val, y_test = prepare_ecssd_arrays(
        base_dir=base_dir,
        img_size=img_size,
    )
    train_ds, val_ds, test_ds = create_tf_datasets(
        x_train,
        x_val,
        x_test,
        y_train,
        y_val,
        y_test,
        batch_size=batch_size,
        improved=improved,
    )
    return train_ds, val_ds, test_ds, x_test, y_test


if __name__ == "__main__":
    x_train, x_val, x_test, y_train, y_val, y_test = prepare_ecssd_arrays()
    print("Train:", x_train.shape, y_train.shape)
    print("Validation:", x_val.shape, y_val.shape)
    print("Test:", x_test.shape, y_test.shape)
