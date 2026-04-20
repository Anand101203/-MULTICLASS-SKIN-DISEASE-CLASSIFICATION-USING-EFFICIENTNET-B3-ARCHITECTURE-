"""
Disease class labels for skin disease classification (7 classes).
Index order must match the order used during training in the Colab notebook.
"""

# Short codes used in training (label_cols in notebook)
CLASS_CODES = [
    "MEL",    # 0 - Melanoma
    "NV",     # 1 - Nevus
    "BCC",    # 2 - Basal Cell Carcinoma
    "AKIEC",  # 3 - Actinic Keratosis
    "BKL",    # 4 - Benign Keratosis
    "DF",     # 5 - Dermatofibroma
    "VASC",   # 6 - Vascular Lesion
]

# Human-readable display names (for API response and frontend)
CLASS_NAMES = [
    "Melanoma",
    "Nevus",
    "Basal Cell Carcinoma",
    "Actinic Keratosis",
    "Benign Keratosis",
    "Dermatofibroma",
    "Vascular Lesion",
]

# Index -> display name mapping
INDEX_TO_NAME: dict[int, str] = {i: name for i, name in enumerate(CLASS_NAMES)}

# Display name -> index (for consistency checks)
NAME_TO_INDEX: dict[str, int] = {name: i for i, name in enumerate(CLASS_NAMES)}

NUM_CLASSES = len(CLASS_NAMES)


def get_class_name(index: int) -> str:
    """Return display name for a class index."""
    if 0 <= index < NUM_CLASSES:
        return CLASS_NAMES[index]
    raise ValueError(f"Invalid class index: {index}")


def get_all_class_names() -> list[str]:
    """Return list of all display names in index order."""
    return CLASS_NAMES.copy()
