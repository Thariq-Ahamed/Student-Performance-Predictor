from imblearn.over_sampling import SMOTE
from collections import Counter
import logging

logger = logging.getLogger(__name__)

def apply_smote(X, y, sampling_strategy="auto", k_neighbors=5, random_state=42):
    logger.info(f"Class distribution before SMOTE: {Counter(y)}")

    minority_count = min(Counter(y).values())
    safe_k = min(k_neighbors, minority_count - 1) if minority_count > 1 else 1

    smote = SMOTE(
        sampling_strategy=sampling_strategy,
        k_neighbors=safe_k,
        random_state=random_state
    )
    X_resampled, y_resampled = smote.fit_resample(X, y)

    logger.info(f"Class distribution after SMOTE: {Counter(y_resampled)}")
    return X_resampled, y_resampled
