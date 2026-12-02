from fastapi import APIRouter

from datasets.loaders import load_unified_dataset, validate_unified_dataset


router = APIRouter(prefix="/api/datasets", tags=["datasets"])


@router.get("")
async def datasets():
    frame = load_unified_dataset()
    errors, warnings = validate_unified_dataset(frame)
    dataset_counts = (
        frame["dataset"].value_counts().to_dict()
        if "dataset" in frame.columns
        else {}
    )
    category_counts = (
        frame["category"].value_counts().to_dict()
        if "category" in frame.columns
        else {}
    )
    return {
        "total": len(frame),
        "datasets": {
            str(name): int(count) for name, count in dataset_counts.items()
        },
        "categories": {
            str(name): int(count) for name, count in category_counts.items()
        },
        "errors": errors,
        "warnings": warnings,
    }
