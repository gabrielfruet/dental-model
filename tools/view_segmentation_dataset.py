import sys
from pathlib import Path
from typing import Literal

import click
import cv2
import numpy as np
import supervision as sv

from core.datasets.yolo import YOLOSegmentationDatasetNumpy


@click.command()
@click.argument(
    "dataset_path", type=click.Path(exists=True, file_okay=False, path_type=Path)
)
@click.option(
    "--split",
    type=click.Choice(["train", "val", "test", None]),
    default=None,
    help="Dataset split to view (train, val, test)",
)
def view_dataset(
    dataset_path: Path, split: Literal["train", "test", "val"] | None = None
):
    dataset = YOLOSegmentationDatasetNumpy(dataset_path, split=split)

    categories = dataset.notes.get("categories", [])
    id_to_name = {cat["id"]: cat["name"] for cat in categories}

    mask_annotator = sv.MaskAnnotator()
    box_annotator = sv.BoxAnnotator()
    try:
        label_annotator = sv.LabelAnnotator()
    except AttributeError:
        label_annotator = None

    cv2.namedWindow("Dataset Viewer", cv2.WINDOW_NORMAL)

    for i in range(len(dataset)):
        sample = dataset[i]
        image = sample.image
        mask = sample.mask

        xyxy_list = []
        mask_list = []
        class_id_list = []

        H, W, C = mask.shape

        for class_id in range(C):
            class_mask = mask[..., class_id].astype(np.uint8)
            if np.any(class_mask):
                contours, _ = cv2.findContours(
                    class_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                )
                for contour in contours:
                    if cv2.contourArea(contour) < 1:
                        continue
                    x, y, w, h = cv2.boundingRect(contour)
                    xyxy_list.append([x, y, x + w, y + h])

                    instance_mask = np.zeros((H, W), dtype=np.uint8)
                    cv2.drawContours(
                        instance_mask, [contour], -1, (1,), thickness=cv2.FILLED
                    )
                    mask_list.append(instance_mask.astype(bool))
                    class_id_list.append(class_id)

        annotated_image = image.copy()

        if xyxy_list:
            detections = sv.Detections(
                xyxy=np.array(xyxy_list),
                mask=np.array(mask_list),
                class_id=np.array(class_id_list),
            )

            annotated_image = mask_annotator.annotate(
                scene=annotated_image, detections=detections
            )
            annotated_image = box_annotator.annotate(
                scene=annotated_image, detections=detections
            )

            if label_annotator and detections.class_id is not None:
                labels = [
                    f"{id_to_name.get(class_id, str(class_id))}"
                    for class_id in detections.class_id
                ]
                annotated_image = label_annotator.annotate(
                    scene=annotated_image, detections=detections, labels=labels
                )

        cv2.imshow("Dataset Viewer", annotated_image)
        key = cv2.waitKey(0)
        if key == 27 or key == ord("q"):
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    view_dataset()
