"""Checks for the geometry, schema validation and model shapes."""
import numpy as np
import torch

from collect_and_annotate import match_class, to_large_thumb, validate_coco
from dataset import letterbox_matrix, transform_boxes, transform_polygons
from train import TinyDetector, build_targets, detection_loss


def test_letterbox_maps_box():
    boxes, keep = transform_boxes([[0, 0, 200, 100]], letterbox_matrix(200, 100, 320), 320)
    assert keep.all()
    np.testing.assert_allclose(boxes[0], [0, 80, 320, 240])


def test_flip_box_and_polygon_agree():
    flip = np.array([[-1, 0, 100], [0, 1, 0], [0, 0, 1]], dtype=float)
    boxes, _ = transform_boxes([[10, 20, 30, 40]], flip, 100)
    np.testing.assert_allclose(boxes[0], [70, 20, 90, 40])
    assert transform_polygons([[10, 20, 30, 40]], flip, 100) == [[90, 20, 70, 40]]


def test_box_outside_canvas_is_dropped():
    shift = np.array([[1, 0, 500], [0, 1, 0], [0, 0, 1]], dtype=float)
    boxes, keep = transform_boxes([[10, 10, 50, 50]], shift, 100)
    assert len(boxes) == 0 and not keep.any()


def test_validator_rejects_bad_box():
    coco = {"info": {}, "categories": [{"id": 1}],
            "images": [{"id": 1, "width": 10, "height": 10}],
            "annotations": [{"id": 1, "image_id": 1, "category_id": 1, "bbox": [5, 5, 20, 2]}]}
    try:
        validate_coco(coco)
    except ValueError:
        return
    raise AssertionError("bad box accepted")


def test_label_and_url_helpers():
    assert match_class("integrated circuit") == 2
    assert match_class("capacitor connector") is None
    url = "https://upload.wikimedia.org/wikipedia/commons/thumb/a/ab/X.jpg/120px-X.jpg"
    assert to_large_thumb(url).endswith("/X.jpg/1280px-X.jpg")


def test_model_and_loss():
    model = TinyDetector(3)
    outputs = model(torch.randn(2, 3, 320, 320))
    assert outputs[0].shape == (2, 3, 40, 40)
    targets = [{"boxes": torch.tensor([[10.0, 10.0, 90.0, 60.0]]), "labels": torch.tensor([1])},
               {"boxes": torch.zeros((0, 4)), "labels": torch.zeros(0, dtype=torch.long)}]
    loss = detection_loss(outputs, build_targets(targets, 3, 40, "cpu"))[0]
    loss.backward()
    assert torch.isfinite(loss)


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("PASS", name)
