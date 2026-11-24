"""Export native-resolution tiles and reproducible grouped YOLO splits."""

import csv

import numpy as np
import yaml
from PIL import Image


def labels_for_tile(boxes, x, y, size):
    origin = np.array([x, y])
    start = np.clip(boxes[:, :2] - origin, 0, size)
    end = np.clip(boxes[:, 2:] - origin, 0, size)
    visible = (end > start).all(axis=1)
    start, end = start[visible], end[visible]
    return np.column_stack(((start + end) / 2, end - start)) / size


def export_hf_folds(source, output, fold_count, patient_by_slide, *, tile_size, seed):
    with (source / "roi_manifest.csv").open(newline="", encoding="utf-8-sig") as handle:
        rois = list(csv.DictReader(handle))
    classes = (source / "classes.txt").read_text(encoding="utf-8-sig").splitlines()
    artifact_id = classes.index("artifact")
    group_by_slide = {
        row["slide_id"]: patient_by_slide.get(row["slide_id"], row["slide_id"])
        for row in rois
    }
    groups = sorted(set(group_by_slide.values()))
    if not 2 <= fold_count <= len(groups):
        raise ValueError(
            "Choose between two folds and the number of slide or patient groups."
        )
    shuffled_groups = np.random.default_rng(seed).permutation(groups)
    fold_by_group = {
        group: fold
        for fold, partition in enumerate(np.array_split(shuffled_groups, fold_count), 1)
        for group in partition
    }

    (output / "images").mkdir(parents=True)
    (output / "labels").mkdir()
    tiles = []
    for row in rois:
        image_path = source / row["image_path"]
        label_path = source / row["label_path"]
        lines = label_path.read_text(encoding="utf-8").splitlines()
        labels = np.array(
            [line.split() for line in lines if line.strip()], dtype=float
        ).reshape(-1, 5)
        labels = labels[labels[:, 0] != artifact_id, 1:]
        slide_id = row["slide_id"]
        group = group_by_slide[slide_id]
        with Image.open(image_path) as image:
            width, height = image.size
            if width % tile_size or height % tile_size:
                raise ValueError(
                    f"{image_path.name} does not tile exactly at {tile_size}px."
                )
            centers = labels[:, :2] * [width, height]
            half_sizes = labels[:, 2:] * [width, height] / 2
            boxes = np.column_stack((centers - half_sizes, centers + half_sizes))
            for y in range(0, height, tile_size):
                for x in range(0, width, tile_size):
                    stem = f"{image_path.stem}_x{x}_y{y}"
                    tile_image = output / "images" / f"{stem}.png"
                    tile_label = output / "labels" / f"{stem}.txt"
                    tile_boxes = labels_for_tile(boxes, x, y, tile_size)
                    image.crop((x, y, x + tile_size, y + tile_size)).save(tile_image)
                    tile_label.write_text(
                        "".join(
                            "0 " + " ".join(f"{value:.8f}" for value in box) + "\n"
                            for box in tile_boxes
                        ),
                        encoding="utf-8",
                    )
                    tiles.append(
                        {
                            "slide_id": slide_id,
                            "group": group,
                            "roi_id": row["roi_id"],
                            "fold": fold_by_group[group],
                            "image": tile_image.relative_to(output).as_posix(),
                            "label": tile_label.relative_to(output).as_posix(),
                            "box_count": len(tile_boxes),
                        }
                    )

    with (output / "tile_manifest.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(tiles[0]))
        writer.writeheader()
        writer.writerows(tiles)

    def write_image_list(name, records):
        path = output / f"{name}.txt"
        path.write_text(
            "".join(f"./{row['image']}\n" for row in records), encoding="utf-8"
        )
        return path.name

    def write_yaml(name, train_list, val_list):
        path = output / f"{name}.yaml"
        path.write_text(
            yaml.safe_dump(
                {
                    "path": output.resolve().as_posix(),
                    "train": train_list,
                    "val": val_list,
                    "names": {0: "cell"},
                }
            ),
            encoding="utf-8",
        )
        return path

    fold_yamls = {}
    for fold in range(1, fold_count + 1):
        train = [row for row in tiles if row["fold"] != fold]
        val = [row for row in tiles if row["fold"] == fold]
        if not all(any(row["box_count"] for row in split) for split in (train, val)):
            raise ValueError(f"Fold {fold} needs annotated cells in both splits.")
        fold_yamls[fold] = write_yaml(
            f"fold_{fold}",
            write_image_list(f"fold_{fold}_train", train),
            write_image_list(f"fold_{fold}_val", val),
        )
        held_out_groups = len({row["group"] for row in val})
        print(
            f"Fold {fold}: {len(train)} training tiles, {len(val)} tiles held out from {held_out_groups} groups."
        )

    all_images = write_image_list("all_images", tiles)
    full_yaml = write_yaml("all_patients", all_images, all_images)
    return fold_yamls, full_yaml
