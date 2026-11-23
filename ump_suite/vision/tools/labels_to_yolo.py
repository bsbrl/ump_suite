"""
Convert polygons from an annotation tool into YOLO segmentation labels.

Draw one polygon per object with the class names chorion, yolk, cell and needle
(one chorion, one yolk and one cell polygon per embryo; the cell mass may be
several polygons). This converts

    --coco FILE|DIR  a COCO instances JSON (CVAT, Label Studio, Roboflow, µSAM), or
                     a folder holding several (a Roboflow export has one per split);
                     repeatable
    --labelme DIR    a folder of labelme JSON files, one per image

Class names are matched case-insensitively; anything else is skipped and
reported. The class order in the written files is chorion=0, yolk=1, cell=2,
needle=3 whatever order the tool used, which is why a COCO export is safer than
a tool's own YOLO export (that one numbers the classes in the tool's order; if
you use it, copy the .txt files into the labels folder and run this with
neither option to check them).

An image with no polygons gets no label file: an export lists every image of
the task, labelled or not, and an empty file would teach the model that the
embryos in that frame are background. Brush masks (COCO RLE) are skipped and
counted; draw polygons, or convert masks to polygons before exporting.

Label files are named after the frames in --images, which the trainer matches to
manifest.csv by name. Roboflow renames each image on export, from
inject__t21__f000030.png to inject__t21__f000030_png.rf.<hash>.jpg; that suffix
is removed again. Export a Roboflow version without augmentations, whose copies
of one frame would overwrite its labels (refused), and without resizing to
another shape, which would put the outlines in the wrong place (refused when the
frames in --images show it).

    python3 -m ump_suite.vision.tools.labels_to_yolo --coco export.json \
        --images ~/embryo_labels/images --out ~/embryo_labels/labels
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from .. import CLASS_NAMES


_ROBOFLOW_SUFFIX = re.compile(r"^(?P<stem>.+)_(?:png|jpe?g|bmp|tiff?)\.rf\.[0-9a-fA-F]+$")


def original_stem(file_name) -> str:
    """Return the frame's own name, without the suffix a Roboflow export adds."""
    stem = Path(str(file_name)).stem
    match = _ROBOFLOW_SUFFIX.match(stem)
    return match.group("stem") if match else stem


def _png_size(path):
    """(width, height) from a PNG header, or None."""
    try:
        with open(path, "rb") as f:
            head = f.read(24)
    except OSError:
        return None
    if head[:8] != b"\x89PNG\r\n\x1a\n":
        return None
    return int.from_bytes(head[16:20], "big"), int.from_bytes(head[20:24], "big")


def coco_files(path: Path) -> list:
    """Return a COCO JSON, or every JSON in a folder (a Roboflow export: one per split)."""
    path = Path(path)
    if path.is_dir():
        files = sorted(path.rglob("*.json"))
        if not files:
            raise FileNotFoundError(f"no .json files in {path}")
        return files
    return [path]


def _norm_class(name):
    key = str(name).strip().lower()
    return CLASS_NAMES.index(key) if key in CLASS_NAMES else None


def _line(cls, points, w, h):
    coords = []
    for x, y in points:
        coords.append(f"{min(max(x / w, 0.0), 1.0):.5f} {min(max(y / h, 0.0), 1.0):.5f}")
    return f"{cls} " + " ".join(coords)


def from_coco(coco_path: Path, out_dir: Path, *, images_dir=None, seen=None):
    """
    Write one label file per labelled image; return (written, unlabelled, skipped).

    ``seen`` maps frame names already written (by an earlier file) to the export's
    name for them; a frame labelled twice is refused. With ``images_dir``, a label
    whose image has a different shape from its frame there is refused.
    """
    seen = {} if seen is None else seen
    data = json.loads(Path(coco_path).read_text())
    cats = {c["id"]: _norm_class(c["name"]) for c in data.get("categories", [])}
    skipped = Counter(
        c["name"] for c in data.get("categories", []) if _norm_class(c["name"]) is None
    )
    images = {im["id"]: im for im in data["images"]}
    lines = {im_id: [] for im_id in images}
    for ann in data.get("annotations", []):
        cls = cats.get(ann["category_id"])
        seg = ann.get("segmentation")
        if cls is None:
            continue
        if not isinstance(seg, list):
            skipped["<brush mask, not a polygon>"] += 1  # RLE needs pycocotools
            continue
        im = images[ann["image_id"]]
        for poly in seg:
            pts = list(zip(poly[0::2], poly[1::2]))
            if len(pts) >= 3:
                lines[ann["image_id"]].append(_line(cls, pts, im["width"], im["height"]))
    out_dir.mkdir(parents=True, exist_ok=True)
    written = 0
    for im_id, im in images.items():
        if not lines[im_id]:
            continue  # not labelled (yet)
        stem = original_stem(im["file_name"])
        if stem in seen:
            raise ValueError(
                f"frame {stem} is labelled twice ({seen[stem]} and {im['file_name']}): an "
                "export with augmentations? Export a version without augmentations.")
        seen[stem] = im["file_name"]
        frame = None if images_dir is None else _png_size(Path(images_dir) / f"{stem}.png")
        if frame is not None:
            w, h = float(im["width"]), float(im["height"])
            if abs(w / h - frame[0] / frame[1]) > 0.01 * frame[0] / frame[1]:
                raise ValueError(
                    f"{im['file_name']} is {im['width']}x{im['height']}, but the frame "
                    f"{stem}.png is {frame[0]}x{frame[1]}: the export was resized to another "
                    "shape, so the outlines would not land on the frame. Export without "
                    "resizing.")
        (out_dir / f"{stem}.txt").write_text("\n".join(lines[im_id]) + "\n")
        written += 1
    return written, len(images) - written, skipped


def from_labelme(folder: Path, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    skipped, n, unlabelled = Counter(), 0, 0
    for js in sorted(Path(folder).glob("*.json")):
        data = json.loads(js.read_text())
        w, h = data["imageWidth"], data["imageHeight"]
        lines = []
        for shape in data.get("shapes", []):
            cls = _norm_class(shape.get("label", ""))
            if cls is None:
                skipped[shape.get("label", "")] += 1
                continue
            if shape.get("shape_type", "polygon") != "polygon" or len(shape["points"]) < 3:
                continue
            lines.append(_line(cls, shape["points"], w, h))
        if not lines:
            unlabelled += 1
            continue
        stem = Path(data.get("imagePath", js.name)).stem
        (out_dir / f"{stem}.txt").write_text("\n".join(lines) + "\n")
        n += 1
    return n, unlabelled, skipped


def check(images_dir: Path, labels_dir: Path):
    """Count labels per class and list images without a label file."""
    counts, missing, empty = Counter(), [], []
    for im in sorted(
        q for q in images_dir.iterdir() if q.suffix.lower() in (".png", ".jpg", ".jpeg")
    ):
        lab = labels_dir / f"{im.stem}.txt"
        if not lab.exists():
            missing.append(im.name)
            continue
        rows = [r for r in lab.read_text().splitlines() if r.strip()]
        if not rows:
            empty.append(im.name)
        for r in rows:
            parts = r.split()
            cls = int(parts[0])
            if cls >= len(CLASS_NAMES) or (len(parts) - 1) % 2 or len(parts) < 7:
                raise ValueError(f"{lab.name}: bad line {r[:60]!r}")
            counts[CLASS_NAMES[cls]] += 1
    return counts, missing, empty


def orphan_labels(images_dir: Path, labels_dir: Path) -> list:
    """Label files with no frame of that name: their frames would not be trained on."""
    frames = {q.stem for q in Path(images_dir).iterdir()}
    return sorted(q.name for q in Path(labels_dir).glob("*.txt") if q.stem not in frames)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    src = p.add_mutually_exclusive_group()
    src.add_argument("--coco", type=Path, action="append",
                     help="COCO JSON or a folder of them (repeatable)")
    src.add_argument("--labelme", type=Path)
    p.add_argument("--images", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True, help="labels folder (YOLO .txt per image)")
    args = p.parse_args(argv)
    skipped = Counter()
    if args.coco:
        seen, n, unlabelled = {}, 0, 0
        for source in args.coco:
            for path in coco_files(source):
                written, without, skip = from_coco(path, args.out, images_dir=args.images,
                                                   seen=seen)
                n, unlabelled = n + written, unlabelled + without
                skipped.update(skip)
        print(f"[labels] {n} image(s) converted; {unlabelled} without polygons got no label file")
    elif args.labelme:
        n, unlabelled, skipped = from_labelme(args.labelme, args.out)
        print(f"[labels] {n} image(s) converted; {unlabelled} without polygons got no label file")
    if skipped:
        print(f"[labels] skipped (not a polygon of {', '.join(CLASS_NAMES)}): {dict(skipped)}")
    counts, missing, empty = check(args.images, args.out)
    print(f"[labels] objects per class: {dict(counts)}")
    print(f"[labels] {len(missing)} image(s) without a label file, {len(empty)} with an empty one")
    orphans = orphan_labels(args.images, args.out)
    if orphans:
        print(f"[labels][warn] {len(orphans)} label file(s) match no frame in {args.images}, "
              f"so they will not be trained on: {', '.join(orphans[:5])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
