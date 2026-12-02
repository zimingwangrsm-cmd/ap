"""Text and image controls; the command-line interface calculates A/Z."""
from __future__ import annotations
from typing import Any
from pathlib import Path
from io import BytesIO
import hashlib
import html
import re
import numpy as np
from PIL import Image, ImageOps


_TAG_RE = re.compile(r"<[^>]+>")


_SPACE_RE = re.compile(r"\s+")


_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+|[\r\n]+")


_ENTITY_RE = re.compile(r"\b[A-ZÄÖÜ][A-Za-zÄÖÜäöüßẞ-]{2,}\b")


_NUMBER_RE = re.compile(
    r"(?<!\w)(?:\d{1,4}(?:[.,]\d{1,3})*(?:\s?(?:%|€|EUR|Euro|km|kg|Mio\.?|Mrd\.?))?)(?!\w)",
    flags=re.IGNORECASE,
)


_ENTITY_STOPWORDS = {
    "aber",
    "alle",
    "auch",
    "auf",
    "aus",
    "bei",
    "das",
    "dem",
    "den",
    "der",
    "des",
    "die",
    "dies",
    "diese",
    "dieser",
    "ein",
    "eine",
    "einer",
    "für",
    "gegen",
    "im",
    "in",
    "mit",
    "nach",
    "nicht",
    "oder",
    "seit",
    "sich",
    "und",
    "unter",
    "vom",
    "von",
    "vor",
    "wie",
    "zum",
    "zur",
}


def _clean_text(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    return _SPACE_RE.sub(" ", html.unescape(_TAG_RE.sub(" ", value))).strip()


def extract_fact_clues(
    text: str, minimum_entity_characters: int = 3
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Return deterministic entity-like and numeric clue sets."""
    cleaned = _clean_text(text)
    entities = {
        token.casefold()
        for token in _ENTITY_RE.findall(cleaned)
        if len(token) >= minimum_entity_characters and token.casefold() not in _ENTITY_STOPWORDS
    }
    numbers = {
        _SPACE_RE.sub("", token).casefold().replace("euro", "eur")
        for token in _NUMBER_RE.findall(cleaned)
    }
    return tuple(sorted(entities)), tuple(sorted(numbers))


_TOKEN_RE = re.compile(r"[A-Za-zÄÖÜäöüßẞ]+(?:[-'][A-Za-zÄÖÜäöüßẞ]+)*|\d+(?:[.,]\d+)*")


_ALPHA_RE = re.compile(r"^[A-Za-zÄÖÜäöüßẞ]+(?:[-'][A-Za-zÄÖÜäöüßẞ]+)*$")


_DIGIT_RE = re.compile(r"^\d")


_QUOTE_RE = re.compile(r"[\"“”„«»‹›]")


def text_explicit_features(value: str) -> np.ndarray:
    """Return ten length-normalized/basic style features for one text."""

    cleaned = _clean_text(value)
    if not cleaned:
        raise ValueError("Formal body/headline text must be nonempty")
    tokens = _TOKEN_RE.findall(cleaned)
    if not tokens:
        raise ValueError("Formal body/headline text must contain at least one regex token")
    alpha = [token for token in tokens if _ALPHA_RE.fullmatch(token)]
    digit = [token for token in tokens if _DIGIT_RE.match(token)]
    sentences = [part for part in _SENTENCE_RE.split(cleaned) if part.strip()]
    denominator = float(len(tokens))
    alpha_denominator = float(max(len(alpha), 1))
    entities, numbers = extract_fact_clues(cleaned)
    values = np.asarray(
        [
            sum(len(token) for token in alpha) / alpha_denominator,
            len(tokens) / float(max(len(sentences), 1)),
            sum(len(token) >= 10 for token in alpha) / alpha_denominator,
            len(digit) / denominator,
            sum(len(token) > 1 and token.isupper() for token in alpha) / alpha_denominator,
            100.0 * cleaned.count("!") / denominator,
            100.0 * cleaned.count("?") / denominator,
            100.0 * len(_QUOTE_RE.findall(cleaned)) / denominator,
            100.0 * len(entities) / denominator,
            100.0 * len(numbers) / denominator,
        ],
        dtype=np.float32,
    )
    if values.shape != (10,) or not np.isfinite(values).all():
        raise ValueError("Text explicit feature transform produced invalid values")
    return values


def _image_saturation(rgb: np.ndarray) -> np.ndarray:
    maximum = np.max(rgb, axis=2)
    minimum = np.min(rgb, axis=2)
    return np.divide(
        maximum - minimum,
        maximum,
        out=np.zeros_like(maximum, dtype=np.float32),
        where=maximum > 0,
    )


def image_explicit_features(path: Path, expected_sha256: str) -> np.ndarray:
    """Verify and summarize one eligible raw image with a fixed Pillow chain."""

    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise ValueError("Eligible image bytes disagree with image-status SHA256")
    with Image.open(BytesIO(raw)) as opened:
        image = ImageOps.exif_transpose(opened).convert("RGB")
        image.thumbnail((256, 256), Image.Resampling.LANCZOS)
        rgb = np.asarray(image, dtype=np.float32) / 255.0
    if rgb.ndim != 3 or rgb.shape[2] != 3 or not rgb.size:
        raise ValueError("Eligible image transform produced an invalid RGB array")
    luminance = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    values = np.asarray(
        [
            float(np.mean(luminance)),
            float(np.std(luminance)),
            float(np.mean(_image_saturation(rgb))),
        ],
        dtype=np.float32,
    )
    if not np.isfinite(values).all():
        raise ValueError("Eligible image explicit feature transform produced nonfinite values")
    return values


Z_NAMES = ("thirds", "diagonal", "pixel_complexity", "color_entropy", "log_pixels", "log_aspect")
PALETTE = np.array(
    [
        (0, 0, 0),
        (128, 0, 0),
        (0, 128, 0),
        (128, 128, 0),
        (0, 0, 128),
        (128, 0, 128),
        (0, 128, 128),
        (192, 192, 192),
        (128, 128, 128),
        (255, 0, 0),
        (0, 255, 0),
        (255, 255, 0),
        (0, 0, 255),
        (255, 0, 255),
        (0, 255, 255),
        (255, 255, 255),
    ],
    dtype=np.float32,
)


def load_rgb(path):
    with Image.open(path) as im:
        return ImageOps.exif_transpose(im).convert("RGB")


def resized(im, long_edge=256):
    w, h = im.size
    s = long_edge / max(w, h)
    return im.resize((max(1, round(w * s)), max(1, round(h * s))), Image.Resampling.LANCZOS)


def composition(im):
    import cv2
    from skimage.segmentation import slic

    if not hasattr(cv2, "saliency"):
        return (np.nan, np.nan), None, "opencv_saliency_unavailable"
    a = np.asarray(im)
    grey = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY)
    if float(grey.std()) < 1e-8:
        return (np.nan, np.nan), None, "constant_image_no_salient_region"
    detector = cv2.saliency.StaticSaliencySpectralResidual_create()
    detector.setImageWidth(64)
    detector.setImageHeight(64)
    ok, sal = detector.computeSaliency(cv2.cvtColor(a, cv2.COLOR_RGB2BGR))
    if not ok or not np.isfinite(sal).all() or np.ptp(sal) <= 1e-8:
        return (np.nan, np.nan), None, "saliency_failed"
    seg = slic(
        a,
        n_segments=10,
        compactness=10,
        max_num_iter=10,
        sigma=1,
        convert2lab=True,
        enforce_connectivity=True,
        min_size_factor=0.5,
        max_size_factor=3,
        slic_zero=False,
        start_label=0,
        channel_axis=-1,
    )
    labs = np.unique(seg)
    means = np.array([sal[seg == v].mean() for v in labs])
    chosen = labs[np.argmax(means)]
    yy, xx = np.where(seg == chosen)
    h, w = seg.shape
    x = (float(xx.mean()) + 0.5) / w
    y = (float(yy.mean()) + 0.5) / h
    thirds = -min(np.hypot(x - a, y - b) for a in (1 / 3, 2 / 3) for b in (1 / 3, 2 / 3))
    # Distance to a pixel-coordinate diagonal / pixel-coordinate diagonal length.
    diagonal = -min(abs(x - y), abs(x + y - 1)) * w * h / (w * w + h * h)
    return (
        (float(thirds), float(diagonal)),
        dict(centroid=[x, y], segments=int(len(labs)), chosen_mask=seg == chosen),
        None,
    )


def features(im):
    width, height = im.size
    small = resized(im)
    buf = BytesIO()
    small.save(buf, format="JPEG", quality=90, subsampling=0, optimize=False, progressive=False)
    pixel = 100 * len(buf.getvalue()) / (90 * small.width * small.height)
    a = np.asarray(small, dtype=np.float32).reshape(-1, 3)
    counts = np.zeros(16, dtype=np.int64)
    for start in range(0, len(a), 8192):
        labels = np.argmin(((a[start : start + 8192, None] - PALETTE[None]) ** 2).sum(2), axis=1)
        counts += np.bincount(labels, minlength=16)
    p = counts[counts > 0] / len(a)
    entropy = float(-(p * np.log(p)).sum() / np.log(16))
    geom, detail, reason = composition(small)
    z = np.array([*geom, pixel, entropy, np.log(width * height), np.log(width / height)], float)
    return z, detail, reason


def nima_model(weights, threads=4):
    import tensorflow as tf

    tf.config.set_visible_devices([], "GPU")
    tf.config.threading.set_inter_op_parallelism_threads(1)
    tf.config.threading.set_intra_op_parallelism_threads(threads)
    tf.random.set_seed(20260923)
    base = tf.keras.applications.MobileNet(
        input_shape=(224, 224, 3), weights=None, include_top=False, pooling="avg"
    )
    x = tf.keras.layers.Dropout(0)(base.output)
    model = tf.keras.Model(base.inputs, tf.keras.layers.Dense(10, activation="softmax")(x))
    model.load_weights(str(weights))
    return model


def nima_batch(model, images):
    # Matches upstream load_image: Keras load_img default nearest interpolation.
    x = np.stack(
        [
            np.asarray(im.resize((224, 224), Image.Resampling.NEAREST), dtype=np.float32)
            for im in images
        ]
    )
    p = np.asarray(model(x / 127.5 - 1, training=False), dtype=np.float64)
    if (
        p.shape != (len(images), 10)
        or not np.isfinite(p).all()
        or (p < 0).any()
        or not np.allclose(p.sum(1), 1, atol=1e-5)
    ):
        raise ValueError("Invalid NIMA distribution")
    return p, p @ np.arange(1, 11)


def main(argv=None):
    """Run A/Z separately in the frozen TensorFlow/OpenCV environment."""
    import argparse
    import ast
    from collections import Counter, defaultdict
    import csv
    import hashlib
    import json
    from pathlib import Path
    from zipfile import ZipFile
    from encoder import PINS, checked, key, sha
    from inputs import parse_shares

    parser = argparse.ArgumentParser(description=main.__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--validate-only", action="store_true")
    mode.add_argument("--generate", action="store_true")
    parser.add_argument("--cmfeed-csv", type=Path, required=True)
    parser.add_argument("--images-zip", type=Path, required=True)
    parser.add_argument("--nima-weights", type=Path, required=True)
    parser.add_argument(
        "--output-file", type=Path, help="New private visual.npz; required with --generate"
    )
    args = parser.parse_args(argv)
    if args.generate and args.output_file is None:
        parser.error("--generate requires --output-file")
    for path, pin in [
        (args.cmfeed_csv, "csv"),
        (args.images_zip, "zip"),
        (args.nima_weights, "nima"),
    ]:
        checked(path, PINS[pin])
    byid, shares, bad = {}, defaultdict(set), set()
    with args.cmfeed_csv.open(newline="") as handle:
        for row in csv.DictReader(handle):
            pid = row["Id"]
            fields = {k: row[k] for k in ["Post", "News_text", "News_link", "News_Images"]}
            if pid in byid and fields != byid[pid]:
                bad.add(pid)
            byid[pid] = fields
            shares[pid].add(parse_shares(row["Post_shares"]))
    ids = [
        pid
        for pid in sorted(byid, key=lambda p: key("cmfeed|" + p))
        if pid not in bad
        and byid[pid]["Post"].strip()
        and byid[pid]["News_text"].strip()
        and None not in shares[pid]
        and len(shares[pid]) == 1
    ]
    if len(ids) != 1873:
        raise ValueError("Frozen retained-row count differs")
    selected, members = [], {}
    with ZipFile(args.images_zip) as archive:
        entries = set(archive.namelist())
        for pid in ids:
            paths = ast.literal_eval(byid[pid]["News_Images"])
            if not isinstance(paths, list) or not all(isinstance(p, str) for p in paths):
                raise ValueError("Malformed image list")
            chosen = ""
            for path in paths:
                member = path.removeprefix("Images/") + ".jpeg"
                if member not in entries:
                    continue
                data = archive.read(member)
                try:
                    with Image.open(BytesIO(data)) as image:
                        image.verify()
                except Exception:
                    continue
                chosen = hashlib.sha256(data).hexdigest()
                members[chosen] = member
                break
            selected.append(chosen)
        available = sum(bool(h) for h in selected)
        if available != 1850:
            raise ValueError("Frozen image-availability count differs")
        summary = dict(
            rows=len(ids),
            image_available=available,
            unique_selected_images=len(members),
            inference_executed=False,
        )
        if args.validate_only:
            print(json.dumps(dict(status="validated_without_inference_or_writes", **summary)))
            return 0
        if args.output_file.exists():
            raise ValueError("Output file exists; choose a new private path")
        import cv2

        if not hasattr(cv2, "saliency"):
            raise RuntimeError(
                "Install the pinned opencv-contrib-python-headless in the visual environment; cv2.saliency is required."
            )
        model, results, reasons = nima_model(args.nima_weights, threads=4), {}, Counter()
        ordered = sorted(members, key=lambda h: key("EDIT-U2-development|" + h))
        for start in range(0, len(ordered), 32):
            batch = ordered[start : start + 32]
            images = []
            for h in batch:
                with Image.open(BytesIO(archive.read(members[h]))) as image:
                    images.append(ImageOps.exif_transpose(image).convert("RGB"))
            zvalues = [features(image) for image in images]
            probabilities, means = nima_batch(model, images)
            for h, (z, _, reason), probability, mean in zip(batch, zvalues, probabilities, means):
                results[h] = np.r_[mean, z], probability
                if reason:
                    reasons[reason] += 1
            for image in images:
                image.close()
    az, distribution = np.full((len(ids), 7), np.nan), np.full((len(ids), 10), np.nan)
    for i, h in enumerate(selected):
        if h:
            az[i], distribution[i] = results[h]
    args.output_file.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output_file, ids=np.asarray(ids), AZ=az, distribution=distribution)
    print(
        json.dumps(
            dict(
                status="generated",
                rows=len(ids),
                image_available=available,
                inference_executed=True,
                geometry_failure_reasons=dict(reasons),
                output_sha256=sha(args.output_file),
            )
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
