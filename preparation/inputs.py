"""Build aligned CMFeed inputs from the original deposit and reader-supplied anchors."""
from __future__ import annotations
import argparse
import ast
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from io import BytesIO
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit
from zipfile import ZipFile
import hashlib
import numpy as np
from encoder import PINS, REVISIONS, checked, key, unit, concept_directions, embedding_cache


def canonical_url(value):
    u = urlsplit(value.strip())
    query = [
        (k, v)
        for k, v in parse_qsl(u.query, keep_blank_values=True)
        if not k.lower().startswith("utm_") and k.lower() not in {"fbclid", "gclid"}
    ]
    return urlunsplit(
        (
            "https" if u.scheme in {"http", "https"} else u.scheme,
            u.netloc.lower(),
            u.path.rstrip("/"),
            urlencode(sorted(query)),
            "",
        )
    )


def parse_shares(value):
    s = str(value).strip()
    if not re.fullmatch(r"(?:\d+|\d{1,3}(?:,\d{3})+)(?:\.0+)?", s):
        return None
    value = int(s.replace(",", "").split(".")[0])
    return value if value <= 2**53 else None


def chunks(ids, size=256, overlap=32):
    out = []
    for start in range(0, len(ids), size - overlap):
        block = ids[start : start + size]
        out.append((block, len(block) if start == 0 else len(block) - overlap))
        if start + size >= len(ids):
            break
    return out


def prepare_records(args, image_dir=None):
    """Read raw inputs; image_dir=None performs a strictly read-only scan."""
    from PIL import Image
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(args.nested_model_dir / "tokenizer.json"))
    tok.no_truncation()
    tok.no_padding()
    byid, bad, shares = {}, set(), defaultdict(set)
    row_count = 0
    with args.cmfeed_csv.open(newline="") as handle:
        for row in csv.DictReader(handle):
            row_count += 1
            pid = row["Id"]
            fields = {k: row[k] for k in ["Post", "News_text", "News_link", "News_Images"]}
            if pid in byid and fields != byid[pid]:
                bad.add(pid)
            byid[pid] = fields
            shares[pid].add(parse_shares(row["Post_shares"]))
    records, jobs = [], {}
    excluded, failures = Counter(), 0
    with ZipFile(args.images_zip) as archive:
        entries = set(archive.namelist())
        for pid in sorted(byid, key=lambda p: key("cmfeed|" + p)):
            if pid in bad:
                excluded["input_conflict"] += 1
                continue
            row = byid[pid]
            post, body = row["Post"].strip(), row["News_text"].strip()
            if not post or not body:
                excluded["empty_text"] += 1
                continue
            paths = ast.literal_eval(row["News_Images"])
            if not isinstance(paths, list) or not all(isinstance(p, str) for p in paths):
                raise ValueError("Malformed image list")
            image_hash, chosen, selected_member = "", -1, ""
            for pos, path in enumerate(paths):
                member = path.removeprefix("Images/") + ".jpeg"
                if member not in entries:
                    failures += 1
                    continue
                data = archive.read(member)
                try:
                    with Image.open(BytesIO(data)) as image:
                        image.verify()
                except Exception:
                    failures += 1
                    continue
                image_hash = hashlib.sha256(data).hexdigest()
                chosen, selected_member = pos, member
                dest = image_dir / (image_hash + ".jpeg") if image_dir else None
                if dest is not None and not dest.exists():
                    dest.write_bytes(data)
                jobs["image|" + image_hash] = {"kind": "image", "path": str(dest) if dest else None}
                break
            pids = tok.encode(post, add_special_tokens=False).ids
            if len(pids) + 2 > 512:
                raise ValueError("Post exceeds fixed encoder limit")
            pk = "text|" + key(post)
            jobs[pk] = {"kind": "text", "text": post}
            ids = tok.encode(body, add_special_tokens=False).ids
            pieces = []
            for values, weight in chunks(ids):
                text = tok.decode(values, skip_special_tokens=True)
                if len(tok.encode(text).ids) > 512:
                    raise ValueError("Decoded body chunk exceeds 512")
                bk = "text|" + key(text)
                jobs[bk] = {"kind": "text", "text": text}
                pieces.append([bk, weight])
            if not pieces:
                raise ValueError("Body has no tokenizer tokens")
            records.append(
                dict(
                    id=pid,
                    post=post,
                    body=body,
                    url=canonical_url(row["News_link"]),
                    host=urlsplit(row["News_link"]).netloc.lower(),
                    image_hash=image_hash,
                    image_position=chosen,
                    image_count=len(paths),
                    image_member=selected_member,
                    post_key=pk,
                    body_pieces=pieces,
                    body_tokens=len(ids),
                )
            )
    good = [
        i
        for i, r in enumerate(records)
        if None not in shares[r["id"]] and len(shares[r["id"]]) == 1
    ]
    stats = dict(
        comment_rows=row_count,
        source_ids=len(byid),
        source_posts=len(records),
        retained_posts=len(good),
        source_images=sum(bool(r["image_hash"]) for r in records),
        image_attempt_failures=failures,
        exclusions=dict(excluded),
        text_jobs=sum(j["kind"] == "text" for j in jobs.values()),
        image_jobs=sum(j["kind"] == "image" for j in jobs.values()),
    )
    if (row_count, len(byid), len(records), len(good)) != (61734, 2136, 2136, 1873):
        raise ValueError(f"Frozen sample counts differ: {stats}")
    return records, jobs, good, shares, stats


def dependency_groups(records, body):
    import numpy as np

    n = len(records)
    parent = np.arange(n)

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = int(parent[i])
        return i

    def join(a, b):
        parent[root(a)] = root(b)

    seen = {}
    for i, row in enumerate(records):
        for field, value in [
            ("post", " ".join(row["post"].casefold().split())),
            ("body", " ".join(row["body"].casefold().split())),
            ("url", row["url"]),
            ("image", row["image_hash"]),
        ]:
            if not value:
                continue
            if (field, value) in seen:
                join(i, seen[field, value])
            else:
                seen[field, value] = i
    cos = body @ body.T
    left, right = np.where(np.triu(cos >= 0.95, 1))
    for a, b in zip(left, right):
        join(int(a), int(b))
    groups = defaultdict(list)
    for i in range(n):
        groups[root(i)].append(i)
    groups = list(groups.values())
    labels = np.empty(n, dtype="U64")
    for members in groups:
        labels[members] = key("|".join(sorted(records[i]["id"] for i in members)))
    return labels


def read_anchors(path):
    """Read five matched descriptions per concept, numbered as in the supplement."""
    if path.suffix.lower() == ".docx":
        from xml.etree import ElementTree as ET

        with ZipFile(path) as archive:
            document = ET.fromstring(archive.read("word/document.xml"))
        ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
        rows = []
        concept = 0
        for table in document.findall(".//w:tbl", ns):
            contents = []
            for row in table.findall("w:tr", ns):
                if row.find("w:trPr/w:del", ns) is None:
                    contents.append(
                        [
                            "".join(t.text or "" for t in cell.findall(".//w:t", ns)).strip()
                            for cell in row.findall("w:tc", ns)
                        ]
                    )
            if contents and contents[0] == ["Pair", "Positive prompt", "Matched control"]:
                concept += 1
                for pair, positive, control in contents[1:]:
                    rows.append(
                        dict(concept=concept, pair=pair, positive=positive, control=control)
                    )
    else:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
    pairs = {
        (int(r["concept"]), int(r["pair"])): (r["positive"].strip(), r["control"].strip())
        for r in rows
    }
    keys = [(c, p) for c in range(1, 15) for p in range(1, 6)]
    if len(rows) != 70 or set(pairs) != set(keys):
        raise ValueError(
            "Expected a complete 14-by-5 grid of paired descriptions; see REPRODUCE.md"
        )
    texts = [text for k in keys for text in pairs[k]]
    payload = json.dumps(texts, ensure_ascii=False, separators=(",", ":")).encode()
    if (
        hashlib.sha256(payload).hexdigest()
        != "8cafcd44dc7d8930e0ec6ccde862d9f76da00fd2781ab3096063060b3506ddde"
    ):
        raise ValueError(
            "Paired descriptions differ from the primary analysis. Check Section S7 and its order."
        )
    return texts


def availability(path, ids):
    if path is None:
        return np.zeros(len(ids), dtype=bool)
    with path.open(encoding="utf-8-sig", newline="") as f:
        records = list(csv.DictReader(f))
    lookup = {r["Id"]: r["publisher_known"] for r in records}
    if len(lookup) != len(records) or set(lookup) != set(ids) or set(lookup.values()) != {"0", "1"}:
        raise ValueError("Expected one availability bit per retained ID")
    mask = np.array([lookup[i] == "1" for i in ids])
    if (
        np.sum(~mask) != 34
        or hashlib.sha256(mask.astype("uint8").tobytes()).hexdigest()
        != "37c13778cb7d8fdf387a111733e56be57833047141cb86aff32ced292b51a150"
    ):
        raise ValueError("Availability bits disagree with the historical projection")
    return mask


def assemble(args, records, good, shares, cache, directions):
    from appearance import text_explicit_features, image_explicit_features

    def vector(job):
        return np.load(cache / (key(job) + ".npy"), allow_pickle=False)

    embeddings = np.zeros((len(records), 3, 1024), dtype=np.float32)
    for i, record in enumerate(records):
        embeddings[i, 0] = vector(record["post_key"])
        keys, weights = zip(*record["body_pieces"])
        embeddings[i, 1] = unit(np.average([vector(k) for k in keys], axis=0, weights=weights))
        if record["image_hash"]:
            embeddings[i, 2] = vector("image|" + record["image_hash"])
    groups = dependency_groups(records, embeddings[:, 1])[good]
    rows = [records[i] for i in good]
    ids = [row["id"] for row in rows]
    membership = json.dumps(
        list(zip(ids, groups.tolist())), ensure_ascii=False, separators=(",", ":")
    )
    if (
        hashlib.sha256(membership.encode()).hexdigest()
        != "69cb47d4dd1070347b154f286f3d0eb78fb56f1e30b1b8d7267be0604006ce27"
    ):
        raise ValueError(
            "Source cohort or dependency-group membership differs from the primary analysis"
        )
    with np.load(args.visual, allow_pickle=False) as visual:
        np.testing.assert_array_equal(visual["ids"], ids)
        az = visual["AZ"]
    controls = []
    for row in rows:
        post, body, image = row["post"], row["body"], row["image_hash"]
        rgb_features = (
            image_explicit_features(args.output_dir / "images" / (image + ".jpeg"), image)
            if image
            else np.zeros(3)
        )
        counts = np.log1p([len(post.split()), len(body.split()), row["image_count"]])
        controls.append(
            np.r_[counts, text_explicit_features(post), text_explicit_features(body), rgb_features]
        )
    observed = np.array([[True, True, bool(r["image_hash"])] for r in rows])
    if len(set(groups)) != 1667 or observed[:, 2].sum() != 1850:
        raise ValueError("Dependency groups or image coverage differ from the paper")
    return dict(
        groups=groups,
        domains=np.array([r["host"] for r in rows]),
        shares=np.array([next(iter(shares[i])) for i in ids]),
        publisher_known=availability(args.publisher_status, ids),
        embeddings=embeddings[good],
        concepts=embeddings[good] @ directions.T,
        controls=np.stack(controls),
        observed=observed,
        visual=az,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="CMFeed v1 source directory")
    parser.add_argument("--visual", type=Path, required=True, help="A/Z file from appearance.py")
    parser.add_argument(
        "--anchors", type=Path, required=True, help="Paired descriptions from the supplement"
    )
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument(
        "--publisher-status", type=Path, help="Historical availability file: Id,publisher_known"
    )
    choice.add_argument(
        "--omit-publisher-status",
        action="store_true",
        help="Sensitivity run without the historical bit",
    )
    parser.add_argument("--hf-home", type=Path, required=True)
    parser.add_argument(
        "--output-dir", type=Path, required=True, help="New local working directory"
    )
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    args.cmfeed_csv, args.images_zip = args.data / "CMFeed.csv", args.data / "Images.zip"

    def snapshot(repo):
        return (
            args.hf_home
            / "hub"
            / ("models--" + repo.replace("/", "--"))
            / "snapshots"
            / REVISIONS[repo]
        )

    args.model_dir = snapshot("jinaai/jina-clip-v2")
    args.nested_model_dir = snapshot("jinaai/jina-embeddings-v3")
    for path, pin in [
        (args.cmfeed_csv, "csv"),
        (args.images_zip, "zip"),
        (args.model_dir / "model.safetensors", "weights"),
        (args.nested_model_dir / "tokenizer.json", "nested_tokenizer"),
    ]:
        checked(path, PINS[pin])
    texts = read_anchors(args.anchors)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    images = args.output_dir / "images"
    images.mkdir()
    records, jobs, good, shares, _ = prepare_records(args, images)
    import torch

    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    directions = concept_directions(args, texts)
    cache = embedding_cache(args, jobs)
    data = assemble(args, records, good, shares, cache, directions)
    name = "inputs_no_publisher_mask.npz" if args.omit_publisher_status else "inputs.npz"
    np.savez(args.output_dir / name, **data)
    print(f"{len(good)} posts, {len(set(data['groups']))} groups. Saved {name}.")


if __name__ == "__main__":
    main()
