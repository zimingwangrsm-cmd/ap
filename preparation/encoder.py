"""Pinned Jina-CLIP-v2 resource setup and offline inference."""
import argparse
import hashlib
import json
import os
from contextlib import contextmanager
from pathlib import Path
import numpy as np

REVISIONS = {
    "jinaai/jina-clip-v2": "e10d47f5691d0454a0fb5d13f46f2199b74cb436",
    "jinaai/jina-embeddings-v3": "ab036b023d30b4d1138c4c3bfa9f0c445ab455d6",
    "jinaai/jina-clip-implementation": "39e6a55ae971b59bea6e44675d237c99762e7ee2",
    "jinaai/xlm-roberta-flash-implementation": "bd55a5ec8e6c0fb1d6c26efb4b6a4a74ce8a88d3",
}

PINS = {
    "csv": "eec44f65374c6c3728b256a3767c474230d3acc118b06bf01e81a4c6bb6a8db0",
    "zip": "bd6a766289233a764a8d79368f029bddaaedca1943d39ca5c26d28da504e381b",
    "weights": "eff4c0a13ab4de71a9927a56968fef44e626920ff935e503f1bd3e6ec797062d",
    "tokenizer": "6601c4120779a1a3863897ba332fe3481d548e363bec2c91eba10ef8640a5e93",
    "nested_tokenizer": "f59925fcb90c92b894cb93e51bb9b4a6105c5c249fe54ce1c704420ac39b81af",
    "model_config": "b5466de03392479d778745bbdb1905e297cd07ca76694703bd7d7b84d58aa853",
    "nested_config": "556941599709401b3dc94acf775526f1c4670abe5e123cb53cca8eb5250b0cb5",
    "nima": "e563ad91b3d47410e45f7238f07ab8f6abd1bd0c4b18a4b0af9c681a21a91cb2",
}

DYNAMIC_CODE_SHA256 = {
    "39e6a55ae971b59bea6e44675d237c99762e7ee2": {
        "configuration_clip.py": "ad1165756bab9366d7aa05bf1d83fd63bb4b0b40217908629b1c6443165d6b9d",
        "eva_model.py": "deb7d6faf743e05dd7ab7b718b79f954313d49d487b359c7a717a300eefb874f",
        "hf_model.py": "9a38635ca45056a96b6f617716351d8f20ed4f351ca23cd43f4ce38295f3c96d",
        "modeling_clip.py": "a9cd07ff6c97e3baaa2de2724f9ff1c56d78add4cbd81a7cc8636b770607b1a3",
        "processing_clip.py": "4e876fe55882f664bf59e354fb0cf29ac6b542f35cafaa4b681b506730c4ed92",
        "rope_embeddings.py": "960698db4a1ce96cb6ab9ae0f6611e00cadd16cee4d63fb50aed8e04af358521",
        "transform.py": "3dbae796192429c203db6840ade96f4a57397e47719675fd28266f7c301906ca",
    },
    "bd55a5ec8e6c0fb1d6c26efb4b6a4a74ce8a88d3": {
        "block.py": "780b08f908042eb3cbc2819d41fb2bf5b65836e5ca0c23328735f02f7b59a74f",
        "configuration_xlm_roberta.py": "c9f89c2fca97b2495c2cc0f348c6b4133b0d164760291ac4549a0eeb7b650e4d",
        "embedding.py": "df66c8d738b3bd348fb4b497ffcddc7ef6d3d2ffca19d1e1d6c3e5d2518454ad",
        "mha.py": "5277540434395421637a68791c297dc0a1195afe37cb27fcaed2922ff0248916",
        "mlp.py": "f7f2dde3508d1c40b42e2f82237190ce1d9a6310cc5204ce85ade2659b829d2b",
        "modeling_lora.py": "356365b8602a63e0a542fdadc1e72d6a02efdce4e47edfb15a43ad4da7539732",
        "modeling_xlm_roberta.py": "6506a289df8e24df87fac121f2d45045cf1967db628d1c6eb8e0c3bd72d43851",
        "rotary.py": "7fd9c5347553737af7ca631ff8745f0ede50917a3aa90c76e285d94ffb9496b8",
        "stochastic_depth.py": "6e352eab354052edc5a8eeba2a5e4f713312f790295230875d80f2eaf3bc0345",
        "xlm_padding.py": "df78bb408fb3bbbeb31ea471655b075b8628d0634c7a6416a22950c145ae7d41",
    },
}


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def key(text):
    return hashlib.sha256(text.encode()).hexdigest()


def checked(path, expected):
    path = Path(path)
    actual = sha(path)
    if actual != expected:
        raise ValueError(f"SHA256 mismatch for {path.name}: {actual}")
    return actual


def unit(x, dtype=None):
    import numpy as np

    x = np.asarray(x, dtype=np.float32 if dtype is None else dtype)
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    if not np.isfinite(x).all() or (norms <= 1e-10).any():
        raise ValueError("Invalid embedding")
    return x / norms


@contextmanager
def pinned_loader(args):
    """Use the original local-path amendment and pinned dynamic-code revisions."""
    from unittest.mock import patch

    os.environ.update(
        HF_HOME=str(args.hf_home),
        HF_MODULES_CACHE=str(args.hf_home / "modules"),
        HF_HUB_CACHE=str(args.hf_home / "hub"),
        HUGGINGFACE_HUB_CACHE=str(args.hf_home / "hub"),
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
    )
    from transformers import AutoConfig, AutoModel

    config_load, model_load, from_config = (
        AutoConfig.from_pretrained,
        AutoModel.from_pretrained,
        AutoModel.from_config,
    )
    text_code = REVISIONS["jinaai/xlm-roberta-flash-implementation"]
    clip_code = REVISIONS["jinaai/jina-clip-implementation"]

    def local_config(path, **kwargs):
        if str(path) in ["jinaai/jina-embeddings-v3", str(args.nested_model_dir)]:
            path = str(args.nested_model_dir)
            kwargs.update(local_files_only=True, code_revision=text_code)
        return config_load(path, **kwargs)

    def pinned_from_config(config, **kwargs):
        if "xlm" in str(type(config)).lower():
            kwargs["code_revision"] = text_code
        return from_config(config, **kwargs)

    def local_model(path, **kwargs):
        if str(path) != str(args.model_dir):
            raise ValueError("Unexpected model weight source")
        config = config_load(
            str(args.model_dir),
            trust_remote_code=True,
            local_files_only=True,
            code_revision=clip_code,
        )
        config.text_config.hf_model_name_or_path = str(args.nested_model_dir)
        config.text_config.hf_model_config_kwargs["_name_or_path"] = str(args.nested_model_dir)
        config.use_text_flash_attn = False
        config.use_vision_xformers = False
        kwargs.pop("use_text_flash_attn", None)
        kwargs.pop("use_vision_xformers", None)
        return model_load(path, config=config, code_revision=clip_code, **kwargs)

    with patch.object(AutoConfig, "from_pretrained", side_effect=local_config), patch.object(
        AutoModel, "from_config", side_effect=pinned_from_config
    ), patch.object(AutoModel, "from_pretrained", side_effect=local_model), patch(
        "huggingface_hub.model_info", side_effect=RuntimeError("Offline metadata access forbidden")
    ):
        yield


def load_model(args, device, seed):
    import torch
    from transformers import AutoModel

    torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if device.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError("Requested CUDA device is unavailable")
        torch.cuda.set_per_process_memory_fraction(0.25, torch.device(device))
    model, info = AutoModel.from_pretrained(
        str(args.model_dir),
        trust_remote_code=True,
        local_files_only=True,
        torch_dtype=torch.float32,
        output_loading_info=True,
    )
    if any(
        info.get(k) for k in ["missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"]
    ):
        raise ValueError("Checkpoint loading mismatch")
    return model.to(device).eval()


def concept_directions(args, texts):
    import numpy as np

    with pinned_loader(args):
        import torch

        model = load_model(args, "cpu", 20260907)
        outputs = []
        with torch.inference_mode():
            for start in range(0, len(texts), 10):
                block = model.encode_text(texts[start : start + 10], batch_size=10)
                if isinstance(block, torch.Tensor):
                    block = block.detach().float().cpu().numpy()
                outputs.append(np.asarray(block, dtype=np.float32))
        embeddings = np.concatenate(outputs)
        anchors = unit(embeddings.reshape(14, 5, 2, 1024), np.float64)
        directions = (anchors[:, :, 0] - anchors[:, :, 1]).mean(axis=1)
        return directions


def embedding_cache(args, jobs):
    import numpy as np

    cache = args.output_dir / "embedding_cache"
    cache.mkdir()
    with pinned_loader(args):
        import torch

        model = load_model(args, args.device, 20260915)
        with torch.inference_mode():
            for kind in ["text", "image"]:
                work = [(k, j) for k, j in sorted(jobs.items()) if j["kind"] == kind]
                for start in range(0, len(work), 4):
                    block = work[start : start + 4]
                    values = [j["text" if kind == "text" else "path"] for _, j in block]
                    if kind == "text":
                        encoded = model.encode_text(
                            values,
                            batch_size=4,
                            show_progress_bar=False,
                            convert_to_numpy=True,
                            max_length=512,
                        )
                    else:
                        encoded = model.encode_image(
                            values, batch_size=4, show_progress_bar=False, convert_to_numpy=True
                        )
                    encoded = unit(encoded)
                    if encoded.shape != (len(block), 1024):
                        raise ValueError("Encoder dimension mismatch")
                    for (job_key, _), vector in zip(block, encoded):
                        np.save(cache / (key(job_key) + ".npy"), vector)
    return cache


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hf-home", type=Path, required=True)
    parser.add_argument(
        "--download",
        action="store_true",
        required=True,
        help="Explicitly allow downloading the pinned public files.",
    )
    args = parser.parse_args()
    home = args.hf_home.resolve()
    hub = home / "hub"
    os.environ.update(
        HF_HOME=str(home),
        HF_HUB_CACHE=str(hub),
        HUGGINGFACE_HUB_CACHE=str(hub),
        HF_MODULES_CACHE=str(home / "modules"),
    )
    # This is an explicit acquisition command; the feature generator is offline.
    os.environ.pop("HF_HUB_OFFLINE", None)
    os.environ.pop("TRANSFORMERS_OFFLINE", None)
    from huggingface_hub import snapshot_download
    from transformers.dynamic_module_utils import get_cached_module_file

    local = {}
    for repo, revision in REVISIONS.items():
        if repo == "jinaai/jina-clip-v2":
            patterns = ["*.json", "model.safetensors"]
        elif repo == "jinaai/jina-embeddings-v3":
            patterns = ["*.json"]
        else:
            patterns = ["*.py"]
        local[repo] = Path(
            snapshot_download(
                repo_id=repo, revision=revision, cache_dir=str(hub), allow_patterns=patterns
            )
        )
    for repo in ("jinaai/jina-clip-implementation", "jinaai/xlm-roberta-flash-implementation"):
        revision = REVISIONS[repo]
        for filename, expected in DYNAMIC_CODE_SHA256[revision].items():
            checked(local[repo] / filename, expected)
            get_cached_module_file(
                repo, filename, revision=revision, cache_dir=str(hub), local_files_only=True
            )
    model = local["jinaai/jina-clip-v2"]
    nested = local["jinaai/jina-embeddings-v3"]
    for path, pin in (
        (model / "model.safetensors", "weights"),
        (model / "tokenizer.json", "tokenizer"),
        (model / "config.json", "model_config"),
        (nested / "tokenizer.json", "nested_tokenizer"),
        (nested / "config.json", "nested_config"),
    ):
        checked(path, PINS[pin])
    print(
        json.dumps(
            {
                "status": "downloaded_and_hash_checked",
                "hf_home": str(home),
                "model_dir": str(model),
                "nested_model_dir": str(nested),
                "model_revisions": REVISIONS,
                "model_weights_loaded": False,
                "inference_executed": False,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
