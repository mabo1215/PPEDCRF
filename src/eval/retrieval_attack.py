# ppedcrf/eval/retrieval_attack.py
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import configparser
import importlib
import importlib.util
import os
import sys
import types

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision


@dataclass
class RetrievalConfig:
    backbone: str = "resnet18"   # "resnet18" | "resnet50" | "vgg16" | "vit_b_16" | "clip_vitl14" | "dinov2_vitb14" | "yolox_s" | "yolov11n" | ...
    device: str = "cuda"
    normalize: bool = True       # L2 normalize embeddings
    input_size: int = 224        # embedding network input resolution
    topk: Tuple[int, ...] = (1, 5, 10)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
THIRD_PARTY_ROOT = PROJECT_ROOT / "src" / "third_party"
VPR_CACHE_ROOT = PROJECT_ROOT / "src" / "models" / "vpr_cache"


def _add_sys_path(path: Path) -> None:
    p = str(path.resolve())
    if p not in sys.path:
        sys.path.insert(0, p)


def _load_module_from_file(module_name: str, file_path: Path):
    spec = importlib.util.spec_from_file_location(module_name, str(file_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to create import spec for {file_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def default_input_size_for_backbone(backbone: str) -> int:
    b = backbone.lower()
    if b.startswith("mixvpr"):
        # MixVPR reference checkpoint uses 320x320 in published demo.
        return 320
    if b.startswith("patchnetvlad") or b.startswith("netvlad"):
        # Patch-NetVLAD configs use larger resolutions; 480 keeps memory moderate.
        return 480
    if b == "eigenplaces":
        return 480
    if b == "dinov2salad":
        # Must be a multiple of the 14-pixel patch; 322 is the released setting.
        return 322
    return 224


class ImageEmbedder(nn.Module):
    """
    Simple embedding model based on torchvision backbones.
    """

    def __init__(self, backbone: str = "resnet18"):
        super().__init__()
        if backbone == "resnet50":
            m = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.DEFAULT)
            dim = 2048
            self.features = nn.Sequential(*list(m.children())[:-1])  # -> (B,dim,1,1)
            self.out_dim = dim
            self._pool_flatten = True
            return
        if backbone == "vgg16":
            m = torchvision.models.vgg16(weights=torchvision.models.VGG16_Weights.DEFAULT)
            # Take penultimate classifier features before logits (4096-d)
            self.features = nn.Sequential(m.features, m.avgpool)
            self.proj = nn.Sequential(*list(m.classifier.children())[:-1])
            self.out_dim = 4096
            self._pool_flatten = False
            return
        if backbone == "vit_b_16":
            m = torchvision.models.vit_b_16(weights=torchvision.models.ViT_B_16_Weights.DEFAULT)
            # Keep encoder trunk and use class token output before classifier head.
            self.vit = m
            self.out_dim = 768
            self._is_vit = True
            return
        if backbone.startswith("clip_"):
            import os
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
            from transformers import CLIPModel
            tag = backbone.replace("clip_", "")
            model_map = {
                "vitl14": "openai/clip-vit-large-patch14",
                "vitb32": "openai/clip-vit-base-patch32",
                "vitb16": "openai/clip-vit-base-patch16",
            }
            if tag not in model_map:
                raise ValueError(f"Unknown CLIP variant '{tag}'. Supported: {list(model_map)}")
            hf_id = model_map[tag]
            clip_model = CLIPModel.from_pretrained(hf_id)
            clip_model.eval()
            self.clip_vision = clip_model.vision_model
            self.clip_proj = clip_model.visual_projection
            self.out_dim = clip_model.config.projection_dim
            self._is_clip = True
            return
        if backbone.startswith("dinov2_"):
            # e.g. dinov2_vitb14, dinov2_vitl14
            tag = backbone  # torch.hub name is used directly
            self.dino = torch.hub.load("facebookresearch/dinov2", tag)
            self.dino.eval()
            self.out_dim = self.dino.embed_dim
            self._is_dino = True
            return
        else:
            m = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.DEFAULT)
            dim = 512
            self.features = nn.Sequential(*list(m.children())[:-1])  # -> (B,dim,1,1)
            self.out_dim = dim
            self._pool_flatten = True
            return

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B,3,H,W) in [0,1] recommended
        if getattr(self, "_is_clip", False):
            vis_out = self.clip_vision(pixel_values=x)
            return self.clip_proj(vis_out.pooler_output)

        if getattr(self, "_is_dino", False):
            return self.dino(x)

        if getattr(self, "_is_vit", False):
            # Follow torchvision ViT forward path up to pre-logits features.
            n = x.shape[0]
            x = self.vit._process_input(x)
            cls_token = self.vit.class_token.expand(n, -1, -1)
            x = torch.cat([cls_token, x], dim=1)
            x = self.vit.encoder(x)
            return x[:, 0]

        if getattr(self, "_pool_flatten", False):
            return self.features(x).flatten(1)

        # VGG16 branch
        x = self.features(x)
        x = torch.flatten(x, 1)
        return self.proj(x)


class YOLOXEmbedder(nn.Module):
    """
    Use YOLOX backbone (e.g. yolox_s) as an image feature extractor.
    The output is a global pooled concatenation of FPN feature maps.
    """

    def __init__(self, name: str = "yolox_s"):
        super().__init__()
        try:
            from yolox.exp import get_exp  # type: ignore
        except ImportError as e:
            raise ImportError(
                "YOLOX is not installed. Please run `pip install yolox` to use YOLOX backbone."
            ) from e

        self.exp_name = name
        exp = get_exp(None, name)
        model = exp.get_model()
        model.eval()
        self.backbone = model.backbone

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B,3,H,W) in [0,255] or [0,1]
        if x.max() > 1.5:
            x = x / 255.0

        feats = self.backbone(x)
        if not isinstance(feats, (list, tuple)):
            feats = [feats]

        pooled = [F.adaptive_avg_pool2d(f, (1, 1)).flatten(1) for f in feats]
        emb = torch.cat(pooled, dim=1)
        return emb


class YOLOv11Embedder(nn.Module):
    """
    Use Ultralytics YOLOv11 as an image feature extractor.
    Loads yolo11n-cls.pt / yolo11s-cls.pt etc. (224 input) and uses features before the classifier.
    Only the backbone is kept as a submodule so that .eval() does not trigger Ultralytics trainer/dataset.
    """

    def __init__(self, name: str = "yolov11n"):
        super().__init__()
        try:
            from ultralytics import YOLO  # type: ignore
        except ImportError as e:
            raise ImportError(
                "Ultralytics is not installed. Please run `pip install ultralytics` to use YOLOv11 backbone."
            ) from e

        # Map config name to Ultralytics classification weight: yolov11n -> yolo11n-cls.pt
        suffix = name.lower().replace("yolo11", "").replace("yolov11", "").strip("_") or "n"
        if suffix not in ("n", "s", "m", "l", "x"):
            suffix = "n"
        weight_name = f"yolo11{suffix}-cls.pt"
        local_weight = Path(__file__).resolve().parents[1] / weight_name
        weight = str(local_weight) if local_weight.exists() else weight_name
        yolo = YOLO(weight)
        model = yolo.model

        # Get backbone (all but classification head). Structure varies by ultralytics version.
        backbone = None
        if hasattr(model, "model"):
            inner = getattr(model, "model")
            if isinstance(inner, nn.Sequential):
                layers = list(inner.children())
                if layers:
                    backbone = nn.Sequential(*layers[:-1])
            elif hasattr(inner, "children"):
                layers = list(inner.children())
                if len(layers) > 1:
                    backbone = nn.Sequential(*layers[:-1])
        if backbone is None and hasattr(model, "children"):
            layers = list(model.children())
            if len(layers) > 1:
                backbone = nn.Sequential(*layers[:-1])
        if backbone is None:
            backbone = nn.Sequential(*list(model.children())[:-1]) if len(list(model.children())) > 1 else model

        backbone.eval()
        with torch.no_grad():
            out = backbone(torch.zeros(1, 3, 224, 224))
            out_dim = out.flatten(1).size(1)

        # Register only backbone so embedder.eval() does not call Ultralytics model.eval() (which starts trainer/dataset)
        self.backbone = backbone
        self.out_dim = out_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.max() > 1.5:
            x = x / 255.0
        return self.backbone(x).flatten(1)


class CosPlaceEmbedder(nn.Module):
    """CosPlace embedder loaded from local VPR cache."""

    def __init__(self, checkpoint: Optional[str] = None, backbone: str = "ResNet18", out_dim: int = 512):
        super().__init__()
        cos_root = THIRD_PARTY_ROOT / "CosPlace"
        _add_sys_path(cos_root)

        cos_module = importlib.import_module("cosplace_model.cosplace_network")
        GeoLocalizationNet = getattr(cos_module, "GeoLocalizationNet")

        self.model = GeoLocalizationNet(backbone, out_dim)

        ckpt_path = Path(checkpoint) if checkpoint else (VPR_CACHE_ROOT / "cosplace" / "ResNet18_512_cosplace.pth")
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"CosPlace checkpoint not found: {ckpt_path}")
        state_dict = torch.load(str(ckpt_path), map_location="cpu")
        self.model.load_state_dict(state_dict, strict=True)
        self.model.eval()
        self.out_dim = int(out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


class MixVPREmbedder(nn.Module):
    """MixVPR embedder using released checkpoint and repository modules."""

    def __init__(self, checkpoint: Optional[str] = None):
        super().__init__()
        mix_root = THIRD_PARTY_ROOT / "MixVPR"
        backbone_mod = _load_module_from_file(
            "mixvpr_backbone_resnet",
            mix_root / "models" / "backbones" / "resnet.py",
        )
        aggregator_mod = _load_module_from_file(
            "mixvpr_aggregator_mixvpr",
            mix_root / "models" / "aggregators" / "mixvpr.py",
        )

        self.backbone = backbone_mod.ResNet(
            model_name="resnet50",
            pretrained=True,
            layers_to_freeze=1,
            layers_to_crop=[4],
        )
        self.aggregator = aggregator_mod.MixVPR(
            in_channels=1024,
            in_h=20,
            in_w=20,
            out_channels=1024,
            mix_depth=4,
            mlp_ratio=1,
            out_rows=4,
        )

        ckpt_path = (
            Path(checkpoint)
            if checkpoint
            else (VPR_CACHE_ROOT / "mixvpr" / "resnet50_MixVPR_4096_channels(1024)_rows(4).ckpt")
        )
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"MixVPR checkpoint not found: {ckpt_path}")
        state_dict = torch.load(str(ckpt_path), map_location="cpu")
        self.load_state_dict(state_dict, strict=True)

        self.out_dim = 4096
        self.eval()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.backbone(x)
        return self.aggregator(x)


class PatchNetVLADEmbedder(nn.Module):
    """Patch-NetVLAD global descriptor embedder with WPCA head."""

    def __init__(self, config_path: Optional[str] = None):
        super().__init__()
        pn_root = THIRD_PARTY_ROOT / "Patch-NetVLAD"
        _add_sys_path(pn_root)

        from patchnetvlad.models.models_generic import get_backend, get_model, get_pca_encoding

        cfg_path = Path(config_path) if config_path else (pn_root / "patchnetvlad" / "configs" / "performance.ini")
        if not cfg_path.is_file():
            raise FileNotFoundError(f"Patch-NetVLAD config not found: {cfg_path}")

        parser = configparser.ConfigParser()
        parser.read(str(cfg_path))
        gcfg = parser["global_params"]

        resume_prefix = gcfg.get("resumepath", "./pretrained_models/mapillary_WPCA")
        num_pcs = gcfg.get("num_pcs", "4096")
        ckpt = Path(f"{resume_prefix}{num_pcs}.pth.tar") if num_pcs != "0" else Path(f"{resume_prefix}.pth.tar")
        if not ckpt.is_file():
            # Try resolving relative to Patch-NetVLAD repository root.
            ckpt = pn_root / ckpt
        if not ckpt.is_file():
            # Official downloader stores files under patchnetvlad/pretrained_models.
            ckpt = (
                pn_root
                / "patchnetvlad"
                / "pretrained_models"
                / Path(f"{resume_prefix}{num_pcs}.pth.tar").name
            )
        if not ckpt.is_file():
            raise FileNotFoundError(f"Patch-NetVLAD checkpoint not found: {ckpt}")

        checkpoint = torch.load(str(ckpt), map_location="cpu")

        # Patch-NetVLAD configs omit num_clusters in some .ini files; recover from checkpoint.
        num_clusters = int(checkpoint["state_dict"]["pool.centroids"].shape[0])
        gcfg["num_clusters"] = str(num_clusters)

        encoder_dim, encoder = get_backend()
        use_pca = str(gcfg.get("num_pcs", "0")) != "0"
        model = get_model(encoder, encoder_dim, gcfg, append_pca_layer=use_pca)
        model.load_state_dict(checkpoint["state_dict"], strict=True)
        model.eval()

        self.model = model
        self.get_pca_encoding = get_pca_encoding
        self.out_dim = int(num_pcs) if num_pcs != "0" else int(encoder_dim * int(gcfg.get("num_clusters", "64")))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        image_encoding = self.model.encoder(x)
        pooled = self.model.pool(image_encoding)
        if isinstance(pooled, tuple):
            _, global_vlad = pooled
        else:
            global_vlad = pooled
        if hasattr(self.model, "WPCA"):
            return self.get_pca_encoding(self.model, global_vlad)
        return global_vlad


def _salad_backbone_forward(self, x: torch.Tensor):
    """The released DINOv2-SALAD backbone forward, without its gradient cut.

    The release runs all but the last blocks under no_grad because only those
    were fine-tuned. That is a training detail, but it also stops any gradient
    from reaching the input, which the white-box and gradient-guided conditions
    need. The values returned are the release's own.
    """
    b, _, h, w = x.shape
    x = self.model.prepare_tokens_with_masks(x)
    for blk in self.model.blocks:
        x = blk(x)
    if self.norm_layer:
        x = self.model.norm(x)
    f = x[:, 1:].reshape((b, h // 14, w // 14, self.num_channels)).permute(0, 3, 1, 2)
    return (f, x[:, 0]) if self.return_token else f


class HubVPREmbedder(nn.Module):
    """Place-recognition models that their authors release through torch.hub.

    The SALAD repository has top-level packages called ``models`` and
    ``utils``, which are also names this repository uses, so ours are set aside
    while the hub entry point is imported and restored afterwards.
    """

    SPECS = {
        "eigenplaces": ("gmberton/eigenplaces", "get_trained_model",
                        {"backbone": "ResNet50", "fc_output_dim": 2048}, 2048),
        "dinov2salad": ("serizba/salad", "dinov2_salad", {}, 8448),
    }

    def __init__(self, name: str):
        super().__init__()
        repo, entry, kwargs, self.out_dim = self.SPECS[name]

        def clashes(key: str) -> bool:
            return key.split(".")[0] in ("models", "utils")

        saved = {k: sys.modules.pop(k) for k in list(sys.modules) if clashes(k)}
        saved_path = list(sys.path)
        sys.path[:] = [p for p in sys.path
                       if not any((Path(p or ".") / n).is_dir()
                                  for n in ("models", "utils"))]
        try:
            self.model = torch.hub.load(repo, entry, trust_repo=True, **kwargs)
        finally:
            for k in [k for k in sys.modules if clashes(k)]:
                del sys.modules[k]
            sys.modules.update(saved)
            sys.path[:] = saved_path
        if name == "dinov2salad":
            backbone = self.model.backbone
            self.released_backbone_forward = backbone.forward
            backbone.forward = types.MethodType(_salad_backbone_forward, backbone)
        self.model.eval()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


def preprocess_for_embed(x: torch.Tensor, input_size: int = 224) -> torch.Tensor:
    """
    x: (B,3,H,W) float32, either [0,255] or [0,1]
    returns: (B,3,input_size,input_size) normalized for imagenet
    """
    if x.max() > 1.5:
        x = x / 255.0

    x = F.interpolate(x, size=(input_size, input_size), mode="bilinear", align_corners=False)

    # ImageNet normalization
    mean = torch.tensor([0.485, 0.456, 0.406], device=x.device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=x.device).view(1, 3, 1, 1)
    x = (x - mean) / std
    return x


@torch.no_grad()
def build_gallery_embeddings(
    cfg: RetrievalConfig,
    embedder: nn.Module,
    gallery_images: torch.Tensor,     # (N,3,H,W)
) -> torch.Tensor:
    embedder.eval()
    dev = torch.device(cfg.device)
    embedder = embedder.to(dev)

    imgs = gallery_images.to(dev)
    imgs = preprocess_for_embed(imgs, cfg.input_size)
    emb = embedder(imgs)  # (N,D)
    if cfg.normalize:
        emb = F.normalize(emb, dim=1)
    return emb


@torch.no_grad()
def query_topk(
    cfg: RetrievalConfig,
    query_images: torch.Tensor,       # (M,3,H,W)
    query_ids: List[str],             # length M
    gallery_emb: torch.Tensor,        # (N,D)
    gallery_ids: List[str],           # length N
    embedder: nn.Module,
) -> Dict[str, float]:
    """
    Evaluate top-k retrieval accuracy:
      correct if the true id appears in top-k results.

    Returns:
      dict like {"R@1":..., "R@5":..., ...}
    """
    assert len(query_ids) == query_images.size(0)
    assert len(gallery_ids) == gallery_emb.size(0)

    dev = torch.device(cfg.device)
    embedder.eval().to(dev)

    q = query_images.to(dev)
    q = preprocess_for_embed(q, cfg.input_size)
    q_emb = embedder(q)  # (M,D)
    if cfg.normalize:
        q_emb = F.normalize(q_emb, dim=1)

    # similarity (cosine if normalized)
    sim = q_emb @ gallery_emb.t()  # (M,N)

    results = {}
    for k in cfg.topk:
        topk_idx = sim.topk(k=min(k, sim.size(1)), dim=1).indices  # (M,k)
        correct = 0
        for i in range(sim.size(0)):
            true_id = query_ids[i]
            retrieved_ids = [gallery_ids[j] for j in topk_idx[i].tolist()]
            if true_id in retrieved_ids:
                correct += 1
        results[f"R@{k}"] = correct / max(1, sim.size(0))

    return results


def make_default_embedder(cfg: RetrievalConfig) -> nn.Module:
    b = cfg.backbone.lower()
    if b.startswith("cosplace"):
        return CosPlaceEmbedder()
    if b.startswith("mixvpr"):
        return MixVPREmbedder()
    if b in HubVPREmbedder.SPECS:
        return HubVPREmbedder(b)
    if b.startswith("patchnetvlad") or b.startswith("netvlad"):
        return PatchNetVLADEmbedder()
    if b.startswith("yolov11") or (b.startswith("yolo11") and "cls" not in b):
        return YOLOv11Embedder(cfg.backbone)
    if b.startswith("yolox"):
        return YOLOXEmbedder(cfg.backbone)
    return ImageEmbedder(cfg.backbone)
