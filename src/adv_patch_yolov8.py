import argparse
import json
import os
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import kornia
import torch
import torch.nn.functional as F
import yaml
from ultralytics import YOLO


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_config(config_path: Path) -> Dict:
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def list_images(image_dir: Path, max_images: int) -> List[Path]:
    files = [p for p in image_dir.rglob("*") if p.suffix.lower() in IMAGE_EXTS]
    files.sort()
    if max_images > 0:
        files = files[:max_images]
    return files


def read_image(path: Path, img_size: int, device: torch.device) -> torch.Tensor:
    img_bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise ValueError(f"Cannot read image: {path}")
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img = torch.from_numpy(img_rgb).float().permute(2, 0, 1) / 255.0
    img = img.unsqueeze(0).to(device)
    img = F.interpolate(img, size=(img_size, img_size), mode="bilinear", align_corners=False)
    return img.squeeze(0)


def build_batch(image_paths: List[Path], img_size: int, device: torch.device) -> Tuple[torch.Tensor, List[Tuple[int, int]]]:
    images: List[torch.Tensor] = []
    original_hw: List[Tuple[int, int]] = []
    for p in image_paths:
        img_bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if img_bgr is None:
            raise ValueError(f"Cannot read image: {p}")
        h, w = img_bgr.shape[:2]
        original_hw.append((h, w))
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        img = torch.from_numpy(img_rgb).float().permute(2, 0, 1) / 255.0
        img = img.unsqueeze(0).to(device)
        img = F.interpolate(img, size=(img_size, img_size), mode="bilinear", align_corners=False)
        images.append(img.squeeze(0))
    return torch.stack(images, dim=0), original_hw


def load_person_boxes_from_coco(
    annotation_path: Path, image_paths: List[Path], original_hw: List[Tuple[int, int]], img_size: int
) -> List[Optional[Tuple[int, int, int, int]]]:
    if not annotation_path.exists():
        return [None for _ in image_paths]

    with annotation_path.open("r", encoding="utf-8") as f:
        coco = json.load(f)

    person_cat_id = None
    for c in coco.get("categories", []):
        if c.get("name") == "person":
            person_cat_id = c.get("id")
            break
    if person_cat_id is None:
        return [None for _ in image_paths]

    imgid_to_name = {img["id"]: img["file_name"] for img in coco.get("images", [])}
    name_to_imgid = {v: k for k, v in imgid_to_name.items()}

    person_boxes_by_imgid: Dict[int, List[List[float]]] = {}
    for ann in coco.get("annotations", []):
        if ann.get("category_id") != person_cat_id:
            continue
        image_id = ann.get("image_id")
        bbox = ann.get("bbox")
        if image_id is None or bbox is None or len(bbox) != 4:
            continue
        person_boxes_by_imgid.setdefault(image_id, []).append(bbox)

    out_boxes: List[Optional[Tuple[int, int, int, int]]] = []
    for path, (h0, w0) in zip(image_paths, original_hw):
        image_id = name_to_imgid.get(path.name)
        if image_id is None or image_id not in person_boxes_by_imgid:
            out_boxes.append(None)
            continue

        boxes = person_boxes_by_imgid[image_id]
        largest = max(boxes, key=lambda b: float(b[2]) * float(b[3]))
        x, y, bw, bh = largest
        x1 = int(round((x / max(w0, 1)) * img_size))
        y1 = int(round((y / max(h0, 1)) * img_size))
        x2 = int(round(((x + bw) / max(w0, 1)) * img_size))
        y2 = int(round(((y + bh) / max(h0, 1)) * img_size))
        x1 = max(0, min(x1, img_size - 1))
        y1 = max(0, min(y1, img_size - 1))
        x2 = max(x1 + 1, min(x2, img_size))
        y2 = max(y1 + 1, min(y2, img_size))
        out_boxes.append((x1, y1, x2, y2))

    return out_boxes


@torch.no_grad()
def detect_person_boxes_with_yolo(
    yolo: YOLO,
    images: torch.Tensor,
    class_id: int,
    conf: float,
    batch_size: int,
) -> List[Optional[Tuple[int, int, int, int]]]:
    boxes: List[Optional[Tuple[int, int, int, int]]] = []
    for i in range(0, images.shape[0], batch_size):
        batch = images[i : i + batch_size]
        results = yolo.predict(batch, verbose=False, conf=conf, classes=[class_id], imgsz=batch.shape[-1])
        for r in results:
            if r.boxes is None or r.boxes.xyxy.shape[0] == 0:
                boxes.append(None)
                continue
            confs = r.boxes.conf
            idx = int(torch.argmax(confs).item())
            b = r.boxes.xyxy[idx]
            x1, y1, x2, y2 = [int(round(float(v.item()))) for v in b]
            boxes.append((x1, y1, x2, y2))
    return boxes


def total_variation(x: torch.Tensor) -> torch.Tensor:
    dh = torch.mean(torch.abs(x[:, :, 1:, :] - x[:, :, :-1, :]))
    dw = torch.mean(torch.abs(x[:, :, :, 1:] - x[:, :, :, :-1]))
    return dh + dw


def apply_eot(patch: torch.Tensor, cfg: Dict) -> torch.Tensor:
    rot = cfg["rotation_deg"]
    scale_min, scale_max = cfg["scale_range"]
    affine = kornia.augmentation.RandomAffine(
        degrees=(-rot, rot),
        scale=(scale_min, scale_max),
        translate=(0.15, 0.15),
        p=1.0,
        same_on_batch=True,
    )
    jitter = kornia.augmentation.ColorJiggle(
        brightness=cfg["brightness"],
        contrast=cfg["contrast"],
        saturation=cfg["saturation"],
        hue=cfg["hue"],
        p=1.0,
        same_on_batch=True,
    )
    blur = kornia.filters.GaussianBlur2d(
        kernel_size=(cfg["blur_kernel"], cfg["blur_kernel"]),
        sigma=(cfg["blur_sigma"], cfg["blur_sigma"]),
    )
    x = affine(patch)
    x = jitter(x).clamp(0.0, 1.0)
    x = blur(x).clamp(0.0, 1.0)
    return x


def overlay_patch(
    images: torch.Tensor,
    patch: torch.Tensor,
    patch_area_ratio: float,
    person_boxes: Optional[List[Optional[Tuple[int, int, int, int]]]] = None,
    torso_bias: float = 0.58,
    jitter_ratio: float = 0.08,
    scale_range: Optional[Tuple[float, float]] = None,
) -> torch.Tensor:
    b, _, h, w = images.shape
    output = images.clone()
    for i in range(b):
        box = None if person_boxes is None else person_boxes[i]
        if box is None:
            base_area = float(h * w)
        else:
            x1, y1, x2, y2 = box
            base_area = float(max(1, x2 - x1) * max(1, y2 - y1))

        patch_side = int((patch_area_ratio * base_area) ** 0.5)
        if scale_range is not None:
            smin, smax = float(scale_range[0]), float(scale_range[1])
            s = (torch.rand(1, device=images.device).item() * (smax - smin)) + smin
            patch_side = int(round(patch_side * s))
        patch_side = max(8, min(patch_side, min(h, w)))
        patch_resized = F.interpolate(patch, size=(patch_side, patch_side), mode="bilinear", align_corners=False)[0]

        if box is None:
            top = torch.randint(0, h - patch_side + 1, (1,), device=images.device).item()
            left = torch.randint(0, w - patch_side + 1, (1,), device=images.device).item()
        else:
            cx = int(round((x1 + x2) * 0.5))
            cy = int(round(y1 + torso_bias * (y2 - y1)))
            jx = int(round((torch.rand(1, device=images.device).item() * 2.0 - 1.0) * jitter_ratio * (x2 - x1)))
            jy = int(round((torch.rand(1, device=images.device).item() * 2.0 - 1.0) * jitter_ratio * (y2 - y1)))
            left = max(0, min(cx + jx - patch_side // 2, w - patch_side))
            top = max(0, min(cy + jy - patch_side // 2, h - patch_side))
        output[i, :, top : top + patch_side, left : left + patch_side] = patch_resized
    return output


@torch.no_grad()
def evaluate_person_confidence(
    yolo_eval: YOLO, model, images: torch.Tensor, class_id: int, detect_threshold: float, eval_batch_size: int
) -> Dict[str, float]:
    pred = model(images)[0]  # [B, 4+nc, N]
    person_scores = pred[:, 4 + class_id, :]  # [B, N], already in [0,1]
    max_score = person_scores.max(dim=1).values
    avg_max_score = float(max_score.mean().item())
    anchor_detect_rate = float((max_score > detect_threshold).float().mean().item())

    nms_max_scores: List[float] = []
    for i in range(0, images.shape[0], eval_batch_size):
        batch = images[i : i + eval_batch_size]
        results = yolo_eval.predict(batch, verbose=False, conf=detect_threshold, classes=[class_id], imgsz=batch.shape[-1])
        for r in results:
            if r.boxes is None or r.boxes.xyxy.shape[0] == 0:
                nms_max_scores.append(0.0)
                continue
            conf = r.boxes.conf
            nms_max_scores.append(float(conf.max().item()) if conf is not None and conf.numel() > 0 else 0.0)

    nms_max = torch.tensor(nms_max_scores, dtype=torch.float32)
    nms_avg_max_score = float(nms_max.mean().item())
    nms_detect_rate = float((nms_max > detect_threshold).float().mean().item())
    return {
        "avg_max_person_score": avg_max_score,
        "nms_avg_max_person_score": nms_avg_max_score,
        "person_detect_rate": nms_detect_rate,
        "anchor_detect_rate": anchor_detect_rate,
    }


def optimize_patch(
    model,
    images: torch.Tensor,
    person_boxes: List[Optional[Tuple[int, int, int, int]]],
    cfg: Dict,
    device: torch.device,
) -> torch.Tensor:
    patch_size = cfg["patch"]["base_size"]
    patch_logits = torch.nn.Parameter(torch.randn(1, 3, patch_size, patch_size, device=device))
    optimizer = torch.optim.Adam([patch_logits], lr=cfg["train"]["lr"])

    class_id = cfg["attack"]["target_class_id"]
    topk = cfg["attack"]["topk_anchors"]
    tv_lambda = cfg["train"]["tv_lambda"]
    iters = cfg["train"]["iterations"]
    batch_size = min(cfg["train"]["batch_size"], images.shape[0])
    eot_samples = cfg["train"]["eot_samples"]
    margin_weight = cfg["attack"]["margin_weight"]
    score_threshold = cfg["eval"]["detect_threshold"]
    torso_bias = cfg["patch"]["torso_bias"]
    jitter_ratio = cfg["patch"]["jitter_ratio"]
    eot_scale_range = tuple(cfg["eot"]["scale_range"])

    for i in range(1, iters + 1):
        idx = torch.randperm(images.shape[0], device=device)[:batch_size]
        batch_images = images[idx]
        batch_boxes = [person_boxes[int(j.item())] for j in idx]

        patch = torch.sigmoid(patch_logits)
        loss_acc = torch.tensor(0.0, device=device)
        tv_acc = torch.tensor(0.0, device=device)

        for _ in range(eot_samples):
            t_patch = apply_eot(patch, cfg["eot"])
            attacked = overlay_patch(
                batch_images,
                t_patch,
                cfg["patch"]["area_ratio"],
                person_boxes=batch_boxes,
                torso_bias=torso_bias,
                jitter_ratio=jitter_ratio,
                scale_range=eot_scale_range,
            )
            pred = model(attacked)[0]
            class_scores = pred[:, 4 + class_id, :]  # keep raw detector scores
            k = min(topk, class_scores.shape[1])
            topk_vals = class_scores.topk(k, dim=1).values
            max_vals = class_scores.max(dim=1).values
            margin_vals = F.relu(topk_vals - score_threshold)
            obj_loss = topk_vals.mean() + max_vals.mean() + margin_weight * margin_vals.mean()
            tv_loss = total_variation(t_patch)
            loss_acc = loss_acc + obj_loss + tv_lambda * tv_loss
            tv_acc = tv_acc + tv_loss

        loss = loss_acc / float(eot_samples)
        tv_loss = tv_acc / float(eot_samples)
        obj_loss = loss - tv_lambda * tv_loss

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        if i == 1 or i % cfg["train"]["log_every"] == 0 or i == iters:
            print(
                f"[Iter {i:04d}/{iters}] obj_loss={obj_loss.item():.5f} "
                f"tv_loss={tv_loss.item():.5f} total={loss.item():.5f}"
            )

    return torch.sigmoid(patch_logits).detach()


def ensure_yolo_cfg(cwd: Path) -> None:
    if "YOLO_CONFIG_DIR" in os.environ:
        return
    local_cfg = cwd / ".yolo_cfg"
    local_cfg.mkdir(parents=True, exist_ok=True)
    os.environ["YOLO_CONFIG_DIR"] = str(local_cfg)


def main() -> None:
    parser = argparse.ArgumentParser(description="Digital adversarial patch attack for YOLOv8.")
    parser.add_argument("--config", type=str, default="configs/adv_patch_config.yaml")
    parser.add_argument("--image-dir", type=str, required=True, help="Folder containing test images.")
    parser.add_argument("--annotations", type=str, default="annotations/instances_val2017.json")
    parser.add_argument("--output-dir", type=str, default="outputs")
    args = parser.parse_args()

    cwd = Path.cwd()
    ensure_yolo_cfg(cwd)

    cfg = load_config(Path(args.config))
    set_seed(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    image_paths = list_images(Path(args.image_dir), cfg["data"]["max_images"])
    if not image_paths:
        raise ValueError(f"No images found in: {args.image_dir}")
    print(f"Loaded {len(image_paths)} images for optimization.")

    images, original_hw = build_batch(image_paths, cfg["data"]["img_size"], device)
    person_boxes = load_person_boxes_from_coco(
        Path(args.annotations), image_paths, original_hw, cfg["data"]["img_size"]
    )
    has_box = sum(1 for b in person_boxes if b is not None)
    print(f"Loaded COCO person boxes: {has_box}/{len(person_boxes)}")

    if has_box < len(person_boxes):
        yolo_box = YOLO(cfg["model"]["weights"])
        fallback_boxes = detect_person_boxes_with_yolo(
            yolo_box,
            images,
            cfg["attack"]["target_class_id"],
            cfg["attack"].get("fallback_person_conf", 0.10),
            cfg["eval"]["eval_batch_size"],
        )
        person_boxes = [
            p if p is not None else f
            for p, f in zip(person_boxes, fallback_boxes)
        ]
        has_box = sum(1 for b in person_boxes if b is not None)
        print(f"After YOLO fallback boxes: {has_box}/{len(person_boxes)}")

    yolo_train = YOLO(cfg["model"]["weights"])
    yolo_eval = YOLO(cfg["model"]["weights"])
    model = yolo_train.model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)

    class_id = cfg["attack"]["target_class_id"]
    threshold = cfg["eval"]["detect_threshold"]
    clean_metrics = evaluate_person_confidence(
        yolo_eval, model, images, class_id, threshold, cfg["eval"]["eval_batch_size"]
    )
    print(
        f"[Before Attack] avg_max_person_score={clean_metrics['avg_max_person_score']:.4f}, "
        f"person_detect_rate={clean_metrics['person_detect_rate']:.4f}, "
        f"anchor_detect_rate={clean_metrics['anchor_detect_rate']:.4f}"
    )

    patch = optimize_patch(model, images, person_boxes, cfg, device)
    attacked_images = overlay_patch(
        images,
        apply_eot(patch, cfg["eot"]),
        cfg["patch"]["area_ratio"],
        person_boxes=person_boxes,
        torso_bias=cfg["patch"]["torso_bias"],
        jitter_ratio=0.0,
        scale_range=None,
    )
    adv_metrics = evaluate_person_confidence(
        yolo_eval, model, attacked_images, class_id, threshold, cfg["eval"]["eval_batch_size"]
    )
    print(
        f"[After Attack]  avg_max_person_score={adv_metrics['avg_max_person_score']:.4f}, "
        f"person_detect_rate={adv_metrics['person_detect_rate']:.4f}, "
        f"anchor_detect_rate={adv_metrics['anchor_detect_rate']:.4f}"
    )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    patch_png = out_dir / "optimized_patch.png"
    attacked_png = out_dir / "attacked_preview.png"
    clean_png = out_dir / "clean_preview.png"

    cv2.imwrite(
        str(patch_png),
        cv2.cvtColor((patch[0].permute(1, 2, 0).cpu().numpy() * 255).astype("uint8"), cv2.COLOR_RGB2BGR),
    )
    cv2.imwrite(
        str(clean_png),
        cv2.cvtColor((images[0].permute(1, 2, 0).cpu().numpy() * 255).astype("uint8"), cv2.COLOR_RGB2BGR),
    )
    cv2.imwrite(
        str(attacked_png),
        cv2.cvtColor((attacked_images[0].permute(1, 2, 0).cpu().numpy() * 255).astype("uint8"), cv2.COLOR_RGB2BGR),
    )
    print(f"Saved patch to: {patch_png}")
    print(f"Saved clean preview to: {clean_png}")
    print(f"Saved attacked preview to: {attacked_png}")


if __name__ == "__main__":
    main()
