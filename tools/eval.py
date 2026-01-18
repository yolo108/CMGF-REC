import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import argparse
import numpy as np
import torch
import torch.distributed as dist
import csv
import time

from lib.config import instantiate, LazyConfig
from lib.datasets.dataloader import build_test_loader
from lib.models.utils import batch_box_iou
from lib.utils.env import seed_everything
from lib.utils.logger import create_logger
from lib.utils.metric import AverageMeter
from lib.utils.distributed import is_main_process


def yolobox2label(box, info_img):
    """
    Transform YOLO box (416x416) back to original image coordinates.
    """
    try:
        h_ori, w_ori, nh, nw, dx, dy = info_img[:6]
        x1, y1, x2, y2 = box[:4]

        box_w_canvas = x2 - x1
        box_h_canvas = y2 - y1

        real_x1 = ((x1 - dx) / nw) * w_ori
        real_y1 = ((y1 - dy) / nh) * h_ori

        real_w = (box_w_canvas / nw) * w_ori
        real_h = (box_h_canvas / nh) * h_ori

        label = [real_x1, real_y1, real_x1 + real_w, real_y1 + real_h]
        if len(box) > 4:
            return np.concatenate([np.array(label), box[4:]])
        return np.array(label)
    except:
        return box[:4]


def decode_ref(ref_t, ix_to_token):
    return " ".join([ix_to_token.get(str(int(t)), ix_to_token.get(int(t), "[UNK]")) for t in ref_t if t != 0])


def validate(cfg, model, data_loader, writer, epoch, ix_to_token, logger, rank,
             save_ids=None, prefix='Val', ema=None, visualize=False):
    if ema is not None:
        ema.apply_shadow()

    model.eval()

    batch_time = AverageMeter('Time', ':6.5f')
    box_ap = AverageMeter('AP', ':.4f')
    cf_acc = AverageMeter('Cf', ':.4f')
    cls_acc = AverageMeter('Cls', ':.4f')

    # Confusion Matrix for Counterfactual Analysis
    confusion_matrix = torch.zeros([2, 2])
    num_batches = len(data_loader)

    with torch.no_grad():
        end = time.time()
        for idx, batch_data in enumerate(data_loader):
            ref, img, box_label, gt_raw, info, aw, negs = batch_data

            ref = ref.cuda(non_blocking=True)
            img = img.cuda(non_blocking=True)
            if ref.ndim == 3: ref = ref.squeeze(1)

            aw_cuda = aw.cuda(non_blocking=True) if aw is not None else None
            neg_cuda = negs.cuda(non_blocking=True) if negs is not None else None

            # Model Inference
            pred_box, cls_pred = model(img, ref, aw=aw_cuda, neg=neg_cuda, alpha=0.25)

            # Prepare Ground Truth
            gt_raw = gt_raw.squeeze(1)
            gt_raw[:, 2] += gt_raw[:, 0]
            gt_raw[:, 3] += gt_raw[:, 1]

            pred_np = pred_box.squeeze(1).cpu().numpy()
            gt_np = gt_raw.cpu().numpy()
            info_np = info.cpu().numpy() if isinstance(info, torch.Tensor) else np.array(info)

            # Restore Coordinates
            for i in range(len(gt_np)):
                pred_np[i] = yolobox2label(pred_np[i], info_np[i])

            # Metrics Calculation
            cls_predictions = torch.argmax(cls_pred, dim=1).cpu()
            cf_label = box_label[:, :, -1].view(-1).cpu()

            # Update Confusion Matrix
            for p, gt in zip(cls_predictions.numpy().astype(np.int8), cf_label.numpy().astype(np.int8)):
                confusion_matrix[p, gt] += 1.0

            # Filter positive samples for Box AP
            pos_mask = (cf_label == 0)
            pos_idx = pos_mask.nonzero(as_tuple=True)[0].cpu().numpy()
            TN_count = ((cf_label != 0) & (cls_predictions == cf_label)).sum().item()

            if len(pos_idx) > 0:
                iou_scores = batch_box_iou(
                    torch.from_numpy(gt_np[pos_idx]),
                    torch.from_numpy(pred_np[pos_idx])
                )
                box_ap.update((iou_scores > 0.5).float().mean().item(), len(pos_idx))

                # Counterfactual Accuracy
                TP_mask = (cls_predictions[pos_idx] == 0)
                if TP_mask.any():
                    tp_iou = iou_scores[TP_mask]
                    correct_pos_count = (tp_iou > 0.5).sum().item()
                else:
                    correct_pos_count = 0

                cf_acc.update((correct_pos_count + TN_count) / cf_label.size(0), cf_label.size(0))
            else:
                cf_acc.update(TN_count / cf_label.size(0), cf_label.size(0))

            cls_acc.update((cls_predictions == cf_label).float().mean().item(), cf_label.size(0))

            batch_time.update(time.time() - end)
            end = time.time()

            if idx % 50 == 0:
                memory_used = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
                logger.info(
                    f'[{prefix}] [{idx}/{num_batches}] '
                    f'BoxAP: {box_ap.avg:.4f} CfAcc: {cf_acc.avg:.4f} Mem: {memory_used:.0f}MB'
                )

    if is_main_process():
        logger.info(f"[Summary] {prefix} Final Results -> BoxAP@0.5: {box_ap.avg:.4f}, CfAcc: {cf_acc.avg:.4f}")

    if ema is not None:
        ema.restore()

    return float(box_ap.avg), float(cf_acc.avg), float(cls_acc.avg)


def main(cfg, args):
    if not dist.is_initialized():
        dist.init_process_group(backend='gloo', init_method='env://')

    # Determine splits based on dataset name
    ds_name = cfg.dataset.dataset.lower()
    if 'refcocog' in ds_name:
        prefixes = ['Val', 'Test']
    elif 'refcoco' in ds_name:
        prefixes = ['Val', 'testA', 'testB']
    else:
        prefixes = ['Val', 'Test']

    loaders = []
    final_prefixes = []
    val_set = None

    for p in prefixes:
        cfg.dataset.split = 'val' if p == 'Val' else p.lower()
        if p == 'testA': cfg.dataset.split = 'testA'
        if p == 'testB': cfg.dataset.split = 'testB'

        try:
            ds = instantiate(cfg.dataset)
            if val_set is None: val_set = ds
            loaders.append(build_test_loader(cfg, ds, shuffle=False, drop_last=False))
            final_prefixes.append(p)
        except Exception as e:
            print(f"Skipping split {p}: {e}")

    # Initialize Model
    cfg.model.language_encoder.pretrained_emb = val_set.pretrained_emb
    cfg.model.language_encoder.token_size = val_set.token_size
    model = instantiate(cfg.model).cuda()

    if args.eval_weights and os.path.exists(args.eval_weights):
        checkpoint = torch.load(args.eval_weights, map_location='cuda')
        model.load_state_dict(checkpoint['state_dict'], strict=False)
        logger.info(f"Loaded weights from {args.eval_weights}")

    # Evaluate
    for loader, prefix in zip(loaders, final_prefixes):
        validate(cfg, model, loader, None, 0, val_set.ix_to_token, logger, 0, prefix=prefix, visualize=args.visualize)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="CMGF-REC Evaluation")
    parser.add_argument('--config', type=str, required=True, help='Path to config file')
    parser.add_argument('--eval-weights', type=str, default='', help='Path to .pth model weights')
    parser.add_argument('--visualize', action='store_true', help='Enable visualization output')
    parser.add_argument("opts", help="Modify config options using the command-line", default=None,
                        nargs=argparse.REMAINDER)
    args = parser.parse_args()

    cfg = LazyConfig.load(args.config)
    cfg = LazyConfig.apply_overrides(cfg, args.opts)

    seed_everything(cfg.train.seed)

    output_dir = cfg.train.output_dir
    os.makedirs(output_dir, exist_ok=True)
    logger = create_logger(output_dir=output_dir, dist_rank=0)

    main(cfg, args)