import os
import sys
import time
import datetime
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from tensorboardX import SummaryWriter

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from lib.config import LazyConfig, instantiate
from lib.datasets.dataloader import build_train_loader, build_test_loader
from lib.scheduler.build import build_lr_scheduler
from lib.utils.model_ema import EMA
from lib.utils.logger import create_logger
from lib.utils.env import seed_everything
from lib.utils.metric import AverageMeter
from lib.utils.checkpoint import save_checkpoint, load_checkpoint, auto_resume_helper
from lib.utils.distributed import init_distributed, is_main_process, cleanup_distributed

from tools.eval import validate


def parse_args():
    parser = argparse.ArgumentParser(description="CMGF-REC Training Script")
    parser.add_argument('--config', type=str, default='configs/refcoco_plus.py', help='Path to config file')
    parser.add_argument('--local_rank', type=int, default=0, help='Local rank for distributed training')
    parser.add_argument("opts", help="Modify config options using the command-line", default=None,
                        nargs=argparse.REMAINDER)
    return parser.parse_args()


def train_one_epoch(cfg, model, optimizer, scheduler, data_loader, scaler, writer, epoch, rank, ema=None):
    model.train()
    if hasattr(data_loader.sampler, 'set_epoch'):
        data_loader.sampler.set_epoch(epoch)

    num_iters = len(data_loader)
    batch_time = AverageMeter('Time', ':6.5f')
    data_time = AverageMeter('Data', ':6.5f')
    losses = AverageMeter('Loss', ':.4f')
    losses_det = AverageMeter('LossDet', ':.4f')
    losses_cls = AverageMeter('LossCls', ':.4f')
    losses_cl = AverageMeter('LossCL', ':.4f')

    start = time.time()
    end = time.time()

    for idx, batch_data in enumerate(data_loader):
        data_time.update(time.time() - end)

        if len(batch_data) == 7:
            (ref_iter, image_iter, box_iter, gt_box_iter, info_iter, aw_iter, negs_iter) = batch_data
        else:
            ref_iter, image_iter, box_iter, gt_box_iter, info_iter = batch_data[:5]
            aw_iter = None
            negs_iter = None

        ref_iter = ref_iter.cuda(non_blocking=True)
        image_iter = image_iter.cuda(non_blocking=True)
        box_iter = box_iter.cuda(non_blocking=True)

        if aw_iter is not None:
            aw_iter = aw_iter.cuda(non_blocking=True) if aw_iter.shape[-1] > 1 else None
        if negs_iter is not None:
            negs_iter = negs_iter.cuda(non_blocking=True) if negs_iter.shape[-1] > 1 else None

        if cfg.train.multi_scale_training:
            img_scales = cfg.train.multi_scale_training.img_scales
            h, w = img_scales[np.random.randint(0, len(img_scales))]
            image_iter = F.interpolate(image_iter, (h, w), mode='bilinear', align_corners=False)

        optimizer.zero_grad()

        with torch.cuda.amp.autocast(enabled=cfg.train.amp.enabled):
            loss, loss_det, loss_cls_val, loss_cl_val = model(
                image_iter, ref_iter, aw_iter, negs_iter, det_label=box_iter
            )

        if scaler is not None:
            scaler.scale(loss).backward()
            if cfg.train.clip_grad_norm > 0:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), cfg.train.clip_grad_norm)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if cfg.train.clip_grad_norm > 0:
                nn.utils.clip_grad_norm_(model.parameters(), cfg.train.clip_grad_norm)
            optimizer.step()

        scheduler.step()

        if ema is not None:
            ema.update_params()

        losses.update(loss.item(), image_iter.size(0))
        losses_det.update(loss_det.item(), image_iter.size(0))
        losses_cls.update(loss_cls_val.item(), image_iter.size(0))
        losses_cl.update(loss_cl_val.item(), image_iter.size(0))
        batch_time.update(time.time() - end)
        end = time.time()

        if is_main_process():
            global_step = epoch * num_iters + idx
            if writer:
                writer.add_scalar("loss/train", losses.avg, global_step=global_step)
                writer.add_scalar("loss_det/train", losses_det.avg, global_step=global_step)
                writer.add_scalar("loss_cls/train", losses_cls.avg, global_step=global_step)

            if idx % cfg.train.log_period == 0 or idx == len(data_loader) - 1:
                lr = optimizer.param_groups[0]['lr']
                memory_used = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
                etas = batch_time.avg * (num_iters - idx)
                logger.info(
                    f'Train: [{epoch}/{cfg.train.epochs}][{idx}/{num_iters}]  '
                    f'ETA: {datetime.timedelta(seconds=int(etas))} LR: {lr:.7f}  '
                    f'Time: {batch_time.val:.4f} ({batch_time.avg:.4f})  '
                    f'Loss: {losses.val:.4f} ({losses.avg:.4f})  '
                    f'Mem: {memory_used:.0f}MB'
                )

    epoch_time = time.time() - start
    logger.info(f"EPOCH {epoch} training completed in {datetime.timedelta(seconds=int(epoch_time))}")


def main(cfg):
    global best_det_acc, best_cf_acc
    best_det_acc, best_cf_acc = 0., 0.

    cfg.dataset.split = "train"
    train_set = instantiate(cfg.dataset)
    train_loader = build_train_loader(cfg, train_set, shuffle=True, drop_last=True)

    cfg.dataset.split = "val"
    val_set = instantiate(cfg.dataset)
    val_loader = build_test_loader(cfg, val_set, shuffle=False, drop_last=False)

    cfg.model.language_encoder.pretrained_emb = train_set.pretrained_emb
    cfg.model.language_encoder.token_size = train_set.token_size
    model = instantiate(cfg.model)

    if cfg.train.sync_bn.enabled:
        model = nn.SyncBatchNorm.convert_sync_batchnorm(model)

    model = model.cuda()

    if dist.is_initialized():
        model = nn.parallel.DistributedDataParallel(
            model, device_ids=[cfg.train.device], output_device=cfg.train.device, find_unused_parameters=True
        )
        model_without_ddp = model.module
    else:
        model_without_ddp = model

    if is_main_process():
        logger.info(str(model))

    params = [p for p in model.parameters() if p.requires_grad]
    cfg.optim.params = params
    optimizer = instantiate(cfg.optim)
    scheduler = build_lr_scheduler(cfg, optimizer, len(train_loader))

    ema = None
    if cfg.train.ema.enabled:
        ema = EMA(model, cfg.train.ema.alpha, cfg.train.ema.buffer_ema)

    scaler = torch.cuda.amp.GradScaler(enabled=cfg.train.amp.enabled)

    start_epoch = 0
    if cfg.train.auto_resume.enabled:
        resume_file = auto_resume_helper(cfg.train.output_dir)
        if resume_file:
            cfg.train.resume_path = resume_file

    if cfg.train.resume_path:
        start_epoch = load_checkpoint(cfg, model_without_ddp, optimizer, scheduler, logger, scaler)

    writer = SummaryWriter(log_dir=cfg.train.output_dir) if is_main_process() else None

    logger.info("Start training...")
    for epoch in range(start_epoch, cfg.train.epochs):
        train_one_epoch(cfg, model, optimizer, scheduler, train_loader, scaler, writer, epoch, cfg.train.device, ema)

        box_ap, cf_acc, _ = validate(cfg, model, val_loader, writer, epoch, val_set.ix_to_token, logger,
                                     cfg.train.device, ema=ema)

        if box_ap > best_det_acc:
            best_det_acc = box_ap
            if is_main_process():
                if ema: ema.apply_shadow()
                save_checkpoint(cfg, epoch, model_without_ddp, optimizer, scheduler, logger, det_best=True)
                if ema: ema.restore()

        if cf_acc > best_cf_acc:
            best_cf_acc = cf_acc
            if is_main_process():
                if ema: ema.apply_shadow()
                save_checkpoint(cfg, epoch, model_without_ddp, optimizer, scheduler, logger, seg_best=True)
                if ema: ema.restore()

        if epoch % cfg.train.save_period == 0 or epoch == (cfg.train.epochs - 1):
            if is_main_process():
                save_checkpoint(cfg, epoch, model_without_ddp, optimizer, scheduler, logger)

    if writer:
        writer.close()
    cleanup_distributed()


if __name__ == '__main__':
    args = parse_args()

    init_distributed(args)

    cfg = LazyConfig.load(args.config)
    cfg = LazyConfig.apply_overrides(cfg, args.opts)

    seed_everything(cfg.train.seed)

    output_dir = cfg.train.output_dir
    os.makedirs(output_dir, exist_ok=True)

    dist_rank = dist.get_rank() if dist.is_initialized() else 0
    logger = create_logger(output_dir=output_dir, dist_rank=dist_rank)

    if is_main_process():
        path = os.path.join(cfg.train.output_dir, "config.yaml")
        LazyConfig.save(cfg, path)

    main(cfg)