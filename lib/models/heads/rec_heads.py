import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from lib.layers.activation import get_activation
from lib.models.utils.box_op import bboxes_iou
from lib.models.losses.iou_loss import IOUloss


class HSigmoid(nn.Module):
    """ Hard Sigmoid implementation. """

    def __init__(self, inplace=True):
        super(HSigmoid, self).__init__()
        self.relu = nn.ReLU6(inplace=inplace)

    def forward(self, x):
        return self.relu(x + 3) / 6


class HSwish(nn.Module):
    """ Hard Swish implementation. """

    def __init__(self, inplace=True):
        super(HSwish, self).__init__()
        self.sigmoid = HSigmoid(inplace=inplace)

    def forward(self, x):
        return x * self.sigmoid(x)


class CoordinateAttention(nn.Module):
    """
    Coordinate Attention for efficient mobile network design.
    Paper: https://arxiv.org/abs/2103.02907
    """

    def __init__(self, inp, oup, reduction=32):
        super(CoordinateAttention, self).__init__()
        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))

        mip = max(8, inp // reduction)

        self.conv1 = nn.Conv2d(inp, mip, kernel_size=1, stride=1, padding=0)
        self.bn1 = nn.BatchNorm2d(mip)
        self.act = HSwish()

        self.conv_h = nn.Conv2d(mip, oup, kernel_size=1, stride=1, padding=0)
        self.conv_w = nn.Conv2d(mip, oup, kernel_size=1, stride=1, padding=0)

    def forward(self, x):
        identity = x
        n, c, h, w = x.size()
        x_h = self.pool_h(x)
        x_w = self.pool_w(x).permute(0, 1, 3, 2).contiguous()

        y = torch.cat([x_h, x_w], dim=2)
        y = self.conv1(y)
        y = self.bn1(y)
        y = self.act(y)

        x_h, x_w = torch.split(y, [h, w], dim=2)
        x_w = x_w.permute(0, 1, 3, 2).contiguous()

        a_h = self.conv_h(x_h).sigmoid()
        a_w = self.conv_w(x_w).sigmoid()

        return identity * a_w * a_h


class BaseConv(nn.Module):
    """ Standard Conv2d -> BatchNorm -> Activation block """

    def __init__(self, in_channels, out_channels, ksize, stride, groups=1, bias=False, act="silu"):
        super().__init__()
        pad = (ksize - 1) // 2
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=ksize, stride=stride, padding=pad, groups=groups,
                              bias=bias)
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = get_activation(act, inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class DWConv(nn.Module):
    """ Depthwise Separable Convolution """

    def __init__(self, in_channels, out_channels, ksize, stride=1, act="silu"):
        super().__init__()
        self.dconv = BaseConv(in_channels, in_channels, ksize=ksize, stride=stride, groups=in_channels, act=act)
        self.pconv = BaseConv(in_channels, out_channels, ksize=1, stride=1, groups=1, act=act)

    def forward(self, x):
        return self.pconv(self.dconv(x))


class CoordinateAwareHead(nn.Module):
    def __init__(self, label_smooth=0.0, num_classes=0, width=1.0, strides=[32, ], in_channels=[512, ], act="silu",
                 depthwise=False):
        """
        Decoupled Prediction Head with Coordinate Attention Integration.
        """
        super().__init__()
        self.label_smooth = label_smooth
        self.n_anchors = 1
        self.num_classes = num_classes
        self.decode_in_inference = True

        self.cls_convs = nn.ModuleList()
        self.reg_convs = nn.ModuleList()
        self.cls_preds = nn.ModuleList()
        self.reg_preds = nn.ModuleList()
        self.obj_preds = nn.ModuleList()
        self.stems = nn.ModuleList()

        self.coord_att_modules = nn.ModuleList()

        self.cf_classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(1024, 64),
            nn.ReLU(),
            nn.Linear(64, 2),
            nn.Softmax(dim=1)
        )
        self.cls_loss = nn.CrossEntropyLoss()

        Conv = DWConv if depthwise else BaseConv

        for i in range(len(in_channels)):
            channels_out = int(256 * width)
            self.stems.append(
                BaseConv(in_channels=int(in_channels[i] * width), out_channels=channels_out, ksize=1, stride=1, act=act)
            )

            self.reg_convs.append(nn.Sequential(*[
                Conv(channels_out, channels_out, 3, 1, act=act),
                Conv(channels_out, channels_out, 3, 1, act=act),
            ]))

            self.coord_att_modules.append(CoordinateAttention(inp=channels_out, oup=channels_out))

            self.reg_preds.append(nn.Conv2d(channels_out, 4, 1, 1, 0))
            self.obj_preds.append(nn.Conv2d(channels_out, 1, 1, 1, 0))

        self.use_l1 = False
        self.l1_loss = nn.L1Loss(reduction="none")
        self.bcewithlog_loss = nn.BCEWithLogitsLoss(reduction="none")
        self.iou_loss = IOUloss(reduction="none")
        self.strides = strides

    def initialize_biases(self, prior_prob):
        for conv in self.obj_preds:
            b = conv.bias.view(self.n_anchors, -1)
            b.data.fill_(-math.log((1 - prior_prob) / prior_prob))
            conv.bias = torch.nn.Parameter(b.view(-1), requires_grad=True)

    def forward(self, xin, cin, yin=None, labels=None, imgs=None):
        if isinstance(xin, torch.Tensor): xin = [xin]

        reg_x_cls = self.stems[0](cin)
        reg_feat_cls = self.reg_convs[0](reg_x_cls)
        ks = math.floor(reg_feat_cls.shape[2] / 2.0)
        pooled = F.avg_pool2d(reg_feat_cls, ks, ks)
        cls_pred = self.cf_classifier(pooled)

        if labels is not None:
            cls_id = labels[:, :, 4].reshape(-1).to(torch.int64)
            labels_box = labels[:, :, :4].clone()
            labels_box *= xin[0].shape[-2] * self.strides[0]
        else:
            labels_box = None

        outputs = []
        origin_preds = []
        x_shifts, y_shifts, expanded_strides = [], [], []


        for k, (reg_conv, stride_this_level, x) in enumerate(zip(self.reg_convs, self.strides, xin)):
            x = self.stems[k](x)
            reg_feat = reg_conv(x)


            reg_feat = reg_feat + self.coord_att_modules[k](reg_feat)

            reg_output = self.reg_preds[k](reg_feat)
            obj_output = self.obj_preds[k](reg_feat)

            if self.training:
                output = torch.cat([reg_output, obj_output], 1)
                output, grid = self.get_output_and_grid(output, stride_this_level, xin[0].dtype)
                x_shifts.append(grid[:, :, 0])
                y_shifts.append(grid[:, :, 1])
                expanded_strides.append(torch.zeros(1, grid.shape[1]).fill_(stride_this_level).type_as(xin[0]))

                if self.use_l1:
                    bs, _, hs, ws = reg_output.shape
                    reg_out_flat = reg_output.view(bs, 1, 4, hs, ws).permute(0, 1, 3, 4, 2).reshape(bs, -1, 4)
                    origin_preds.append(reg_out_flat.clone())
            else:
                output = torch.cat([reg_output, obj_output.sigmoid()], 1)
            outputs.append(output)

        if self.training:
            return self.get_losses(imgs, x_shifts, y_shifts, expanded_strides, labels_box, torch.cat(outputs, 1),
                                   origin_preds, xin[0].dtype, cls_label=cls_id), self.cls_loss(cls_pred, cls_id)
        else:
            self.hw = [x.shape[-2:] for x in outputs]
            outputs = torch.cat([x.flatten(start_dim=2) for x in outputs], dim=2).permute(0, 2, 1)
            outputs = self.decode_outputs(outputs, xin[0].dtype)


            outputs[:, :, 0] = outputs[:, :, 0] - outputs[:, :, 2] / 2
            outputs[:, :, 1] = outputs[:, :, 1] - outputs[:, :, 3] / 2
            outputs[:, :, 2] = outputs[:, :, 0] + outputs[:, :, 2]
            outputs[:, :, 3] = outputs[:, :, 1] + outputs[:, :, 3]

            score = outputs[:, :, 4]
            batchsize = outputs.size(0)
            ind = torch.argmax(score, -1).unsqueeze(1).unsqueeze(1).repeat(1, 1, outputs.size(-1))
            pred = torch.gather(outputs, 1, ind)
            return pred.view(batchsize, -1), cls_pred

    def get_output_and_grid(self, output, stride, dtype):
        bs, n_anchor, n_ch, hs, ws = output.shape[0], self.n_anchors, 5 + self.num_classes, output.shape[-2], \
        output.shape[-1]
        yv, xv = torch.meshgrid([torch.arange(hs, device=output.device), torch.arange(ws, device=output.device)],
                                indexing='ij')
        grid = torch.stack((xv, yv), 2).view(1, 1, hs, ws, 2).to(dtype)
        output = output.view(bs, n_anchor, n_ch, hs, ws).permute(0, 1, 3, 4, 2).reshape(bs, n_anchor * hs * ws, -1)
        grid = grid.view(1, -1, 2)
        output[..., :2] = (output[..., :2] + grid) * stride
        output[..., 2:4] = torch.exp(output[..., 2:4]) * stride
        return output, grid

    def decode_outputs(self, outputs, dtype):
        grids, strides_list = [], []
        for (hs, ws), stride in zip(self.hw, self.strides):
            yv, xv = torch.meshgrid([torch.arange(hs, device=outputs.device), torch.arange(ws, device=outputs.device)],
                                    indexing='ij')
            grid = torch.stack((xv, yv), 2).view(1, -1, 2)
            grids.append(grid)
            strides_list.append(torch.full((1, grid.shape[1], 1), stride, device=outputs.device))
        grids = torch.cat(grids, dim=1).to(dtype)
        strides_all = torch.cat(strides_list, dim=1).to(dtype)
        outputs[..., :2] = (outputs[..., :2] + grids) * strides_all
        outputs[..., 2:4] = torch.exp(outputs[..., 2:4]) * strides_all
        return outputs

    def get_losses(self, imgs, x_shifts, y_shifts, expanded_strides, labels, outputs, origin_preds, dtype, cls_label=0):
        bbox_preds = outputs[:, :, :4]
        obj_preds = outputs[:, :, 4].unsqueeze(-1)
        nlabel = (labels.sum(dim=2) > 0).sum(dim=1)
        total_num_anchors = outputs.shape[1]
        x_shifts = torch.cat(x_shifts, 1)
        y_shifts = torch.cat(y_shifts, 1)
        expanded_strides = torch.cat(expanded_strides, 1)
        if self.use_l1: origin_preds = torch.cat(origin_preds, 1)

        reg_targets, l1_targets, obj_targets, fg_masks = [], [], [], []
        num_fg = 0.0

        for batch_idx in range(outputs.shape[0]):
            num_gt = int(nlabel[batch_idx])
            if num_gt == 0 or cls_label[batch_idx] == 1:
                reg_target = outputs.new_zeros((0, 4))
                l1_target = outputs.new_zeros((0, 4))
                obj_target = outputs.new_zeros((total_num_anchors, 1))
                fg_mask = outputs.new_zeros(total_num_anchors).bool()
            else:
                gt_bboxes_per_image = labels[batch_idx, :num_gt, :4]
                bboxes_preds_per_image = bbox_preds[batch_idx]


                fg_mask, _, matched_gt_inds, num_fg_img = self.get_assignments(
                    batch_idx, num_gt, total_num_anchors, gt_bboxes_per_image, None,
                    bboxes_preds_per_image, expanded_strides, x_shifts, y_shifts, None,
                    bbox_preds, obj_preds, labels, imgs)

                num_fg += num_fg_img
                obj_target = fg_mask.unsqueeze(-1)
                reg_target = gt_bboxes_per_image[matched_gt_inds]
                if self.use_l1:
                    l1_target = self.get_l1_target(outputs.new_zeros((num_fg_img, 4)),
                                                   gt_bboxes_per_image[matched_gt_inds],
                                                   expanded_strides[0][fg_mask], x_shifts[0][fg_mask],
                                                   y_shifts[0][fg_mask])

            reg_targets.append(reg_target)
            obj_targets.append(obj_target.to(dtype))
            fg_masks.append(fg_mask)
            if self.use_l1: l1_targets.append(l1_target)

        reg_targets = torch.cat(reg_targets, 0)
        obj_targets = torch.cat(obj_targets, 0)
        fg_masks = torch.cat(fg_masks, 0)
        num_fg = max(num_fg, 1)

        loss_iou = (self.iou_loss(bbox_preds.view(-1, 4)[fg_masks], reg_targets)).sum() / num_fg
        loss_obj = (self.bcewithlog_loss(obj_preds.view(-1, 1),
                                         obj_targets.clamp(self.label_smooth, 1. - self.label_smooth)
                                         if self.label_smooth > 0. else obj_targets)).sum() / num_fg

        loss_l1 = (self.l1_loss(origin_preds.view(-1, 4)[fg_masks],
                                torch.cat(l1_targets, 0))).sum() / num_fg if self.use_l1 else 0.0

        reg_weight = 5.0
        return reg_weight * loss_iou + loss_obj + loss_l1

    def get_l1_target(self, l1_target, gt, stride, x_shifts, y_shifts, eps=1e-8):
        l1_target[:, 0] = gt[:, 0] / stride - x_shifts
        l1_target[:, 1] = gt[:, 1] / stride - y_shifts
        l1_target[:, 2] = torch.log(gt[:, 2] / stride + eps)
        l1_target[:, 3] = torch.log(gt[:, 3] / stride + eps)
        return l1_target

    @torch.no_grad()
    def get_assignments(self, batch_idx, num_gt, total_num_anchors, gt_bboxes_per_image, gt_classes,
                        bboxes_preds_per_image, expanded_strides, x_shifts, y_shifts, cls_preds, bbox_preds, obj_preds,
                        labels, imgs, mode="gpu"):

        if mode == "cpu":
            gt_bboxes_per_image = gt_bboxes_per_image.cpu().float()
            bboxes_preds_per_image = bboxes_preds_per_image.cpu().float()
            expanded_strides = expanded_strides.cpu().float()
            x_shifts = x_shifts.cpu()
            y_shifts = y_shifts.cpu()

        fg_mask, is_in_boxes_and_center = self.get_in_boxes_info(gt_bboxes_per_image, expanded_strides, x_shifts,
                                                                 y_shifts, total_num_anchors, num_gt)
        bboxes_preds_per_image = bboxes_preds_per_image[fg_mask]
        pair_wise_ious = bboxes_iou(gt_bboxes_per_image, bboxes_preds_per_image, False)
        pair_wise_ious_loss = -torch.log(pair_wise_ious + 1e-8)
        cost = 3.0 * pair_wise_ious_loss + 100000.0 * (~is_in_boxes_and_center)
        num_fg, pred_ious_this_matching, matched_gt_inds = self.dynamic_k_matching(cost, pair_wise_ious, num_gt,
                                                                                   fg_mask)

        if mode == "cpu":
            fg_mask = fg_mask.cuda()
            pred_ious_this_matching = pred_ious_this_matching.cuda()
            matched_gt_inds = matched_gt_inds.cuda()

        return fg_mask, pred_ious_this_matching, matched_gt_inds, num_fg

    def get_in_boxes_info(self, gt_bboxes_per_image, expanded_strides, x_shifts, y_shifts, total_num_anchors, num_gt):
        expanded_strides_per_image = expanded_strides[0]
        x_shifts_per_image = x_shifts[0] * expanded_strides_per_image
        y_shifts_per_image = y_shifts[0] * expanded_strides_per_image
        x_centers_per_image = (x_shifts_per_image + 0.5 * expanded_strides_per_image).unsqueeze(0).repeat(num_gt, 1)
        y_centers_per_image = (y_shifts_per_image + 0.5 * expanded_strides_per_image).unsqueeze(0).repeat(num_gt, 1)

        gt_bboxes_per_image_l = (gt_bboxes_per_image[:, 0] - 0.5 * gt_bboxes_per_image[:, 2]).unsqueeze(1).repeat(1,
                                                                                                                  total_num_anchors)
        gt_bboxes_per_image_r = (gt_bboxes_per_image[:, 0] + 0.5 * gt_bboxes_per_image[:, 2]).unsqueeze(1).repeat(1,
                                                                                                                  total_num_anchors)
        gt_bboxes_per_image_t = (gt_bboxes_per_image[:, 1] - 0.5 * gt_bboxes_per_image[:, 3]).unsqueeze(1).repeat(1,
                                                                                                                  total_num_anchors)
        gt_bboxes_per_image_b = (gt_bboxes_per_image[:, 1] + 0.5 * gt_bboxes_per_image[:, 3]).unsqueeze(1).repeat(1,
                                                                                                                  total_num_anchors)

        b_l = x_centers_per_image - gt_bboxes_per_image_l
        b_r = gt_bboxes_per_image_r - x_centers_per_image
        b_t = y_centers_per_image - gt_bboxes_per_image_t
        b_b = gt_bboxes_per_image_b - y_centers_per_image

        bbox_deltas = torch.stack([b_l, b_t, b_r, b_b], 2)
        is_in_boxes = bbox_deltas.min(dim=-1).values > 0.0
        is_in_boxes_all = is_in_boxes.sum(dim=0) > 0

        center_radius = 2.5
        gt_l = gt_bboxes_per_image[:, 0].unsqueeze(1) - center_radius * expanded_strides_per_image.unsqueeze(0)
        gt_r = gt_bboxes_per_image[:, 0].unsqueeze(1) + center_radius * expanded_strides_per_image.unsqueeze(0)
        gt_t = gt_bboxes_per_image[:, 1].unsqueeze(1) - center_radius * expanded_strides_per_image.unsqueeze(0)
        gt_b = gt_bboxes_per_image[:, 1].unsqueeze(1) + center_radius * expanded_strides_per_image.unsqueeze(0)

        c_l = x_centers_per_image - gt_l
        c_r = gt_r - x_centers_per_image
        c_t = y_centers_per_image - gt_t
        c_b = gt_b - y_centers_per_image

        center_deltas = torch.stack([c_l, c_t, c_r, c_b], 2)
        is_in_centers = center_deltas.min(dim=-1).values > 0.0
        is_in_centers_all = is_in_centers.sum(dim=0) > 0

        is_in_boxes_anchor = is_in_boxes_all | is_in_centers_all
        is_in_boxes_and_center = (is_in_boxes[:, is_in_boxes_anchor] & is_in_centers[:, is_in_boxes_anchor])
        return is_in_boxes_anchor, is_in_boxes_and_center

    def dynamic_k_matching(self, cost, pair_wise_ious, num_gt, fg_mask):
        matching_matrix = torch.zeros_like(cost)
        ious_in_boxes_matrix = pair_wise_ious
        n_candidate_k = min(10, ious_in_boxes_matrix.size(1))
        topk_ious, _ = torch.topk(ious_in_boxes_matrix, n_candidate_k, dim=1)
        dynamic_ks = torch.clamp(topk_ious.sum(1).int(), min=1)

        for gt_idx in range(num_gt):
            _, pos_idx = torch.topk(cost[gt_idx], k=dynamic_ks[gt_idx].item(), largest=False)
            matching_matrix[gt_idx][pos_idx] = 1.0

        anchor_matching_gt = matching_matrix.sum(0)
        if (anchor_matching_gt > 1).sum() > 0:
            _, cost_argmin = torch.min(cost[:, anchor_matching_gt > 1], dim=0)
            matching_matrix[:, anchor_matching_gt > 1] *= 0.0
            matching_matrix[cost_argmin, anchor_matching_gt > 1] = 1.0

        fg_mask_inboxes = matching_matrix.sum(0) > 0.0
        num_fg = fg_mask_inboxes.sum().item()
        fg_mask[fg_mask.clone()] = fg_mask_inboxes
        matched_gt_inds = matching_matrix[:, fg_mask_inboxes].argmax(0)
        pred_ious_this_matching = (matching_matrix * pair_wise_ious).sum(0)[fg_mask_inboxes]
        return num_fg, pred_ious_this_matching, matched_gt_inds