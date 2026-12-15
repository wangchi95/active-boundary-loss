import torch
import torch.nn as nn
import torch.nn.functional as F

import numpy as np
from scipy.ndimage import distance_transform_edt as distance
# can find here: https://github.com/CoinCheung/pytorch-loss/blob/af876e43218694dc8599cc4711d9a5c5e043b1b2/label_smooth.py
from .label_smooth import LabelSmoothSoftmaxCEV1 as LSSCE

# Tools
def kl_div(a,b): # q,p
    return F.softmax(b, dim=1) * (F.log_softmax(b, dim=1) - F.log_softmax(a, dim=1))   

def one_hot2dist(seg):
    res = np.zeros_like(seg)
    for i in range(len(seg)):
        posmask = seg[i].astype(bool)
        if posmask.any():
            negmask = ~posmask
            res[i] = distance(negmask) * negmask - (distance(posmask) - 1) * posmask
    return res

def class2one_hot(seg, C):
    seg = seg.unsqueeze(dim=0) if len(seg.shape) == 2 else seg
    res = torch.stack([seg == c for c in range(C)], dim=1).type(torch.int32)
    return res

@torch.no_grad()
def sparse_dist_maps(boundary, query, max_elements=2**26, window=32):
    """
    The values of ABL.get_dist_maps(boundary) at the pixels where `query` is True and 0
    elsewhere, computed on the device of the inputs.

    The loss reads the distance map only at the predicted boundary pixels and their
    neighbours, a few percent of an image, so a full distance transform is not needed.

    boundary, query: NHW bool. Returns NHW float32.
    max_elements bounds the size of the largest temporary tensor.
    window: with many queries on a wide image, columns searched before the whole row.
    """
    n, h, w = boundary.shape
    dev = boundary.device

    has_boundary = boundary.flatten(1).any(dim=1) # N
    if not bool(has_boundary.all()):
        # For an image without boundary scipy's EDT returns the distance to the point (-1, 0).
        # Add that point in an extra row to get the same values as before.
        extra = torch.zeros((n, 1, w), dtype=torch.bool, device=dev)
        boundary = torch.cat([extra, boundary], dim=1)
        boundary[:, 0, 0] = ~has_boundary
        query = torch.cat([extra, query], dim=1)
        return sparse_dist_maps(boundary, query, max_elements, window)[:, 1:]
    if w > h: # the row search below costs the width per query, so keep the width short
        return sparse_dist_maps(boundary.transpose(1, 2), query.transpose(1, 2), max_elements, window).transpose(1, 2)

    far = 2**14 # larger than any image side; 2 * far**2 still fits in int32
    # pass 1, whole map: distance to the nearest boundary pixel in the same column
    rows = torch.arange(h, dtype=torch.int32, device=dev).view(1, h, 1)
    above = torch.where(boundary, rows, torch.full_like(rows, -far)).cummax(dim=1)[0]
    below = torch.where(boundary, rows, torch.full_like(rows, 2*far)).flip(1).cummin(dim=1)[0].flip(1)
    col_dist = torch.min(rows - above, below - rows).clamp(max=far)
    col_dist2 = col_dist * col_dist # NHW

    # pass 2, queried pixels only: min_j (y - j)^2 + col_dist(x, j)^2 over the row
    out = torch.zeros((n, h, w), dtype=torch.float32, device=dev)
    qn, qx, qy = torch.nonzero(query).unbind(1)
    if qn.numel() == 0:
        return out
    cols = torch.arange(w, dtype=torch.int32, device=dev)

    def whole_row(i, j, k):
        chunk = max(1, max_elements // w)
        found = []
        for i, j, k in zip(i.split(chunk), j.split(chunk), k.split(chunk)):
            offset = k.to(torch.int32).view(-1, 1) - cols
            found.append((col_dist2[i, j] + offset * offset).min(dim=1)[0])
        return torch.cat(found)

    r = window
    if qn.numel() * w <= max_elements or w <= 2*r + 1:
        dist2 = whole_row(qn, qx, qy)
    else:
        # first only the columns within r. Columns further away add more than (r + 1)^2,
        # so a result of at most (r + 1)^2 is already exact; the rest search the whole row.
        offs = torch.arange(-r, r + 1, device=dev)
        offs2 = (offs * offs).to(torch.int32)
        chunk = max(1, max_elements // (2*r + 1))
        dist2 = []
        for i, j, k in zip(qn.split(chunk), qx.split(chunk), qy.split(chunk)):
            jj = k.view(-1, 1) + offs
            cand = col_dist2[i.view(-1, 1), j.view(-1, 1), jj.clamp(0, w - 1)] + offs2
            dist2.append(cand.masked_fill((jj < 0) | (jj >= w), far*far).min(dim=1)[0])
        dist2 = torch.cat(dist2)
        todo = torch.nonzero(dist2 > (r + 1)**2).squeeze(1)
        if todo.numel() > 0:
            dist2[todo] = whole_row(qn[todo], qx[todo], qy[todo])
    dist2 = dist2.to(torch.float32)

    # floor(sqrt(dist2)) - 1, clamped at 0, as in get_dist_maps
    dist = dist2.sqrt().floor()
    dist = dist - (dist * dist > dist2).to(dist.dtype) + ((dist + 1) * (dist + 1) <= dist2).to(dist.dtype)
    # nonzero lists the queries in the order masked_scatter_ fills them
    out.masked_scatter_(query, (dist - 1).clamp(min=0))
    return out

# Active Boundary Loss
class ABL(nn.Module):
    def __init__(self, isdetach=True, max_N_ratio = 1/100, ignore_label = 255, label_smoothing=0.2, weight = None, max_clip_dist = 20.):
        super(ABL, self).__init__()
        self.ignore_label = ignore_label
        self.label_smoothing = label_smoothing
        self.isdetach=isdetach
        self.max_N_ratio = max_N_ratio

        self.weight_func = lambda w, max_distance=max_clip_dist: torch.clamp(w, max=max_distance) / max_distance

        # (dx, dy) of the 8 neighbours followed by the center
        # | 4| 0| 5|
        # | 2| 8| 3|
        # | 6| 1| 7|
        self.offsets = torch.tensor([
            [1, 0], [-1, 0], [0, -1], [0, 1], [-1, 1], [1, 1], [-1, -1], [1, -1], [0, 0]
        ])
        # every threshold logits2boundary can reach: 1e-5, then 1.2x per step
        eps, eps_steps = 1e-5, []
        for _ in range(640):
            eps_steps.append(eps)
            eps *= 1.2
        self.eps_steps = torch.tensor(eps_steps, dtype=torch.float64).to(torch.float32)
        self._on_device = {}

        if label_smoothing == 0:
            self.criterion = nn.CrossEntropyLoss(
                weight=weight,
                ignore_index=ignore_label,
                reduction='none'
            )
        else:
            self.criterion = LSSCE(
                reduction='none',
                ignore_index=ignore_label,
                lb_smooth = label_smoothing
            )

    def _cached(self, name, device):
        key = (name, device)
        if key not in self._on_device:
            self._on_device[key] = getattr(self, name).to(device)
        return self._on_device[key]

    @torch.no_grad()
    def logits2boundary(self, logit):
        eps = 1e-5
        _, _, h, w = logit.shape
        max_N = (h*w) * self.max_N_ratio
        p = F.softmax(logit, dim=1)
        logp = F.log_softmax(logit, dim=1)
        # KL between vertically / horizontally adjacent pixels, NHW
        kl_ud = (p[:, :, :-1, :] * (logp[:, :, :-1, :] - logp[:, :, 1:, :])).sum(1)
        kl_lr = (p[:, :, :, :-1] * (logp[:, :, :, :-1] - logp[:, :, :, 1:])).sum(1)
        kl_combine = F.pad(kl_lr, [0, 1, 0, 0]) + F.pad(kl_ud, [0, 0, 0, 1])

        # avoid the case that full image is the same color: eps grows by 1.2x until at most
        # max_N pixels are above it. More than max_N pixels are above eps exactly when the
        # (floor(max_N) + 1)-th largest value is, so one top-k replaces the loop.
        k = int(max_N) + 1
        if kl_combine.numel() >= k:
            kth = torch.topk(kl_combine.flatten(), k, sorted=False)[0].min().to(torch.float32)
            eps_steps = self._cached('eps_steps', logit.device)
            eps = eps_steps[(kth > eps_steps).sum()].to(kl_combine.dtype)
        kl_combine_bin = (kl_combine > eps).to(torch.float)
        #dilate
        return F.max_pool2d(kl_combine_bin.unsqueeze(1), 3, stride=1, padding=1).squeeze(1) > 0

    def gt2boundary(self, gt, ignore_label=-1):  # gt NHW
        gt_ud = gt[:,1:,:]-gt[:,:-1,:]  # NHW
        gt_lr = gt[:,:,1:]-gt[:,:,:-1]
        gt_ud = torch.nn.functional.pad(gt_ud, [0,0,0,1,0,0], mode='constant', value=0) != 0 
        gt_lr = torch.nn.functional.pad(gt_lr, [0,1,0,0,0,0], mode='constant', value=0) != 0
        gt_combine = gt_lr+gt_ud
        del gt_lr
        del gt_ud
        
        # set 'ignore area' to all boundary
        gt_combine += (gt==ignore_label)
        
        return gt_combine > 0

    def get_direction_gt_predkl(self, pred_dist_map, pred_bound, logits):
        # NHW,NHW,NCHW
        n,x,y = torch.nonzero(pred_bound).unbind(1) # K
        max_dis = 1e5

        logits = logits.permute(0,2,3,1) # NHWC
        _, h, w, _ = logits.shape

        offsets = self._cached('offsets', logits.device)
        n_nb = n.unsqueeze(1) # K1
        x_nb = x.unsqueeze(1) + offsets[:,0] # K9
        y_nb = y.unsqueeze(1) + offsets[:,1] # K9

        # neighbours outside of the image can never be the target direction
        pred_dist_map_d = F.pad(pred_dist_map, (1,1,1,1), mode='constant', value=max_dis) # N(H+2)(W+2)
        # direction_gt shound be Nk  (K9->K)
        direction_gt = torch.argmin(pred_dist_map_d[n_nb, x_nb+1, y_nb+1], dim=1)

        # delete if min is 8 (local position)
        keep = direction_gt != 8
        direction_gt = direction_gt[keep]
        n, x, y, n_nb = n[keep], x[keep], y[keep], n_nb[keep]
        x_nb = x_nb[keep,:8].clamp(0, h-1) # replicate the logits at the image border
        y_nb = y_nb[keep,:8].clamp(0, w-1)

        kl_center = logits[n,x,y] # KC
        kl_neighbour = logits[n_nb,x_nb,y_nb] # K8C
        if self.isdetach:
            kl_neighbour = kl_neighbour.detach()
        # kl_div normalizes over dim=1
        direction_pred = kl_div(kl_center.unsqueeze(2), kl_neighbour.transpose(1,2)).sum(1) # KC8->K8

        weight_ce = pred_dist_map[n,x,y]

        return direction_gt, direction_pred, weight_ce

    def get_dist_maps(self, target): # boundary map NHW -> full distance map NHW
        boundary = (target != 0).cpu().numpy()
        # same values as one_hot2dist, with one EDT per image instead of two
        dist_maps = np.stack([np.maximum(np.floor(distance(~b)) - 1, 0) for b in boundary])
        return torch.from_numpy(dist_maps.astype(np.float32)).to(target.device)

    def forward(self, logits, target):
        eps = 1e-10
        ph, pw = logits.size(2), logits.size(3)
        h, w = target.size(1), target.size(2)

        if ph != h or pw != w:
            logits = F.interpolate(input=logits, size=(
                h, w), mode='bilinear', align_corners=True)

        pred_boundary = self.logits2boundary(logits)
        if pred_boundary.sum() < 1: # avoid nan
            return None # you should check in the outside. if None, skip this loss.

        gt_boundary = self.gt2boundary(target, ignore_label=self.ignore_label)

        # the distance map is only read at the predicted boundary pixels and their neighbours
        query = F.max_pool2d(pred_boundary.to(torch.float).unsqueeze(1), 3, stride=1, padding=1).squeeze(1) > 0
        dist_maps = sparse_dist_maps(gt_boundary, query)

        direction_gt, direction_pred, weight_ce = self.get_direction_gt_predkl(dist_maps, pred_boundary, logits) # NHW,NHW,NCHW
        if direction_gt.numel() == 0: # avoid nan
            return None

        # direction_pred [K,8], direction_gt [K]
        loss = self.criterion(direction_pred, direction_gt) # careful
        
        weight_ce = self.weight_func(weight_ce)
        loss = (loss * weight_ce).mean()  # add distance weight

        return loss


if __name__ == '__main__':
    from torch.backends import cudnn
    import os
    import random
    cudnn.benchmark = False
    cudnn.deterministic = True

    seed = 0
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    random.seed(seed)
    np.random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)

    n,c,h,w = 1,2,100,100
    gt = torch.zeros((n,h,w)).to(device)
    gt[0,5] = 1
    gt[0,50] = 1
    logits = torch.randn((n,c,h,w)).to(device)

    abl = ABL()
    print(abl(logits, gt))