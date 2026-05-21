import torch
import torch.nn as nn


def freeze(module: nn.Module):
    for p in module.parameters():
        p.requires_grad = False


def unfreeze(module: nn.Module):
    for p in module.parameters():
        p.requires_grad = True


def groupRoutingLoss(aux, eps=1e-8):
    route_weights = aux["route_weights"]          # [B, E]
    current_mask = aux["current_stage_mask"].bool()  # [E]
    old_mask = aux["old_stage_mask"].bool()          # [E]
    is_new = aux["is_new"]                        # [B]
    is_replay = aux["is_replay"]                  # [B]

    losses = []

    if is_new is not None and is_new.any():
        current_prob = route_weights[is_new][:, current_mask].sum(dim=-1)
        loss_new = -torch.log(current_prob.clamp_min(eps)).mean()
        losses.append(loss_new)

    if is_replay is not None and is_replay.any() and old_mask.any():
        old_prob = route_weights[is_replay][:, old_mask].sum(dim=-1)
        loss_old = -torch.log(old_prob.clamp_min(eps)).mean()
        losses.append(loss_old)

    if len(losses) == 0:
        return route_weights.sum() * 0.0

    return sum(losses) / len(losses)


def groupRoutingLossV2(aux, new_margin=0.6, old_margin=0.6):
    route_weights = aux["route_weights"]
    current_mask = aux["current_stage_mask"].bool()
    old_mask = aux["old_stage_mask"].bool()
    is_new = aux["is_new"]
    is_replay = aux["is_replay"]

    losses = []

    if is_new is not None and is_new.any():
        current_prob = route_weights[is_new][:, current_mask].sum(dim=-1)
        loss_new = torch.relu(new_margin - current_prob).mean()
        losses.append(loss_new)

    if is_replay is not None and is_replay.any() and old_mask.any():
        old_prob = route_weights[is_replay][:, old_mask].sum(dim=-1)
        loss_old = torch.relu(old_margin - old_prob).mean()
        losses.append(loss_old)

    if len(losses) == 0:
        return route_weights.sum() * 0.0

    return sum(losses) / len(losses)


def contrastiveLoss(features, labels, temperature=.01, eps=1e-8):
    """
    features: [B, D]
    labels: [B]
    """
    device = features.device
    labels = labels.view(-1, 1)

    features = nn.functional.normalize(features, dim=1)

    similarity = torch.matmul(features, features.T) / temperature  # [B, B]

    logits_mask = torch.ones_like(similarity, device=device)
    logits_mask.fill_diagonal_(0)

    positive_mask = torch.eq(labels, labels.T).float().to(device)
    positive_mask = positive_mask * logits_mask

    similarity = similarity - similarity.max(dim=1, keepdim=True)[0].detach()

    exp_logits = torch.exp(similarity) * logits_mask
    log_prob = similarity - torch.log(exp_logits.sum(dim=1, keepdim=True).clamp_min(eps))

    positive_count = positive_mask.sum(dim=1)
    valid = positive_count > 0

    if valid.sum() == 0:
        return features.sum() * 0.0

    mean_log_prob_pos = (positive_mask * log_prob).sum(dim=1) / positive_count.clamp_min(1.0)

    loss = -mean_log_prob_pos[valid].mean()
    return loss
