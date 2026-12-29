"""Training losses and distillation helpers."""
import torch
import torch.nn.functional as F


def soft_loss(logits, y_bpm, grid, sigma=2.5, l1_weight=0.2):
    """Gaussian soft-label cross entropy plus an L1 term on the expected HR."""
    q = torch.exp(-0.5 * ((y_bpm.unsqueeze(-1) - grid.view(1, 1, -1)) / sigma) ** 2)
    q = q / q.sum(-1, keepdim=True).clamp_min(1e-12)
    logp = torch.log_softmax(logits, -1)
    ce = -(q * logp).sum(-1).mean()
    prob = torch.softmax(logits, -1)
    pred = (prob * grid.view(1, 1, -1)).sum(-1)
    return ce + l1_weight * (pred - y_bpm).abs().mean()


def kl_distill(student_logits, teacher_logits, temperature=1.0):
    """KL(teacher || student), scaled by T^2 as in standard logit distillation."""
    temp = float(temperature)
    logps = F.log_softmax(student_logits / temp, dim=-1)
    logpt = F.log_softmax(teacher_logits / temp, dim=-1)
    pt = logpt.exp()
    return (pt * (logpt - logps)).sum(dim=-1).mean() * (temp * temp)
