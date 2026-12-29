"""액션 청크 정책 모방학습(BC).

관측 하나를 받아 앞으로 H스텝의 액션을 한 번에 내는 MLP 를 전문가 데이터로 학습한다.
출력 [j] 는 "관측 시점에서 j스텝 뒤에 실행할 액션"이다. TorchScript 로 내보낸다(입력 (N, obs), 출력 (N, H*act)).

실행 (Isaac Sim 없이 돈다):
  ~/isaaclab_ws/venv/bin/python chunk_train.py --data results/chunk/expert_data.pt --out results/chunk/chunk_policy.pt
"""
import argparse
import math

import torch
import torch.nn as nn

p = argparse.ArgumentParser()
p.add_argument("--data", required=True, nargs="+", help="전문가 데이터와 DAgger 데이터(여러 개 가능)")
p.add_argument("--out", required=True)
p.add_argument("--H", type=int, default=16, help="청크 길이(스텝). 1스텝 = 20ms")
p.add_argument("--hidden", type=int, default=512)
p.add_argument("--epochs", type=int, default=40)
p.add_argument("--batch", type=int, default=8192)
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--seed", type=int, default=0)
args = p.parse_args()
torch.manual_seed(args.seed)
dev = "cuda"

ds = [torch.load(x) for x in args.data]
obs = torch.cat([d["obs"] for d in ds], 1).to(dev)
act = torch.cat([d["act"] for d in ds], 1).to(dev)
done = torch.cat([d["done"] for d in ds], 1).to(dev)
# only_idx[n] = -1 이면 모든 칸을 가르친다. 0 이상이면 그 칸만 가르친다(지연 조건에서 굴린 DAgger 데이터).
only_idx = torch.cat([d.get("only_idx", torch.full((d["obs"].shape[1],), -1, dtype=torch.long)) for d in ds]).to(dev)
T, N, D = obs.shape
A, H = act.shape[2], args.H

# left[t, n] = t 스텝부터 그 에피소드가 끝날 때까지 남은 스텝 수. 청크 목표 중 에피소드를 넘어가는 칸은 손실에서 뺀다.
left = torch.zeros(T, N, dtype=torch.long, device=dev)
nxt = torch.zeros(N, dtype=torch.long, device=dev)
for t in reversed(range(T)):
    nxt = torch.where(done[t], torch.ones_like(nxt), nxt + 1)
    left[t] = nxt

n_val = max(N // 10, 1)  # 검증은 환경 단위로 나눈다
_perm = torch.randperm(N, device=dev)
tr_envs, va_envs = _perm[n_val:], _perm[:n_val]
o_mean, o_std = obs[:, tr_envs].reshape(-1, D).mean(0), obs[:, tr_envs].reshape(-1, D).std(0).clamp_min(1e-3)
a_mean, a_std = act[:, tr_envs].reshape(-1, A).mean(0), act[:, tr_envs].reshape(-1, A).std(0).clamp_min(1e-3)
offs = torch.arange(H, device=dev)


def batch(t_idx, e_idx):
    """(관측, 목표 청크, 마스크). 목표[j] = t+j 스텝의 전문가 액션."""
    tt = (t_idx.unsqueeze(1) + offs).clamp_max(T - 1)  # (B, H)
    tgt = act[tt, e_idx.unsqueeze(1)]  # (B, H, A)
    mask = (offs.unsqueeze(0) < left[t_idx, e_idx].unsqueeze(1)) & ((t_idx.unsqueeze(1) + offs) < T)
    oi = only_idx[e_idx].unsqueeze(1)
    return obs[t_idx, e_idx], tgt, mask & (oi < 0), mask & (oi == offs.unsqueeze(0))


class ChunkPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.H, self.A = H, A
        self.register_buffer("o_mean", o_mean.clone()); self.register_buffer("o_std", o_std.clone())
        self.register_buffer("a_mean", a_mean.clone()); self.register_buffer("a_std", a_std.clone())
        h = args.hidden
        self.net = nn.Sequential(nn.Linear(D, h), nn.ELU(), nn.Linear(h, h), nn.ELU(), nn.Linear(h, h), nn.ELU(),
                                 nn.Linear(h, H * A))

    def normalized(self, o):
        return self.net((o - self.o_mean) / self.o_std).view(-1, self.H, self.A)

    def forward(self, o):
        y = self.normalized(o) * self.a_std + self.a_mean
        return y.reshape(-1, self.H * self.A)


model = ChunkPolicy().to(dev)
opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
n_tr = T * tr_envs.numel()
iters = args.epochs * math.ceil(n_tr / args.batch)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=iters, pct_start=0.05)


def loss_fn(t_idx, e_idx):
    o, tgt, m_all, m_one = batch(t_idx, e_idx)
    err = ((model.normalized(o) - (tgt - a_mean) / a_std) ** 2).mean(-1)  # (B, H)
    # 전문가 궤적(모든 칸)과 DAgger 궤적(한 칸)을 같은 비중으로 더한다
    loss = (err * m_all).sum() / m_all.sum().clamp_min(1) + (err * m_one).sum() / m_one.sum().clamp_min(1)
    return loss, err, m_all | m_one


def validate():
    model.eval()
    with torch.no_grad():
        t_idx = torch.arange(T, device=dev).repeat_interleave(va_envs.numel())
        e_idx = va_envs.repeat(T)
        tot = torch.zeros(H, device=dev); cnt = torch.zeros(H, device=dev)
        for i in range(0, t_idx.numel(), 65536):
            _, err, mask = loss_fn(t_idx[i:i + 65536], e_idx[i:i + 65536])
            tot += (err * mask).sum(0); cnt += mask.sum(0)
    model.train()
    return (tot / cnt.clamp_min(1)).cpu()


print(f"[train] data T={T} N={N} obs={D} act={A} H={H} train_samples={n_tr} iters={iters}", flush=True)
it = 0
for ep in range(args.epochs):
    perm = torch.randperm(n_tr, device=dev)
    for i in range(0, n_tr, args.batch):
        idx = perm[i:i + args.batch]
        loss, _, _ = loss_fn(idx // tr_envs.numel(), tr_envs[idx % tr_envs.numel()])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        it += 1
    if ep % 5 == 4 or ep == args.epochs - 1:
        v = validate()
        print(f"[train] epoch {ep + 1}/{args.epochs} train_loss={loss.item():.4f} val(정규화 MSE) "
              f"j=0:{v[0]:.4f} j=1~3:{v[1:4].mean():.4f} j=4~7:{v[4:8].mean():.4f} j=8~{H - 1}:{v[8:].mean():.4f}", flush=True)

model.eval()
torch.jit.script(model).save(args.out)
print(f"[train] saved {args.out}", flush=True)
