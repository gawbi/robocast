"""ACT(Action Chunking Transformer) 모방학습. 상태 관측만 쓰는 판이다(카메라 없음).

관측 하나를 받아 앞으로 H스텝의 동작을 한 번에 낸다. 출력 [j] 는 "관측 시점에서 j스텝 뒤에 실행할 동작"이다.
chunk_train.py(MLP)와 데이터 형식, 목표와 마스크의 뜻, 내보내는 형식이 같다(TorchScript, 입력 (N, obs), 출력 (N, H*act)).
그래서 delay_sweep.py, blackout_sweep.py, render_conveyor.py 를 --chunk_H 만 바꿔 그대로 쓴다.

구조 (Zhao 외, 2023 의 ACT 를 상태 입력에 맞춰 줄였다)
  - 학습 때만 쓰는 CVAE 인코더: [CLS, 관측, 동작 H개] -> 트랜스포머 인코더 -> 잠재 변수 z 의 평균과 분산.
  - 정책: [z, 로봇 상태, 상품 위치, 목표] 네 토큰 -> 트랜스포머 인코더 -> 학습된 질의 H개로 트랜스포머 디코더 -> 동작 H개.
  - 손실: 동작의 L1 + KL_WEIGHT x KL(z). 추론 때는 z = 0.
관측 36칸의 순서: 관절 각도 9, 관절 속도 9, 상품 위치 3, 목표 7, 직전 동작 8.

실행 (Isaac Sim 없이 돈다):
  ~/isaaclab_ws/venv/bin/python -u act_train.py --data results/conveyor_act/expert_data.pt --out results/conveyor_act/act_v0.pt
"""
import argparse
import math
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

p = argparse.ArgumentParser()
p.add_argument("--data", required=True, nargs="+", help="전문가 데이터와 DAgger 데이터(여러 개 가능)")
p.add_argument("--out", required=True)
p.add_argument("--H", type=int, default=32, help="묶음 길이(스텝). 1스텝 = 20ms")
p.add_argument("--dim", type=int, default=256)
p.add_argument("--heads", type=int, default=4)
p.add_argument("--ff", type=int, default=1024)
p.add_argument("--enc_layers", type=int, default=4)
p.add_argument("--vae_layers", type=int, default=2, help="학습 때만 쓰는 CVAE 인코더의 층 수")
p.add_argument("--dec_layers", type=int, default=2)
p.add_argument("--z_dim", type=int, default=32)
p.add_argument("--kl_weight", type=float, default=10.0)
p.add_argument("--iters", type=int, default=12000, help="경사 스텝 수")
p.add_argument("--batch", type=int, default=1024, help="2048 은 8GB GPU 에서 메모리가 모자랐다")
p.add_argument("--lr", type=float, default=4e-4)
p.add_argument("--seed", type=int, default=0)
args = p.parse_args()
torch.manual_seed(args.seed)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
dev = "cuda"

ds = [torch.load(x) for x in args.data]
obs = torch.cat([d["obs"] for d in ds], 1).to(dev)
act = torch.cat([d["act"] for d in ds], 1).to(dev)
done = torch.cat([d["done"] for d in ds], 1).to(dev)
# only_idx[n] = -1 이면 모든 칸을 가르친다. 0 이상이면 그 칸만 가르친다(지연 조건에서 굴린 DAgger 데이터).
only_idx = torch.cat([d.get("only_idx", torch.full((d["obs"].shape[1],), -1, dtype=torch.long)) for d in ds]).to(dev)
T, N, D = obs.shape
A, H = act.shape[2], args.H
assert D == 36 and A == 8, "관측 36칸, 동작 8칸을 전제로 토큰을 나눈다"

# left[t, n] = t 스텝부터 그 에피소드가 끝날 때까지 남은 스텝 수. 묶음 목표 중 에피소드를 넘어가는 칸은 손실에서 뺀다.
left = torch.zeros(T, N, dtype=torch.long, device=dev)
nxt = torch.zeros(N, dtype=torch.long, device=dev)
for t in reversed(range(T)):
    nxt = torch.where(done[t], torch.ones_like(nxt), nxt + 1)
    left[t] = nxt

n_val = max(N // 20, 1)  # 검증은 환경 단위로 나눈다
_perm = torch.randperm(N, device=dev)
tr_envs, va_envs = _perm[n_val:], _perm[:n_val]
o_mean, o_std = obs[:, tr_envs].reshape(-1, D).mean(0), obs[:, tr_envs].reshape(-1, D).std(0).clamp_min(1e-3)
a_mean, a_std = act[:, tr_envs].reshape(-1, A).mean(0), act[:, tr_envs].reshape(-1, A).std(0).clamp_min(1e-3)
offs = torch.arange(H, device=dev)


def batch(t_idx, e_idx):
    """(관측, 목표 묶음, 에피소드 안인 칸, 모든 칸을 가르치는 마스크, 한 칸만 가르치는 마스크). 목표[j] = t+j 스텝의 전문가 동작."""
    tt = (t_idx.unsqueeze(1) + offs).clamp_max(T - 1)  # (B, H)
    tgt = act[tt, e_idx.unsqueeze(1)]  # (B, H, A)
    mask = (offs.unsqueeze(0) < left[t_idx, e_idx].unsqueeze(1)) & ((t_idx.unsqueeze(1) + offs) < T)
    oi = only_idx[e_idx].unsqueeze(1)
    return obs[t_idx, e_idx], tgt, mask, mask & (oi < 0), mask & (oi == offs.unsqueeze(0))


def layer(d):
    return nn.TransformerEncoderLayer(d, args.heads, args.ff, dropout=0.1, batch_first=True, norm_first=True)


class ACT(nn.Module):
    def __init__(self):
        super().__init__()
        d = args.dim
        self.H, self.A, self.z_dim = H, A, args.z_dim
        self.register_buffer("o_mean", o_mean.clone()); self.register_buffer("o_std", o_std.clone())
        self.register_buffer("a_mean", a_mean.clone()); self.register_buffer("a_std", a_std.clone())
        # 정책
        self.robot_in = nn.Linear(26, d)  # 관절 각도 9 + 관절 속도 9 + 직전 동작 8
        self.object_in = nn.Linear(3, d)
        self.goal_in = nn.Linear(7, d)
        self.z_in = nn.Linear(args.z_dim, d)
        self.mem_pos = nn.Parameter(torch.randn(1, 4, d) * 0.02)
        self.encoder = nn.TransformerEncoder(layer(d), args.enc_layers, enable_nested_tensor=False)
        self.query = nn.Parameter(torch.randn(1, H, d) * 0.02)
        dec = nn.TransformerDecoderLayer(d, args.heads, args.ff, dropout=0.1, batch_first=True, norm_first=True)
        self.decoder = nn.TransformerDecoder(dec, args.dec_layers)
        self.out_norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, A)
        # CVAE 인코더 (학습 때만)
        self.cls = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.vae_obs = nn.Linear(D, d)
        self.vae_act = nn.Linear(A, d)
        self.vae_pos = nn.Parameter(torch.randn(1, H + 2, d) * 0.02)
        self.vae = nn.TransformerEncoder(layer(d), args.vae_layers, enable_nested_tensor=False)
        self.vae_norm = nn.LayerNorm(d)
        self.vae_out = nn.Linear(d, 2 * args.z_dim)

    def posterior(self, on, an, valid):
        """on (B, D), an (B, H, A) 는 정규화한 값. valid (B, H) 가 거짓인 칸은 보지 않는다."""
        b = on.shape[0]
        x = torch.cat([self.cls.expand(b, -1, -1), self.vae_obs(on).unsqueeze(1), self.vae_act(an)], 1) + self.vae_pos
        pad = torch.cat([torch.zeros(b, 2, dtype=torch.bool, device=on.device), ~valid], 1)
        h = self.vae_norm(self.vae(x, src_key_padding_mask=pad)[:, 0])
        mu, logvar = self.vae_out(h).chunk(2, dim=-1)
        return mu, logvar

    def decode(self, on, z):
        robot = torch.cat([on[:, 0:18], on[:, 28:36]], 1)
        mem = torch.stack([self.z_in(z), self.robot_in(robot), self.object_in(on[:, 18:21]), self.goal_in(on[:, 21:28])], 1)
        mem = self.encoder(mem + self.mem_pos)
        q = self.decoder(self.query.expand(on.shape[0], -1, -1), mem)
        return self.head(self.out_norm(q))  # (B, H, A), 정규화한 동작

    def forward(self, o):
        on = (o - self.o_mean) / self.o_std
        z = torch.zeros(o.shape[0], self.z_dim, device=o.device, dtype=o.dtype)
        y = self.decode(on, z) * self.a_std + self.a_mean
        return y.reshape(-1, self.H * self.A)


model = ACT().to(dev)
n_par = sum(x.numel() for x in model.parameters())
opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.iters, pct_start=0.05)
n_tr = T * tr_envs.numel()


def loss_fn(t_idx, e_idx, sample=True):
    o, tgt, valid, m_all, m_one = batch(t_idx, e_idx)
    on, an = (o - o_mean) / o_std, (tgt - a_mean) / a_std
    with torch.autocast("cuda", dtype=torch.bfloat16):
        mu, logvar = model.posterior(on, an, valid)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar) if sample else torch.zeros_like(mu)
        pred = model.decode(on, z)
    err = (pred.float() - an).abs().mean(-1)  # (B, H)
    # 전문가 궤적(모든 칸)과 DAgger 궤적(한 칸)을 같은 비중으로 더한다
    l1 = (err * m_all).sum() / m_all.sum().clamp_min(1) + (err * m_one).sum() / m_one.sum().clamp_min(1)
    mu, logvar = mu.float(), logvar.float()
    kl = (-0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).sum(-1)).mean()
    return l1 + args.kl_weight * kl, l1, kl, err, m_all | m_one


def validate():
    """z = 0 (추론 때와 같다)으로 낸 묶음의 칸별 오차(정규화 L1)."""
    model.eval()
    with torch.no_grad():
        t_idx = torch.arange(T, device=dev).repeat_interleave(va_envs.numel())
        e_idx = va_envs.repeat(T)
        tot = torch.zeros(H, device=dev); cnt = torch.zeros(H, device=dev)
        for i in range(0, t_idx.numel(), 4096):
            _, _, _, err, mask = loss_fn(t_idx[i:i + 4096], e_idx[i:i + 4096], sample=False)
            tot += (err * mask).sum(0); cnt += mask.sum(0)
    model.train()
    return (tot / cnt.clamp_min(1)).cpu()


print(f"[train] data T={T} N={N} obs={D} act={A} H={H} train_samples={n_tr} iters={args.iters} batch={args.batch} params={n_par / 1e6:.2f}M", flush=True)
t0 = time.time()
for it in range(args.iters):
    idx = torch.randint(0, n_tr, (args.batch,), device=dev)
    loss, l1, kl, _, _ = loss_fn(idx // tr_envs.numel(), tr_envs[idx % tr_envs.numel()])
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    sched.step()
    if it % 1000 == 999 or it == args.iters - 1:
        v = validate()
        print(f"[train] iter {it + 1}/{args.iters} {time.time() - t0:.0f}s l1={l1.item():.4f} kl={kl.item():.4f} val(정규화 L1, z=0) "
              f"j=0:{v[0]:.4f} j=1~3:{v[1:4].mean():.4f} j=4~7:{v[4:8].mean():.4f} j=8~15:{v[8:16].mean():.4f} j=16~{H - 1}:{v[16:].mean():.4f}",
              flush=True)

# 내보내기: 추론 경로(z = 0)만 TorchScript 로. 묶음 크기가 달라도 같은 값을 내는지 확인한다.
model.eval().float()
ex = obs[:7, 0].clone()
with torch.no_grad():
    ts = torch.jit.trace(model, ex, check_trace=False)
    for b in (1, 5, 512):
        x = obs[:b, 1].clone() if b <= T else obs[:, :1].reshape(-1, D)[:b].clone()
        d = (ts(x) - model(x)).abs().max().item()
        assert d < 1e-3, f"내보낸 정책이 원본과 다르다 (묶음 {b}, 최대 차 {d})"
ts.save(args.out)
print(f"[train] saved {args.out} ({time.time() - t0:.0f}s)", flush=True)
