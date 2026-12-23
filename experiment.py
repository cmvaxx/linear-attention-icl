"""Single-head linear attention on noiseless regression. CPU only."""
from pathlib import Path
import csv
import torch as t

OUT = Path(__file__).resolve().parent / 'results'
D = N = 10
STEPS = 5000
B = 256
t.set_num_threads(1)


def tasks(size, dtype=t.float32):
    x = t.rand(size, N+1, D, dtype=dtype)*2-1
    w = t.randn(size, D, 1, dtype=dtype)
    y = (x @ w).squeeze(-1)
    return x[:, :-1], y[:, :-1], x[:, -1], y[:, -1]


def attention(x, y, a, m):
    # Last row of PV and first d columns of K^T Q suffice for the query.
    e = t.cat([x, y.unsqueeze(-1)], -1)
    return ((e @ a).unsqueeze(1) @ (e @ m)).squeeze(1)/N


def dot(u, v):
    return (u*v).sum(-1)


def direction(x, y):
    return (x*y.unsqueeze(-1)).mean(1)


def compare(batch, eta, a, m):
    x, y, q, target = batch
    u = attention(x, y, a, m)
    v = eta*direction(x, y)
    p, g = dot(u, q), dot(v, q)
    return [z.mean().item() for z in ((p-target)**2, (g-target)**2,
            t.nn.functional.cosine_similarity(u, v), (p-g).abs(), (u-v).norm(dim=1))]


def train(seed, eta):
    t.manual_seed(100+seed)
    val = tasks(10000)
    t.manual_seed(seed)
    a, m = [(t.randn(*shape)*.1).requires_grad_() for shape in [(D+1,), (D+1,D)]]
    opt = t.optim.Adam([a, m], lr=.01)
    schedule = t.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS, eta_min=.0001)
    for step in range(STEPS+1):
        if step % 250 == 0:
            with t.no_grad():
                yield [seed, step, eta, *compare(val, eta, a, m)]
        if step == STEPS:
            break
        x, y, q, target = tasks(B)
        loss = (dot(attention(x, y, a, m), q)-target).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        schedule.step()
    t.save(dict(a=a.detach(), m=m.detach()), OUT/f'model{seed}.pt')


def stress(seed, eta):
    t.manual_seed(200+seed)
    batch = tasks(10000, t.float64)
    params = t.load(OUT/f'model{seed}.pt', weights_only=True)
    a, m = params['a'].double(), params['m'].double()
    for scale in [.5, .75, 1., 1.25, 1.5, 2.]:
        x, y, q, target = [z*scale for z in batch]
        S = x.transpose(1,2) @ x/N
        tr = S.diagonal(dim1=1,dim2=2).sum(1)
        gain = tr/S.square().sum((1,2)).clamp_min(1e-12)
        base = dot(direction(x,y), q)
        fitted = dot(attention(x,y,a,m), q)
        preds = [eta*base, fitted, eta*D/(3*tr)*base, gain*base, fitted*gain/eta]
        errors = [(p-target).square() for p in preds]
        yield [seed, scale, target.square().mean().item(), *[e.mean().item() for e in errors],
               (errors[4]<errors[1]).double().mean().item()]


def write(name, columns, rows):
    with (OUT/name).open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(columns.split())
        writer.writerows(rows)


def run():
    OUT.mkdir(exist_ok=True)
    t.manual_seed(42)
    x,y,q,target = tasks(10000, t.float64)
    b = dot(direction(x,y), q)
    eta = (b@target/(b@b)).item()
    eye = t.eye(D+1, dtype=t.float64)
    pred = dot(attention(x,y,eta*eye[:,-1],eye[:,:D]),q)
    w = t.zeros_like(q, requires_grad=True)
    loss = ((x@w.unsqueeze(-1)).squeeze(-1)-y).square().mean(1).sum()/2
    gd = -eta*t.autograd.grad(loss,w)[0]
    gap = (pred-dot(gd,q)).abs().max().item()
    assert gap < 1e-12
    print('eta, max gap', eta, gap, flush=True)
    write('check.csv','eta max_gap',[[eta,gap]])
    write('training.csv','seed step eta lsa gd cosine pred_gap weight_gap',
          (row for seed in range(5) for row in train(seed, eta)))
    write('scale.csv','seed scale zero gd lsa energy trace calibrated win',
          (row for seed in range(5) for row in stress(seed, eta)))


if __name__ == '__main__':
    run()
