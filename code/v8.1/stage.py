from pathlib import Path
import time, math, json, hashlib, io, zipfile, shutil
import torch
from data8 import TrainSet, minibatch, motion, digest
import net8
from eval8 import validate, order

def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))

def load(p):
    return torch.load(p, map_location='cpu', weights_only=True)

def save(p, x):
    p = Path(p)
    tmp = p.with_suffix('.pt.partial')
    torch.save(x, tmp)
    tmp.replace(p)

def dump(p, x):
    p = Path(p)
    tmp = p.with_suffix('.json.partial')
    tmp.write_text(json.dumps(x, ensure_ascii=False, allow_nan=False, indent=2), encoding='utf-8')
    tmp.replace(p)

def archive(p, files):
    p = Path(p)
    tmp = p.with_suffix('.zip.partial')
    with zipfile.ZipFile(tmp, 'w', zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        for n, f in files.items():
            z.write(f, n)
    with zipfile.ZipFile(tmp) as z:
        if z.testzip():
            raise IOError('ZIP 校验失败')
    tmp.replace(p)

def backup(p, remote):
    remote = Path(remote)
    remote.parent.mkdir(exist_ok=True, parents=True)
    tmp = remote.with_suffix(remote.suffix + '.partial')
    shutil.copyfile(p, tmp)
    if digest(tmp) != digest(p):
        raise IOError('持久化校验失败 ' + str(remote))
    tmp.replace(remote)

def source_record(path, n, sha):
    path = Path(path)
    if path.is_dir():
        p = path / n
        if digest(p) != sha:
            raise ValueError('权重不匹配 ' + n)
        return load(p)
    if path.suffix == '.pt' and n == 'routes.pt':
        if digest(path) != sha:
            raise ValueError('基线权重不匹配')
        return load(path)
    with zipfile.ZipFile(path) as z:
        if n not in z.NameToInfo or z.getinfo(n).file_size > 320 * 2 ** 20:
            raise ValueError('选错模型文件 ' + n)
        raw = z.read(n)
    if hashlib.sha256(raw).hexdigest() != sha:
        raise ValueError('权重不匹配 ' + n)
    return load(io.BytesIO(raw))

def asnet(r, device):
    return net8.restore(r, device).to(memory_format=torch.channels_last)

def lane(g, tag, init, rows, real, val, probe, refs, dev, cfg, seed, out, limit, remote):
    folder = out / g / tag
    folder.mkdir(exist_ok=True, parents=True)
    ck = folder / 'latest.pt'
    dest = remote / g / tag / 'latest.pt' if remote else None
    if dest and dest.is_file() and not ck.is_file():
        backup(dest, ck)
    state = load(ck) if ck.exists() else None
    if state and state['uid'] != out.name:
        raise ValueError('断点批次不一致')
    if state:
        dump(folder / 'history.json', state['history'])
        if state['step'] >= limit or state['stop']:
            print('已完成', g, tag, state['step'], flush=True)
            return state['best']
    torch.manual_seed(seed)
    net = asnet(init, dev)
    ema = asnet(net.record(), dev).eval().requires_grad_(False)
    slow = list(net.core.parameters()) + list(net.aux.parameters())
    ids = set(map(id, slow))
    fast = [p for p in net.parameters() if id(p) not in ids]
    opt = torch.optim.AdamW([dict(params=fast), dict(params=slow)], weight_decay=1e-4, fused=dev.type == 'cuda')
    step = 0
    history = []
    best = None
    winner = None
    if state:
        net.load_state_dict(state['current'])
        opt.load_state_dict(state['opt'])
        ema.load_state_dict(state['ema'])
        step, history, best, winner = [state[k] for k in ('step', 'history', 'best', 'winner')]
        del state
    train = TrainSet(rows, dev)
    use_amp = dev.type == 'cuda' and torch.cuda.is_bf16_supported()
    cap = cfg['max_steps']
    interval = cfg['interval']
    batch = cfg['batch']
    print('开始', g, tag, step, '->', limit, 'batch', batch, flush=True)
    while step < limit:
        net.train()
        gen = torch.Generator(device=dev).manual_seed(seed + step * 71)
        seq = motion(cfg['geometry'], seed + step * 17 + 1, g.endswith('item'), dev, real)
        cost = torch.zeros((), device=dev)
        start = time.monotonic()
        span = min(interval, limit - step)
        for batch_ids in train.plan(span, batch, gen):
            progress = step / cap
            scale = min(1., (step + 1) / min(512, max(1.0, cap * .1))) * (.08 + .92 * (1 + math.cos(math.pi * progress)) * .5)
            for pg, rate in zip(opt.param_groups, cfg['rates']):
                pg['lr'] = rate * scale
            x, prior, y, n, k = minibatch(train, batch_ids, seq, gen)
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=use_amp):
                pred = net(x, prior)
            loss = net8.loss(pred, x, y, n, k, progress)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
            opt.step()
            with torch.no_grad():
                beta = min(cfg['ema'], (step + 1) / (step + 10))
                torch._foreach_lerp_(list(ema.parameters()), list(net.parameters()), 1. - beta)
            step += 1
            cost += loss.detach()
        del seq, pred, loss
        avg = float(cost / span)
        if not math.isfinite(avg) or avg < 0:
            raise FloatingPointError(f'训练损失异常 ({avg})，已保留上一个断点')
        results = validate(ema, val, probe, refs)
        row = min(results.values(), key=order)
        if not best or order(row) < order(best):
            best = dict(**row, step=int(step), tag=tag)
            winner = ema.record()
            winner['model'] = {k: v.clone() for k, v in winner['model'].items()}
        history.append(dict(step=int(step), loss=avg, eval=results))
        stop = bool(step >= cfg['min_long'] and step - best['step'] >= interval * cfg['patience'])
        save(ck, dict(uid=out.name, step=int(step), current=net.state_dict(), opt=opt.state_dict(), ema=ema.state_dict(),
                      history=history, best=best, winner=winner, stop=stop))
        dump(folder / 'history.json', history)
        if dest and (step % (interval * 4) == 0 or step == limit or stop):
            backup(ck, dest)
        print('%s %-8s %5d/%d  loss %.4f  MAE %.3f  排布 %.3f  最佳 %d  未过项 %d  %.1fs/段' % (
            g, tag, step, limit, avg, row['values']['mae'], row['values']['placement'],
            best['step'], len(best['reject']), time.monotonic() - start), flush=True)
        if stop:
            print('验证停滞，提前结束并保留最佳权重', flush=True)
            break
    return best
