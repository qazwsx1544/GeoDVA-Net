                       
\
\
\
\
\
\
\
\
\
\
\
\
\
\
   

import os
import sys
import time
import argparse
import logging
import random
import json
import csv
import re

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.backends.cudnn as cudnn
from torch.utils.data import DataLoader
from torch.utils.data import WeightedRandomSampler
from tensorboardX import SummaryWriter

                                              
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from util import config as ucfg
from util import modelnet_transform as Tm
                                                          

MODEL_NAME = "GeoDVA-Net"


def get_logger():
    logger = logging.getLogger("modelnet40-train")
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        ch = logging.StreamHandler()
        ch.setFormatter(logging.Formatter("[%(asctime)s %(levelname)s] %(message)s"))
        logger.addHandler(ch)
    return logger


def _format_seconds(secs: float) -> str:
                               
    try:
        s = int(max(0, secs))
        h = s // 3600
        m = (s % 3600) // 60
        s = s % 60
        return f"{h:02d}:{m:02d}:{s:02d}"
    except Exception:
        return "--:--:--"


def parse_args():
    parser = argparse.ArgumentParser(description='GeoDVA-Net ModelNet40 分类训练脚本')
    parser.add_argument('--config', type=str, default='config/modelnet/modelnet40.yaml', help='YAML 配置文件路径')
    parser.add_argument('--resume', type=str, default=None, help='断点权重路径（.pth）')
    parser.add_argument('opts', nargs=argparse.REMAINDER, default=None, help='可选的 KEY VALUE 覆写')
    args = parser.parse_args()
    cfg = ucfg.load_cfg_from_cfg_file(args.config)
                                                       
    optional_defaults = {
        'ablation': 'base_npfp_gie_gcva',                                                                 
        'use_gie': True,                                  
        'enable_pct': True,                          
        'pct_attn_mode': 'gva',                   
        'save_light_epoch': True,                           
        'keep_last_n': 0,                                          
        'hard_list': '',                             
        'hard_repeat': 0,                          
        'best_name': 'model_best.pth',
        'best_name_macc': 'model_best_macc.pth',
        'save_macc_ckpt': False,
        'dump_per_class': False,
        'tb_per_class': False,
    }
    for k, v in optional_defaults.items():
        if k not in cfg:
            setattr(cfg, k, v)
    if args.resume:
        cfg.resume = args.resume
    if args.opts:
                                            
        flat_opts = []
        for tok in args.opts:
            if isinstance(tok, str) and ('=' in tok) and (not tok.strip().startswith('#')):
                k, v = tok.split('=', 1)
                flat_opts.extend([k, v])
            else:
                flat_opts.append(tok)
        if len(flat_opts) % 2 != 0:
            print('[错误] 命令行可选参数必须为 KEY VALUE 成对传入，检测到奇数个 token:')
            print('       opts =', flat_opts)
            print('       可能是断行造成，例如 "ablation\\n base_npfp"。请改为同一行：')
            print('       ... ablation base_npfp save_path exp/... save_light_epoch True keep_last_n 3')
            raise SystemExit(2)
        cfg = ucfg.merge_cfg_from_list(cfg, flat_opts)
    return cfg


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    cudnn.benchmark = False
    cudnn.deterministic = True


def _extract_sample_id_from_datapath(entry: tuple) -> str:
\
\
       
    path_txt = entry[1]
    base = os.path.basename(path_txt)
    sid, _ = os.path.splitext(base)
    return sid


def _maybe_build_hard_sampler(train_set, hard_list_path: str, hard_repeat: int = 3):
\
\
\
\
       
    if not hard_list_path:
        return None, 0, 0
    if not os.path.isfile(hard_list_path):
        print(f"[Warn] hard_list 不存在：{hard_list_path}，忽略过采样")
        return None, 0, 0
    with open(hard_list_path, 'r') as f:
        hard_ids = {x.strip() for x in f.read().splitlines() if x.strip()}
    if len(hard_ids) == 0:
        print(f"[Warn] hard_list 为空：{hard_list_path}，忽略过采样")
        return None, 0, 0

                         
    if not hasattr(train_set, 'datapath'):
        print('[Warn] 该数据集无 datapath 属性，无法基于 id 过采样，已忽略 hard_list')
        return None, 0, len(hard_ids)

    n = len(train_set)
    weights = []
    matched = 0
    for i in range(n):
        try:
            sid = _extract_sample_id_from_datapath(train_set.datapath[i])
        except Exception:
            sid = None
        if sid is not None and sid in hard_ids:
            weights.append(float(max(1, int(hard_repeat))))
            matched += 1
        else:
            weights.append(1.0)

    if matched == 0:
        print('[Warn] hard_list 未与训练集匹配到样本，忽略过采样（请确认 id 是否来自训练清单）')
        return None, 0, len(hard_ids)

    sampler = WeightedRandomSampler(weights=weights, num_samples=n, replacement=True)
    print(f"[Info] 启用困难样本过采样：匹配 {matched}/{len(hard_ids)}，repeat={int(hard_repeat)}")
    return sampler, matched, len(hard_ids)


def build_datasets(args):
                                 
    loader = str(getattr(args, 'loader', 'modelnat') or 'modelnat').lower()
    data_root = args.data_root
    num_point = int(args.num_point)
    use_normals = bool(getattr(args, 'normal_channel', True))
    num_category = int(args.classes)

    if loader == 'modelnet':
                                    
        from util.ModelNetDataLoader import ModelNetDataLoader

        class A:
                           
            def __init__(self, npts, use_normals, num_category):
                self.num_point = npts
                self.use_uniform_sample = False
                self.use_normals = use_normals
                self.num_category = num_category

        args_ds = A(num_point, use_normals, num_category)
                                                           
        train_set = ModelNetDataLoader(root=data_root, args=args_ds, split='train', process_data=False)
        test_set  = ModelNetDataLoader(root=data_root, args=args_ds, split='test',  process_data=False)
    else:
                                  
        from util.modelnat_dataset import ModelNetDataset
                                   
                                 
                                                            
                                   
                   
                                
                                     
                                       
        train_transform = Tm.Compose([
                                
                                                            
                                                  
                                     
                                         
                                                    
        ])
        train_set = ModelNetDataset(root=data_root, npoints=num_point, split='train', normalize=True,
                                    normal_channel=use_normals, modelnet10=False, transform=train_transform)
        test_set  = ModelNetDataset(root=data_root, npoints=num_point, split='test',  normalize=True,
                                    normal_channel=use_normals, modelnet10=False, transform=None)

                 
    hard_list_path = getattr(args, 'hard_list', None)
    hard_repeat = int(getattr(args, 'hard_repeat', 3))
    sampler, _, _ = _maybe_build_hard_sampler(train_set, hard_list_path, hard_repeat)

    train_loader = DataLoader(train_set,
                              batch_size=int(args.train_batch_size),
                              shuffle=(sampler is None),
                              sampler=sampler,
                              num_workers=int(args.train_workers),
                              drop_last=False,
                              pin_memory=True)
    test_loader = DataLoader(test_set,
                             batch_size=int(args.train_batch_size_val),
                             shuffle=False,
                             num_workers=int(args.test_workers or args.train_workers),
                             drop_last=False,
                             pin_memory=True)
    return train_loader, test_loader


def build_model(args):
\
\
\
\
\
\
\
\
       
    from model.GEOdva.geodvanet import GeoDVANet
    model = GeoDVANet(
        num_classes=int(args.classes),
        nsample=32,
        head_dropout_p=float(getattr(args, 'dropout', 0.5)),
        use_gie=bool(getattr(args, 'use_gie', True))
    )

                    
    ablation_raw = str(getattr(args, 'ablation', '') or '').lower()
    ablation_alias = {
        'base_npfp': 'base_ife',
        'base_npfp_gie': 'base_ife_gie',
        'base_npfp_gie_gcva': 'base_ife_gie_gcva',
    }
    ablation = ablation_alias.get(ablation_raw, ablation_raw)
    use_gie = getattr(args, 'use_gie', None)
    enable_pct = getattr(args, 'enable_pct', None)
    pct_attn_mode = getattr(args, 'pct_attn_mode', None)

    if ablation:
        if ablation not in ('base_ife', 'base_ife_gie', 'base_ife_gie_gcva'):
            print(f"[Warn] 未知 ablation={ablation}，将忽略 ablation 预设")
        else:
            if ablation == 'base_ife':
                use_gie = False; enable_pct = False; pct_attn_mode = 'gva'        
            elif ablation == 'base_ife_gie':
                use_gie = True;  enable_pct = False; pct_attn_mode = 'gva'
            else:                     
                use_gie = True;  enable_pct = True;  pct_attn_mode = 'gva'
            if ablation_raw in ablation_alias:
                setattr(args, 'ablation', ablation_raw)
    else:
                                                    
        if ablation_raw in ablation_alias:
            setattr(args, 'ablation', ablation_raw)

           
    if use_gie is not None and hasattr(model, 'use_gie'):
        model.use_gie = bool(use_gie)

    def _apply(m):
        for name in ('stage1', 'stage2', 'stage3', 'stage4'):
            if not hasattr(m, name):
                continue
            st = getattr(m, name)
            try:
                if enable_pct is not None and hasattr(st, 'enable_pct'):
                    st.enable_pct = bool(enable_pct)
            except Exception:
                pass
            try:
                if pct_attn_mode is not None and hasattr(st, 'pct') and hasattr(st.pct, 'mspt'):
                    mode = str(pct_attn_mode).lower()
                    assert mode in ('va', 'gva')
                    st.pct.mspt.attn_mode = mode
            except Exception:
                pass
    _apply(model)

    return model


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device, num_classes: int):
\
\
\
\
\
\
       
    model.eval()
    total, correct = 0, 0
    num_classes = int(num_classes)
    cls_total = np.zeros(num_classes, dtype=np.int64)
    cls_correct = np.zeros(num_classes, dtype=np.int64)

    for batch in loader:
        if isinstance(batch, (list, tuple)) and len(batch) >= 2:
            pts, label = batch[0], batch[1]
        else:
            pts, label = batch
        pts = torch.as_tensor(pts, dtype=torch.float32, device=device)
        label = torch.as_tensor(label, dtype=torch.long, device=device)

        logits = model(pts)
        if label.dim() != 1:
            label = label.view(-1)
        pred = logits.argmax(dim=1)

        correct += (pred == label).sum().item()
        total += label.numel()

              
        l_np = label.detach().cpu().numpy().astype(np.int64)
        p_np = pred.detach().cpu().numpy().astype(np.int64)
        for c in np.unique(l_np):
            if c < 0 or c >= num_classes:
                continue
            mask = (l_np == c)
            cls_total[c] += int(mask.sum())
            cls_correct[c] += int((p_np[mask] == c).sum())

    all_acc = correct / max(total, 1)
    acc_per_cls = np.zeros(num_classes, dtype=np.float32)
    valid = cls_total > 0
    acc_per_cls[valid] = (cls_correct[valid] / np.maximum(cls_total[valid], 1)).astype(np.float32)
    macc = float(acc_per_cls[valid].mean()) if valid.any() else 0.0
    return all_acc, macc, acc_per_cls


def maybe_dump_per_class_csv(save_dir: str, epoch: int, all_acc: float, macc: float, acc_per_cls: np.ndarray,
                             enable: bool, num_classes: int):
\
\
       
    if not enable:
        return
    os.makedirs(save_dir, exist_ok=True)
    csv_path = os.path.join(save_dir, 'metrics.csv')
    file_exists = os.path.exists(csv_path)
    header = ['epoch', 'test_all_acc', 'test_macc'] + [f'class_{i}' for i in range(num_classes)]
    row = [int(epoch), float(all_acc), float(macc)] + [float(x) for x in acc_per_cls.tolist()]
    with open(csv_path, 'a', newline='') as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(header)
        writer.writerow(row)


def _atomic_torch_save(obj: dict, path: str, logger: logging.Logger = None):
                                        
    tmp = path + '.tmp'
    try:
        torch.save(obj, tmp)
        os.replace(tmp, path)
    except Exception as e:
        try:
            if os.path.exists(tmp):
                os.remove(tmp)
        except Exception:
            pass
        if logger:
            logger.error(f'保存失败: {path}, error={e}')
        raise


def _list_existing_epoch_checkpoints(save_dir: str):
                                                    
    if not save_dir or not os.path.isdir(save_dir):
        return []
    pattern = re.compile(r"^train_epoch_(\d+)\.pth$")
    epoch_paths = []
    for name in os.listdir(save_dir):
        match = pattern.match(name)
        if not match:
            continue
        epoch_paths.append((int(match.group(1)), os.path.join(save_dir, name)))
    epoch_paths.sort(key=lambda item: (item[0], item[1]))
    return [path for _, path in epoch_paths]


def _prune_old_checkpoints(recent_ckpts, keep_last_n: int, logger: logging.Logger = None):
                                             
    if int(keep_last_n) <= 0:
        return
    while len(recent_ckpts) > int(keep_last_n):
        old = recent_ckpts.pop(0)
        try:
            if os.path.exists(old):
                os.remove(old)
                if logger:
                    logger.info(f"已清理旧 ckpt: {old}")
        except Exception as e:
            if logger:
                logger.warning(f"删除旧 ckpt 失败: {old}, err={e}")


def main():
    args = parse_args()
    logger = get_logger()

                             
    setattr(args, 'model_name', MODEL_NAME)
    base_save_path = os.path.normpath(getattr(args, 'save_path', 'exp/modelnet'))
    if os.path.basename(base_save_path) != MODEL_NAME:
        args.save_path = os.path.join(base_save_path, MODEL_NAME)
    else:
        args.save_path = base_save_path

             
    os.environ["CUDA_VISIBLE_DEVICES"] = ','.join(str(x) for x in args.train_gpu)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if args.manual_seed is not None:
        seed_everything(int(args.manual_seed))

             
    os.makedirs(args.save_path, exist_ok=True)
    writer = SummaryWriter(args.save_path)
    logger.info(str(args))

             
    train_loader, test_loader = build_datasets(args)

                
    model = build_model(args).to(device)
                                   
    try:
        def _peek(m):
            info = {}
            for name in ('stage1', 'stage2', 'stage3', 'stage4'):
                if hasattr(m, name):
                    st = getattr(m, name)
                    tripe = getattr(getattr(st, 'ife', object()), 'use_tripe', None)
                    amode = getattr(getattr(getattr(st, 'pct', object()), 'mspt', object()), 'attn_mode', None)
                    epct  = getattr(st, 'enable_pct', None)
                    info[name] = dict(ife_use_tripe=tripe, enable_pct=epct, pct_attn_mode=amode)
            return info
        logger.info(f"Ablation settings: use_gie={getattr(model, 'use_gie', None)}, {_peek(model)}")
    except Exception:
        pass
    if len(args.train_gpu) > 1:
        model = nn.DataParallel(model)

    base_lr = float(getattr(args, 'base_lr', 1e-3))
    weight_decay = float(getattr(args, 'weight_decay', 1e-4))
    optimizer = optim.AdamW(model.parameters(), lr=base_lr, weight_decay=weight_decay, betas=(0.9, 0.999))
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=int(args.epochs), eta_min=1e-6)
    ls = float(getattr(args, 'label_smoothing', 0.0) or 0.0)
    try:
        criterion = nn.CrossEntropyLoss(label_smoothing=ls).to(device)
    except TypeError:
                                                    
        criterion = nn.CrossEntropyLoss().to(device)

                                      
    best_acc = {'acc': float('-inf'), 'macc_at_acc': None, 'epoch': -1}
    best_macc = {'macc': float('-inf'), 'acc_at_macc': None, 'epoch': -1}
    best_path_acc = os.path.join(args.save_path, getattr(args, 'best_name', 'model_best.pth'))
    best_path_macc = os.path.join(args.save_path, getattr(args, 'best_name_macc', 'model_best_macc.pth'))
    best_json_acc = os.path.join(args.save_path, 'best_allacc.json')
    best_json_macc = os.path.join(args.save_path, 'best_macc.json')

          
    resume_path = getattr(args, 'resume', None)
    start_epoch = 0
    if resume_path:
        try:
            ckpt = torch.load(resume_path, map_location=device)
            state = ckpt.get('state_dict', ckpt)
            _ = model.load_state_dict(state, strict=False)
            if 'optimizer' in ckpt:
                try: optimizer.load_state_dict(ckpt['optimizer'])
                except Exception: logger.warning('加载 optimizer 状态失败，使用新优化器')
            if 'scheduler' in ckpt:
                try: scheduler.load_state_dict(ckpt['scheduler'])
                except Exception: logger.warning('加载 scheduler 状态失败，使用新调度器')
            start_epoch = int(ckpt.get('epoch', 0))
            logger.info(f"已从 {resume_path} 恢复，起始 epoch={start_epoch}")
        except Exception as e:
            logger.error(f"加载断点失败: {resume_path}, error={e}")

        
    global_step = 0
                              
    save_light_epoch = bool(getattr(args, 'save_light_epoch', True))
    keep_last_n = int(getattr(args, 'keep_last_n', 0))
    recent_ckpts = _list_existing_epoch_checkpoints(args.save_path)
    epoch_durations = []
    for epoch in range(int(start_epoch), int(args.epochs)):
        model.train()
        running_loss = 0.0
        running_acc = 0.0
        count = 0
        t0 = time.time()

        for it, batch in enumerate(train_loader):
            if isinstance(batch, (list, tuple)) and len(batch) >= 2:
                pts, label = batch[0], batch[1]
            else:
                pts, label = batch

            pts = torch.as_tensor(pts, dtype=torch.float32, device=device)
            label = torch.as_tensor(label, dtype=torch.long, device=device)

            logits = model(pts)
                              
            if label.dim() != 1:
                label = label.view(-1)
            loss = criterion(logits, label)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            with torch.no_grad():
                pred = logits.argmax(dim=1)
                acc = (pred == label).float().mean().item()

            running_loss += float(loss.item()) * label.size(0)
            running_acc += acc * label.size(0)
            count += label.size(0)

            global_step += 1
            if (it + 1) % int(getattr(args, 'print_freq', 10)) == 0:
                elapsed = time.time() - t0
                it_done = it + 1
                it_total = len(train_loader)
                avg_it = elapsed / max(it_done, 1)
                eta_iter = avg_it * max(it_total - it_done, 0)
                                                          
                remain_iters_total = (it_total - it_done) + (int(args.epochs) - (epoch + 1)) * it_total
                eta_total = avg_it * max(remain_iters_total, 0)
                logger.info(
                    f"Epoch [{epoch+1}/{int(args.epochs)}] Iter [{it+1}/{it_total}] "
                    f"Loss {loss.item():.4f} Acc {acc:.4f} "
                    f"ETA(epoch) {_format_seconds(eta_iter)} | ETA(total) {_format_seconds(eta_total)}"
                )
                writer.add_scalar('train/loss_iter', loss.item(), global_step)
                writer.add_scalar('train/acc_iter', acc, global_step)

                    
        train_loss = running_loss / max(count, 1)
        train_acc = running_acc / max(count, 1)
        scheduler.step()

               
        test_acc, test_macc, acc_per_cls = evaluate(model, test_loader, device, int(args.classes))
        t1 = time.time()
        epoch_sec = t1 - t0
        epoch_durations.append(epoch_sec)
        avg_epoch = float(np.mean(epoch_durations)) if epoch_durations else epoch_sec
        remain_epochs = max(0, int(args.epochs) - (epoch + 1))
        eta_overall = avg_epoch * remain_epochs
        logger.info(
            f"Epoch [{epoch+1}/{int(args.epochs)}] "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
            f"test_all_acc={test_acc:.4f} test_macc={test_macc:.4f} "
            f"time={epoch_sec:.1f}s remain={_format_seconds(eta_overall)}"
        )

        writer.add_scalar('train/loss_epoch', train_loss, epoch + 1)
        writer.add_scalar('train/acc_epoch', train_acc, epoch + 1)
        writer.add_scalar('test/acc_epoch', test_acc, epoch + 1)
        writer.add_scalar('test/macc_epoch', test_macc, epoch + 1)
                                 
        tb_per_class = bool(getattr(args, 'tb_per_class', False) or os.environ.get('TB_PER_CLASS') == '1')
        if tb_per_class:
                                          
            acc_dict = {f'{i:02d}': float(v) for i, v in enumerate(acc_per_cls.tolist())}
            writer.add_scalars('test/acc_per_class', acc_dict, epoch + 1)
                                   
        dump_flag = bool(getattr(args, 'dump_per_class', False) or os.environ.get('DUMP_PER_CLASS') == '1')
        maybe_dump_per_class_csv(save_dir=args.save_path, epoch=epoch + 1, all_acc=test_acc, macc=test_macc,
                                 acc_per_cls=acc_per_cls, enable=dump_flag, num_classes=int(args.classes))

                                       
        if (epoch + 1) % int(getattr(args, 'save_freq', 1)) == 0:
            path = os.path.join(args.save_path, f'train_epoch_{epoch+1}.pth')
            state = {'epoch': epoch + 1,
                     'state_dict': (model.module if hasattr(model, 'module') else model).state_dict()}
            if save_light_epoch:
                _atomic_torch_save(state, path, logger)
            else:
                state.update({'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict()})
                _atomic_torch_save(state, path, logger)

                                          
            recent_ckpts.append(path)
            _prune_old_checkpoints(recent_ckpts, keep_last_n, logger)
            if bool(getattr(args, 'save_macc_ckpt', False) or os.environ.get('SAVE_MACC_CKPT') == '1'):
                path_macc = os.path.join(args.save_path, f'train_epoch_{epoch+1}_macc{test_macc:.4f}.pth')
                state_m = {'epoch': epoch + 1,
                           'state_dict': (model.module if hasattr(model, 'module') else model).state_dict()}
                if not save_light_epoch:
                    state_m.update({'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict()})
                _atomic_torch_save(state_m, path_macc, logger)

              
                             
        if test_acc > best_acc['acc'] + 1e-12:
            best_acc.update({'acc': float(test_acc), 'macc_at_acc': float(test_macc), 'epoch': int(epoch + 1)})
            _atomic_torch_save({'epoch': epoch + 1,
                                'state_dict': (model.module if hasattr(model, 'module') else model).state_dict(),
                                'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict()},
                               best_path_acc, logger)
            with open(best_json_acc, 'w') as f:
                json.dump(best_acc, f, indent=2)
            logger.info(f"** New BEST (all_acc): {test_acc:.4f} (mAcc {test_macc:.4f}) at epoch {epoch+1}. Saved: {best_path_acc}")

                      
        if test_macc > best_macc['macc'] + 1e-12:
            best_macc.update({'macc': float(test_macc), 'acc_at_macc': float(test_acc), 'epoch': int(epoch + 1)})
            _atomic_torch_save({'epoch': epoch + 1,
                                'state_dict': (model.module if hasattr(model, 'module') else model).state_dict(),
                                'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict()},
                               best_path_macc, logger)
            with open(best_json_macc, 'w') as f:
                json.dump(best_macc, f, indent=2)
            logger.info(f"** New BEST (mAcc): {test_macc:.4f} (all_acc {test_acc:.4f}) at epoch {epoch+1}. Saved: {best_path_macc}")

    writer.close()


if __name__ == '__main__':
    main()
