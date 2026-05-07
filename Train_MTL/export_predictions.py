import os
import json
import argparse
import torch
import csv

from src.dataset_raw import AccidentRawDataset
from torch.utils.data import DataLoader

def load_cause_lookup_from_xls(xls_path):
    try:
        import pandas as pd
    except Exception:
        return {}
    xls = pd.ExcelFile(xls_path)
    best_df = None
    for sh in xls.sheet_names:
        df = pd.read_excel(xls, sheet_name=sh)
        cols = [str(c).strip() for c in df.columns]
        df.columns = cols
        if set(["Code"]).issubset(set(cols)) and ("Category" in cols or "Title" in cols):
            best_df = df
            break
    if best_df is None:
        return {}
    lookup = {}
    for _, row in best_df.iterrows():
        code = row.get("Code")
        if pd.isna(code):
            continue
        try:
            key = str(code).strip()
        except Exception:
            continue
        title = row.get("Title", "")
        cat = row.get("Category", "")
        txt = ""
        if not pd.isna(title) and str(title).strip():
            txt = str(title).strip()
        if not pd.isna(cat) and str(cat).strip():
            if txt:
                txt = f"{txt} - {str(cat).strip()}"
            else:
                txt = str(cat).strip()
        if not txt:
            txt = key
        lookup[key] = txt
    return lookup

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', default='checkpoints/raw_cause.pt')
    parser.add_argument('--metadata', default='Data/processed/metadata.json')
    parser.add_argument('--task', choices=['cause','severity','both'], default='cause', help='Which head to export')
    parser.add_argument('--data', default='val', choices=['train','val','test'])
    parser.add_argument('--data_dir', default='Data/processed')
    parser.add_argument('--out', default='results/val_cause_preds_mapped.csv')
    parser.add_argument('--cause_xls', default='Data/Train_Accident_Cause_Codes.xls')
    parser.add_argument('--device', default=None)
    args = parser.parse_args()

    device = torch.device(args.device if args.device else ('cuda' if torch.cuda.is_available() else 'cpu'))

    with open(args.metadata, encoding='utf-8') as f:
        meta = json.load(f)

    # load checkpoint first to infer num_causes
    ck = torch.load(args.checkpoint, map_location=device)
    num_causes = meta.get('num_causes')
    # infer cause count if available
    try:
        state = ck.get('model', ck)
        if isinstance(state, dict) and 'head_cause.3.weight' in state:
            ck_num = state['head_cause.3.weight'].shape[0]
            if num_causes != ck_num:
                print(f"[WARN] metadata num_causes={num_causes} differs from checkpoint head size={ck_num}. Using checkpoint value.")
                num_causes = int(ck_num)
    except Exception:
        pass

    # construct appropriate model
    extra = ck.get('extra') or {}
    emb_dim = int(extra.get('emb_dim', 128))
    n_heads = int(extra.get('n_heads', 4))
    n_layers = int(extra.get('n_layers', 2))

    if args.task == 'cause':
        model_type = extra.get('model_type', 'CauseModel')
        if model_type == 'CauseModelAblation':
            from src.model_single_ablation import CauseModelAblation, SingleTaskAblationConfig
            cfg = SingleTaskAblationConfig.from_dict(extra.get('ablation') or {})
            model = CauseModelAblation(
                num_features=meta['num_features'],
                emb_dim=emb_dim,
                n_heads=n_heads,
                num_causes=num_causes,
                cfg=cfg,
            )
        else:
            from src.model_single import CauseModel
            model = CauseModel(
                num_features=meta['num_features'],
                emb_dim=emb_dim,
                n_heads=n_heads,
                n_layers=n_layers,
                num_causes=num_causes,
            )
    elif args.task == 'severity':
        model_type = extra.get('model_type', 'SeverityModel')
        if model_type == 'SeverityModelAblation':
            from src.model_single_ablation import SeverityModelAblation, SingleTaskAblationConfig
            cfg = SingleTaskAblationConfig.from_dict(extra.get('ablation') or {})
            model = SeverityModelAblation(
                num_features=meta['num_features'],
                emb_dim=emb_dim,
                n_heads=n_heads,
                num_severity=meta['num_severity'],
                cfg=cfg,
            )
        else:
            from src.model_single import SeverityModel
            model = SeverityModel(
                num_features=meta['num_features'],
                emb_dim=emb_dim,
                n_heads=n_heads,
                n_layers=n_layers,
                num_severity=meta['num_severity'],
            )
    else:
        from src.raw_mtl_factory import build_accident_raw_mtl
        model, num_causes = build_accident_raw_mtl(meta, ck, num_causes=num_causes)

    state = ck.get('model', ck)
    if args.task == 'cause':
        if isinstance(state, dict) and any(k.startswith('head_cause') for k in state):
            adapted = {}
            for k, v in state.items():
                if k.startswith('head_cause'):
                    adapted['head' + k[len('head_cause'):]] = v
                elif k.startswith('head_severity'):
                    continue
                else:
                    adapted[k] = v
            state = adapted
    elif args.task == 'severity':
        if isinstance(state, dict) and any(k.startswith('head_severity') for k in state):
            adapted = {}
            for k, v in state.items():
                if k.startswith('head_severity'):
                    adapted['head' + k[len('head_severity'):]] = v
                elif k.startswith('head_cause'):
                    continue
                else:
                    adapted[k] = v
            state = adapted

    model.load_state_dict(state)
    model.to(device)
    model.eval()

    cause2id = meta.get('cause2id', {})
    id2code = {int(v): k for k, v in cause2id.items()}

    # optional excel lookup
    ca_lookup = {}
    try:
        ca_lookup = load_cause_lookup_from_xls(args.cause_xls)
    except Exception:
        ca_lookup = {}

    ds = AccidentRawDataset(args.data, args.data_dir)
    loader = DataLoader(ds, batch_size=64, shuffle=False)

    rows = []
    with torch.no_grad():
        for i, (x, y_c, y_s) in enumerate(loader):
            x = x.to(device)
            if args.task == 'cause':
                logits = model(x)
                probs = torch.softmax(logits, dim=1).cpu()
                preds = probs.argmax(1).tolist()
                for j in range(x.size(0)):
                    pred = int(preds[j])
                    true = int(y_c[j].item())
                    pred_code = id2code.get(pred, str(pred))
                    true_code = id2code.get(true, str(true))
                    pred_text = ca_lookup.get(pred_code, '')
                    true_text = ca_lookup.get(true_code, '')
                    rows.append({
                        'index': len(rows),
                        'true_id': true,
                        'pred_id': pred,
                        'true_code': true_code,
                        'pred_code': pred_code,
                        'true_text': true_text,
                        'pred_text': pred_text,
                    })
            elif args.task == 'severity':
                logits = model(x)
                probs = torch.softmax(logits, dim=1).cpu()
                preds = probs.argmax(1).tolist()
                for j in range(x.size(0)):
                    pred = int(preds[j])
                    true = int(y_s[j].item())
                    # severity codes not mapped by cause lookup, keep numeric
                    rows.append({
                        'index': len(rows),
                        'true_id': true,
                        'pred_id': pred,
                        'true_code': str(true),
                        'pred_code': str(pred),
                        'true_text': '',
                        'pred_text': '',
                    })
            else:
                logits_c, _ = model(x)
                probs = torch.softmax(logits_c, dim=1).cpu()
                preds = probs.argmax(1).tolist()
                for j in range(x.size(0)):
                    pred = int(preds[j])
                    true = int(y_c[j].item())
                    pred_code = id2code.get(pred, str(pred))
                    true_code = id2code.get(true, str(true))
                    pred_text = ca_lookup.get(pred_code, '')
                    true_text = ca_lookup.get(true_code, '')
                    rows.append({
                        'index': len(rows),
                        'true_id': true,
                        'pred_id': pred,
                        'true_code': true_code,
                        'pred_code': pred_code,
                        'true_text': true_text,
                        'pred_text': pred_text,
                    })

    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    with open(args.out, 'w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        for r in rows:
            writer.writerow(r)

    print(f'Wrote predictions to {args.out} (rows={len(rows)})')

if __name__ == '__main__':
    main()
