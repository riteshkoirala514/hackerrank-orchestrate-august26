#!/usr/bin/env python3
"""
Dataset recon for the HackerRank Orchestrate notification-router task.

Run from the repo root:
    python recon.py
or point it somewhere else:
    python recon.py --dataset path/to/dataset

Read-only. Prints a profile of every CSV, the label distribution in the
solved rows, and a media inventory so you can size the OCR/ASR pass.
"""

import argparse
import os
import sys
from pathlib import Path

try:
    import pandas as pd
except ImportError:
    sys.exit("pandas required:  pip install pandas")

OUTPUT_COLUMNS = [
    "message_id", "action", "message_type",
    "reason", "confidence", "evidence_message_ids",
]
ACTIONS = ["notify", "digest", "mute"]
MESSAGE_TYPES = [
    "personal", "urgent", "event", "payment", "business_update",
    "promotion", "greeting", "forward", "spam", "scam", "unknown",
]
# columns that only exist on solved/labelled rows
LABEL_COLS = ["action", "message_type", "reason", "confidence", "evidence_message_ids"]


def rule(title=""):
    print("\n" + "=" * 78)
    if title:
        print(title)
        print("=" * 78)


def load_all(dataset: Path):
    frames = {}
    for path in sorted(dataset.glob("*.csv")):
        try:
            frames[path.name] = pd.read_csv(path, dtype=str, keep_default_na=False)
        except Exception as exc:
            print(f"  !! could not read {path.name}: {exc}")
    return frames


def profile(frames):
    rule("FILE INVENTORY")
    for name, df in frames.items():
        print(f"\n{name}  —  {len(df):,} rows x {len(df.columns)} cols")
        print("  columns: " + ", ".join(df.columns))
        # show low-cardinality columns; those are the ones worth reasoning about
        for col in df.columns:
            nunique = df[col].nunique(dropna=False)
            if 0 < nunique <= 12 and col not in ("message_id",):
                counts = df[col].value_counts(dropna=False).head(12)
                pairs = ", ".join(f"{k or '<blank>'}={v}" for k, v in counts.items())
                print(f"    {col} ({nunique} distinct): {pairs}")
            elif nunique > 12:
                blanks = (df[col] == "").sum()
                blank_note = f", {blanks} blank" if blanks else ""
                print(f"    {col}: {nunique} distinct{blank_note}")


def labelled_rows(frames):
    """The brief says some rows in messages.csv carry expected output."""
    rule("LABELLED / SOLVED ROWS")
    for name in ("messages.csv", "sample_messages.csv"):
        df = frames.get(name)
        if df is None:
            print(f"\n{name}: not present")
            continue
        present = [c for c in LABEL_COLS if c in df.columns]
        if not present:
            print(f"\n{name}: no label columns — all {len(df):,} rows need prediction")
            continue
        mask = df[present].ne("").any(axis=1)
        n = int(mask.sum())
        print(f"\n{name}: {n:,} of {len(df):,} rows carry labels "
              f"({n / max(len(df), 1):.0%}) — this is your dev set")
        if n == 0:
            continue
        sub = df[mask]
        for col in ("action", "message_type"):
            if col in sub.columns:
                print(f"\n  {col} distribution:")
                vc = sub[col].value_counts()
                for k, v in vc.items():
                    print(f"    {k or '<blank>':<18} {v:>5}  {v / n:>6.1%}")
                allowed = ACTIONS if col == "action" else MESSAGE_TYPES
                unseen = [a for a in allowed if a not in set(vc.index)]
                if unseen:
                    print(f"    (never seen in dev set: {', '.join(unseen)})")
                bad = [k for k in vc.index if k and k not in allowed]
                if bad:
                    print(f"    !! values outside the allowed list: {bad}")
        if "confidence" in sub.columns:
            conf = pd.to_numeric(sub["confidence"], errors="coerce").dropna()
            if len(conf):
                print(f"\n  confidence: min={conf.min():.2f} med={conf.median():.2f} "
                      f"max={conf.max():.2f} mean={conf.mean():.2f}")
                print(f"    by action:")
                for act, grp in sub.assign(_c=pd.to_numeric(sub['confidence'], errors='coerce')).groupby("action"):
                    print(f"      {act or '<blank>':<10} mean={grp['_c'].mean():.2f}")
        if "evidence_message_ids" in sub.columns:
            ev = sub["evidence_message_ids"]
            none_rate = (ev.str.lower().isin(["none", ""])).mean()
            multi = ev.str.contains(";").sum()
            print(f"\n  evidence: {none_rate:.0%} are 'none'; {multi} rows cite multiple IDs")
        if "reason" in sub.columns:
            lens = sub["reason"].str.split().str.len()
            print(f"  reason length (words): min={lens.min()} med={lens.median():.0f} max={lens.max()}")
            print("  sample reasons:")
            for r in sub["reason"].head(5):
                print(f"    - {r}")


def media_inventory(frames, dataset: Path):
    rule("MEDIA INVENTORY  (this sizes your OCR/ASR pass)")
    msgs = frames.get("messages.csv")
    if msgs is not None and "media_type" in msgs.columns:
        print("\nmessages.csv by media_type:")
        for k, v in msgs["media_type"].value_counts(dropna=False).items():
            print(f"  {k or '<text only>':<12} {v:>5}")

    for name, kind in (("images.csv", "image"), ("voice_notes.csv", "voice")):
        df = frames.get(name)
        if df is None:
            continue
        path_col = next((c for c in df.columns if "path" in c.lower() or "file" in c.lower()), None)
        print(f"\n{name}: {len(df):,} entries, path column = {path_col}")
        if not path_col:
            continue
        missing, total_bytes, exts = 0, 0, {}
        for p in df[path_col]:
            if not p:
                continue
            fp = Path(p)
            for cand in (fp, dataset / p, dataset.parent / p, dataset / "media" / fp.name):
                if cand.exists():
                    total_bytes += cand.stat().st_size
                    exts[cand.suffix.lower()] = exts.get(cand.suffix.lower(), 0) + 1
                    break
            else:
                missing += 1
        print(f"  resolved on disk: {len(df) - missing:,}   missing: {missing:,}")
        print(f"  total size: {total_bytes / 1e6:.1f} MB   extensions: {exts}")
        if kind == "voice" and total_bytes:
            print("  (check a couple of durations by hand — transcription time scales with audio minutes)")


def join_coverage(frames):
    rule("JOIN COVERAGE  (can you actually build a context pack per message?)")
    msgs = frames.get("messages.csv")
    if msgs is None:
        print("messages.csv missing — nothing to check")
        return

    checks = [
        ("user_id", "users.csv", "user_id"),
        ("group_id", "groups.csv", "group_id"),
        ("business_id", "business_accounts.csv", "business_id"),
        ("media_id", "images.csv", "image_id"),
        ("media_id", "voice_notes.csv", "voice_note_id"),
    ]
    for left_col, right_file, right_col in checks:
        right = frames.get(right_file)
        if right is None or left_col not in msgs.columns:
            continue
        rc = right_col if right_col in right.columns else right.columns[0]
        keys = set(right[rc])
        vals = [v for v in msgs[left_col] if v]
        if not vals:
            continue
        hit = sum(1 for v in vals if v in keys)
        print(f"  messages.{left_col} -> {right_file}.{rc}: "
              f"{hit:,}/{len(vals):,} matched ({hit / len(vals):.0%})")

    hist, events = frames.get("message_history.csv"), frames.get("message_events.csv")
    if hist is not None and events is not None:
        hid = "message_id" if "message_id" in hist.columns else hist.columns[0]
        eid = "message_id" if "message_id" in events.columns else events.columns[0]
        overlap = len(set(hist[hid]) & set(events[eid]))
        print(f"\n  history<->events overlap: {overlap:,} of {len(hist):,} historical messages "
              f"have a recorded reaction ({overlap / max(len(hist), 1):.0%})")
        print("  ^ this join is your personalisation signal AND your evidence_message_ids source")
        ev_col = next((c for c in events.columns if "event" in c.lower() or "type" in c.lower()
                       or "action" in c.lower()), None)
        if ev_col:
            print(f"\n  {ev_col} distribution:")
            for k, v in events[ev_col].value_counts().items():
                print(f"    {k or '<blank>':<14} {v:>6}")

        if "user_id" in hist.columns:
            per_user = hist.groupby("user_id").size()
            print(f"\n  history per user: min={per_user.min()} med={per_user.median():.0f} "
                  f"max={per_user.max()}  ({per_user.nunique()} distinct counts)")
            print("  ^ if max is large, you need retrieval not full-history stuffing")


def output_template(frames):
    rule("OUTPUT TEMPLATE CHECK")
    out = frames.get("output.csv")
    if out is None:
        print("output.csv not found")
        return
    cols = list(out.columns)
    print(f"  header:   {cols}")
    print(f"  expected: {OUTPUT_COLUMNS}")
    print("  MATCH" if cols == OUTPUT_COLUMNS else "  !! MISMATCH — write your CSV to the expected order above")
    msgs = frames.get("messages.csv")
    if msgs is not None:
        print(f"  rows needed in your submission: {len(msgs):,}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="dataset", help="path to the dataset/ folder")
    args = ap.parse_args()

    dataset = Path(args.dataset).resolve()
    if not dataset.exists():
        sys.exit(f"no such directory: {dataset}")

    print(f"dataset: {dataset}")
    frames = load_all(dataset)
    if not frames:
        sys.exit("no CSVs found")

    profile(frames)
    labelled_rows(frames)
    media_inventory(frames, dataset)
    join_coverage(frames)
    output_template(frames)

    rule("DONE")
    print("Paste this output back and we'll size the media pass and pick the retrieval strategy.")


if __name__ == "__main__":
    main()