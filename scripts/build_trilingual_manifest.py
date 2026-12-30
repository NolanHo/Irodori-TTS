"""Build a balanced Trilingual (ZH / JA / EN) DACVAE-32dim training manifest for Irodori-TTS v5.

Sources (all ungated, high-expressiveness + multi-speaker):
  1. ylacombe/expresso (EN, 12 shards): studio expressive English with ground-truth
     whisper / laughing / happy / sad / confused / emphasis / enunciated style labels -> Irodori tags.
  2. hanamizuki-ai/genshin-voice-v3.5-mandarin (ZH, N shards): studio Mandarin anime acting
     with character speaker IDs & transcripts.
  3. Closed-TTS/Emilia-ZH (ZH, N shards): diverse conversational Mandarin speakers.
  4. Moear/AzurLane-Voice-20261118 (JA, via local index.sqlite3): studio Japanese anime voice acting
     replay across 120+ seiyuu (prevents Japanese forgetting & keeps anime expressiveness sharp).

Encodes all waveforms to 32-dim Semantic-DACVAE-Japanese-32dim latents in parallel across
all visible GPUs (using PyAV, no system ffmpeg/torchcodec required) and writes a standard
Irodori-TTS JSONL manifest ready for `torchrun train.py`.
"""
from __future__ import annotations

import os
import sys

for _k in ("WORLD_SIZE", "RANK", "LOCAL_RANK", "MASTER_ADDR", "MASTER_PORT"):
    os.environ.pop(_k, None)
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import argparse
import concurrent.futures
import io
import json
import multiprocessing as mp
import random
import re
import sqlite3
import time
import urllib.request
from pathlib import Path
from typing import Any

import av
import numpy as np
import pyarrow.parquet as pq
import torch

CODEC_REPO = "Aratako/Semantic-DACVAE-Japanese-32dim"

# Ground-truth Expresso style -> Irodori-TTS v5 tag & style caption mapping
EXPRESSO_STYLE_MAP: dict[str, tuple[str, str, str]] = {
    "whisper": ("<whisper>[hushed, breathy]", "</whisper>", "A hushed, breathy whispered delivery."),
    "laughing": ("[laughing]", "", "An amused, cheerful delivery laughing through speech."),
    "happy": ("[cheerful and animated]", "", "A bright, cheerful, energetic delivery with lively intonation."),
    "sad": ("[sad, gentle]", "", "A soft, melancholic, gentle delivery at a slower pace."),
    "confused": ("[hesitant, confused]", "", "A questioning, slightly confused conversational tone."),
    "emphasis": ("[forceful, emphatic]", "", "A clear, emphatic delivery with strong vocal stress."),
    "enunciated": ("[calm, clear]", "", "Careful, crisp, clearly enunciated speech."),
    "essentials": ("[calm, matter-of-fact]", "", "Steady, clear conversational speech."),
    "default": ("", "", "Natural, relaxed conversational speech."),
}


def download_parallel(url: str, dst: Path, n_workers: int = 12, chunk_mb: int = 8) -> None:
    if dst.exists() and dst.stat().st_size > 10000:
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as r:
        final_url = r.geturl()
        total = int(r.headers["Content-Length"])
    tmp = dst.with_suffix(".part")
    with open(tmp, "wb") as f:
        f.truncate(total)
    chunk = chunk_mb * 1024 * 1024
    ranges = [(i, min(i + chunk - 1, total - 1)) for i in range(0, total, chunk)]

    def fetch(rng: tuple[int, int]) -> None:
        s, e = rng
        for att in range(5):
            try:
                rq = urllib.request.Request(
                    final_url, headers={"User-Agent": "Mozilla/5.0", "Range": f"bytes={s}-{e}"}
                )
                with urllib.request.urlopen(rq, timeout=45) as resp:
                    d = resp.read()
                if len(d) != (e - s + 1):
                    raise RuntimeError(f"Short read {len(d)} != {e-s+1}")
                with open(tmp, "r+b") as f:
                    f.seek(s)
                    f.write(d)
                return
            except Exception:
                if att == 4:
                    raise
                time.sleep(1.5 * (att + 1))

    with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as ex:
        list(ex.map(fetch, ranges))
    tmp.rename(dst)


def list_hf_parquet_urls(repo: str, subdir: str) -> list[tuple[str, str]]:
    u = f"https://huggingface.co/api/datasets/{repo}/tree/main/{subdir}"
    items = json.loads(
        urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "curl/8.0"}), timeout=20).read()
    )
    out = []
    for it in sorted(items, key=lambda x: x.get("path", "")):
        p = it.get("path", "")
        if p.endswith(".parquet"):
            out.append((Path(p).name, f"https://huggingface.co/datasets/{repo}/resolve/main/{p}"))
    return out


def decode_audio_pyav(raw_bytes: bytes) -> tuple[np.ndarray, int]:
    with av.open(io.BytesIO(raw_bytes)) as container:
        stream = container.streams.audio[0]
        sr = int(stream.codec_context.sample_rate)
        chunks = []
        for frame in container.decode(stream):
            arr = frame.to_ndarray()
            if arr.ndim == 2:
                arr = arr.mean(axis=0) if arr.shape[0] <= 4 else arr.mean(axis=1)
            if arr.dtype == np.int16:
                arr = arr.astype(np.float32) / 32768.0
            elif arr.dtype == np.int32:
                arr = arr.astype(np.float32) / 2147483648.0
            else:
                arr = arr.astype(np.float32)
            chunks.append(arr)
    if not chunks:
        return np.zeros((0,), dtype=np.float32), sr
    return np.concatenate(chunks), sr


def clean_dialogue_text(text: str) -> str:
    s = str(text or "").strip()
    s = re.sub(r"<[^>]+>", "", s)  # strip Genshin HTML/color tags like <color=...>
    s = re.sub(r"\{[^}]+\}", "", s)  # strip Genshin placeholders like {NICKNAME}
    s = re.sub(r"#\s*", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def heuristic_anime_tag(text: str, lang: str) -> tuple[str, list[str] | None]:
    """Attach reliable Tier-1 expression tags from punctuation/interjections so anime lines
    keep expressive conditioning aligned with v5-Small's tag system."""
    t = text.strip()
    if "……" in t or "..." in t:
        if "？" in t or "?" in t:
            return f"[hesitant, gentle]{t}", ["A gentle, slightly hesitant character delivery."]
        return f"[soft, reflective]{t}", ["A soft, calm, thoughtful anime character delivery."]
    if "！？" in t or "?!" in t or "！！" in t or "!!" in t:
        return f"[excited, animated]{t}", ["An excited, energetic anime character delivery."]
    if "！" in t or "!" in t:
        return f"[cheerful and animated]{t}", ["A lively, expressive anime character delivery."]
    if "？" in t or "?" in t:
        return f"[curious, conversational]{t}", ["A curious, expressive conversational delivery."]
    return t, None


def extract_items_from_parquet(pq_path: Path, source_kind: str) -> list[dict[str, Any]]:
    pf = pq.ParquetFile(pq_path)
    cols = pf.schema_arrow.names
    items: list[dict[str, Any]] = []
    for rg in range(pf.num_row_groups):
        rows = pf.read_row_group(rg).to_pylist()
        for r in rows:
            aud = r.get("audio") or r.get("mp3") or r.get("wav")
            raw_bytes = aud.get("bytes") if isinstance(aud, dict) else (aud if isinstance(aud, bytes) else None)
            if not raw_bytes:
                continue
            if source_kind == "expresso":
                txt = clean_dialogue_text(r.get("text", ""))
                if len(txt) < 4:
                    continue
                style = str(r.get("style") or "default").strip().lower()
                pre, suf, cap = EXPRESSO_STYLE_MAP.get(style, ("", "", "Natural conversational speech."))
                tagged = f"{pre}{txt}{suf}" if pre else txt
                spk = f"expresso:{r.get('speaker_id', 'spk')}"
                items.append({
                    "audio_bytes": raw_bytes,
                    "text": tagged,
                    "speaker_id": spk,
                    "style_captions": [cap],
                    "lang": "en",
                })
            elif source_kind == "genshin_zh":
                if str(r.get("language") or "CHS").upper() not in ("CHS", "ZH", "CN"):
                    continue
                txt = clean_dialogue_text(r.get("text", ""))
                npc = str(r.get("npcName") or "").strip()
                if not txt or len(txt) < 4 or not npc or not re.search(r"[\u4e00-\u9fff]", txt):
                    continue
                tagged, style_caps = heuristic_anime_tag(txt, "zh")
                items.append({
                    "audio_bytes": raw_bytes,
                    "text": tagged,
                    "speaker_id": f"genshin_zh:{npc}",
                    "style_captions": style_caps,
                    "lang": "zh",
                })
            elif source_kind == "emilia_zh":
                dnsmos = r.get("dnsmos")
                if dnsmos is not None and float(dnsmos) < 3.0:
                    continue
                txt = clean_dialogue_text(r.get("text") or r.get("transcription") or r.get("transcript") or "")
                if len(txt) < 4 or not re.search(r"[\u4e00-\u9fff]", txt):
                    continue
                spk_raw = r.get("speaker") or r.get("speaker_id") or r.get("id") or ""
                spk = f"emilia_zh:{str(spk_raw)[:48]}" if spk_raw else None
                items.append({
                    "audio_bytes": raw_bytes,
                    "text": txt,
                    "speaker_id": spk,
                    "style_captions": ["A natural, clear Mandarin Chinese conversational delivery."],
                    "lang": "zh",
                })
    return items


def fetch_azurlane_jp_items(sqlite_path: Path, max_clips: int = 5000) -> list[dict[str, Any]]:
    if not sqlite_path.exists():
        print(f"[azl] SQLite not found: {sqlite_path}, skipping JP AzurLane.", flush=True)
        return []
    conn = sqlite3.connect(str(sqlite_path))
    conn.row_factory = sqlite3.Row
    rows = conn.execute(
        """
        SELECT s.character_id, s.game_text_ja, a.duration_seconds, a.byte_size,
               m.shard_path, m.member_offset
        FROM jp_cdn_streams s
        JOIN audio_files a ON a.audio_id = s.audio_id
        JOIN archive_members m ON m.audio_id = s.audio_id
        WHERE a.duration_seconds BETWEEN 2.0 AND 20.0
          AND s.game_text_ja IS NOT NULL AND length(s.game_text_ja) >= 8
        """
    ).fetchall()
    conn.close()
    # Stratify across characters so every character has multiple clips (good for speaker reference!)
    by_char: dict[str, list[dict]] = {}
    for r in rows:
        cid = str(r["character_id"])
        by_char.setdefault(cid, []).append(dict(r))
    # Prioritize characters with >= 15 clips (includes Ogura Yui, Kugimiya, Sakura, Kayano, Hayami, Yuuki, etc.)
    rich_chars = [c for c, lst in by_char.items() if len(lst) >= 15]
    random.Random(42).shuffle(rich_chars)
    selected: list[dict] = []
    # Always include our favorite seiyuu first!
    priority = ["30801", "30201", "20705", "40303", "30312", "30129", "30707", "10117", "10703", "30708", "20212", "20703"]
    ordered_chars = [c for c in priority if c in by_char] + [c for c in rich_chars if c not in priority]
    for cid in ordered_chars:
        clips = by_char[cid]
        random.Random(cid).shuffle(clips)
        for r in clips[:45]:
            selected.append(r)
            if len(selected) >= max_clips:
                break
        if len(selected) >= max_clips:
            break

    print(f"[azl] Fetching {len(selected)} studio JP anime clips across {len({r['character_id'] for r in selected})} characters ...", flush=True)
    out: list[dict[str, Any]] = []

    def _get(r: dict) -> dict[str, Any] | None:
        off, sz = int(r["member_offset"]), int(r["byte_size"])
        url = "https://huggingface.co/datasets/Moear/AzurLane-Voice-20261118/resolve/main/" + r["shard_path"]
        for att in range(3):
            try:
                rq = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0", "Range": f"bytes={off}-{off+sz-1}"})
                raw = urllib.request.urlopen(rq, timeout=15).read()
                if raw[:4] not in (b"OggS", b"fLaC", b"RIFF"):
                    return None
                txt = clean_dialogue_text(r["game_text_ja"])
                if len(txt) < 6:
                    return None
                tagged, style_caps = heuristic_anime_tag(txt, "ja")
                return {
                    "audio_bytes": raw,
                    "text": tagged,
                    "speaker_id": f"azl_jp:{r['character_id']}",
                    "style_captions": style_caps,
                    "lang": "ja",
                }
            except Exception:
                if att == 2:
                    return None
                time.sleep(0.5 * (att + 1))
        return None

    with concurrent.futures.ThreadPoolExecutor(max_workers=24) as ex:
        for i, res in enumerate(ex.map(_get, selected), 1):
            if res is not None:
                out.append(res)
            if i % 1000 == 0:
                print(f"  [azl] fetched {len(out)}/{i} ...", flush=True)
    print(f"[azl] READY: {len(out)} JP anime clips", flush=True)
    return out


def _gpu_encode_worker(
    gpu_idx: int,
    shard_items: list[tuple[int, dict[str, Any]]],
    latent_dir: str,
    manifest_base: str,
    out_jsonl: str,
) -> dict[str, Any]:
    from irodori_tts.codec import DACVAECodec

    device = f"cuda:{gpu_idx}"
    codec = DACVAECodec.load(repo_id=CODEC_REPO, device=device, dtype=torch.float32)
    ldir = Path(latent_dir)
    written = 0
    total_sec = 0.0
    by_lang = {"zh": 0, "ja": 0, "en": 0}
    skipped = 0
    t0 = time.time()

    with open(out_jsonl, "w", encoding="utf-8") as fout:
        for idx, item in shard_items:
            try:
                wav, sr = decode_audio_pyav(item["audio_bytes"])
                dur = len(wav) / float(max(sr, 1))
                if dur < 1.0 or dur > 35.0:
                    skipped += 1
                    continue
                wav_t = torch.from_numpy(wav).float().unsqueeze(0).to(device)
                with torch.inference_mode():
                    latent = codec.encode_waveform(wav_t, sample_rate=sr)[0].cpu()
                n_frames = int(latent.shape[0])
                if n_frames < 25 or n_frames > 1500:
                    skipped += 1
                    continue
                lname = f"g{gpu_idx}_{idx:07d}.pt"
                lpath = (ldir / lname).resolve()
                torch.save(latent.to(torch.float16), lpath)
                row: dict[str, Any] = {
                    "text": item["text"],
                    "latent_path": os.path.relpath(lpath, start=manifest_base),
                    "num_frames": n_frames,
                }
                if item.get("style_captions"):
                    row["style_captions"] = item["style_captions"]
                if item.get("speaker_id"):
                    row["speaker_id"] = item["speaker_id"]
                fout.write(json.dumps(row, ensure_ascii=False) + "\n")
                written += 1
                total_sec += dur
                by_lang[item["lang"]] = by_lang.get(item["lang"], 0) + 1
                if written % 500 == 0:
                    print(
                        f"  [gpu {gpu_idx}] encoded {written}/{len(shard_items)} "
                        f"({total_sec/3600:.2f}h, {written/max(time.time()-t0,1):.1f} clips/s)",
                        flush=True,
                    )
            except Exception:
                skipped += 1
    return {"gpu": gpu_idx, "written": written, "skipped": skipped, "hours": round(total_sec / 3600.0, 2), "by_lang": by_lang}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", default="/root/irodori_work/trilingual")
    ap.add_argument("--gpus", default="3,4,5,6,7")
    ap.add_argument("--expresso-shards", type=int, default=12)
    ap.add_argument("--genshin-shards", type=int, default=14)
    ap.add_argument("--emilia-shards", type=int, default=2)
    ap.add_argument("--azl-jp-clips", type=int, default=5000)
    ap.add_argument("--azl-sqlite", default="/root/irodori_work/ogura_refs/azl_meta/index.sqlite3")
    args = ap.parse_args()

    work = Path(args.work_dir)
    raw_dir = work / "raw"
    lat_dir = work / "latents"
    raw_dir.mkdir(parents=True, exist_ok=True)
    lat_dir.mkdir(parents=True, exist_ok=True)

    t_all = time.time()
    # 1. Download parquet shards
    dl_plan: list[tuple[str, Path, str]] = []
    for name, url in list_hf_parquet_urls("ylacombe/expresso", "read")[: args.expresso_shards]:
        idx = name.split("-")[1]
        dst = raw_dir / f"expresso_{int(idx)}.parquet"
        dl_plan.append((url, dst, "expresso"))
    for i, (name, url) in enumerate(list_hf_parquet_urls("hanamizuki-ai/genshin-voice-v3.5-mandarin", "data")[: args.genshin_shards]):
        dst = raw_dir / f"genshin_zh_{i}.parquet"
        dl_plan.append((url, dst, "genshin_zh"))
    for i, (name, url) in enumerate(list_hf_parquet_urls("Closed-TTS/Emilia-ZH", "data")[: args.emilia_shards]):
        dst = raw_dir / f"emilia_zh_{i}.parquet"
        dl_plan.append((url, dst, "emilia_zh"))

    print(f"=== Step 1: Downloading {len(dl_plan)} parquet shards ===", flush=True)
    for k, (url, dst, kind) in enumerate(dl_plan, 1):
        t0 = time.time()
        existed = dst.exists() and dst.stat().st_size > 10000
        download_parallel(url, dst, n_workers=12, chunk_mb=8)
        if not existed:
            print(f"  [{k}/{len(dl_plan)}] {dst.name} ({dst.stat().st_size/1e6:.1f} MB) in {time.time()-t0:.1f}s", flush=True)

    # 2. Parse all parquets + fetch AzurLane JP replay
    print("=== Step 2: Parsing trilingual clips ===", flush=True)
    all_items: list[dict[str, Any]] = []
    for _, dst, kind in dl_plan:
        part = extract_items_from_parquet(dst, kind)
        all_items.extend(part)
        print(f"  parsed {dst.name:24s} -> +{len(part):5d} clips (total={len(all_items)})", flush=True)

    all_items.extend(fetch_azurlane_jp_items(Path(args.azl_sqlite), max_clips=args.azl_jp_clips))
    random.Random(42).shuffle(all_items)
    print(f"Total trilingual clips queued for DACVAE encoding: {len(all_items)}", flush=True)

    # 3. Encode across all specified GPUs in parallel
    gpu_ids = [int(x.strip()) for x in args.gpus.split(",") if x.strip()]
    indexed = list(enumerate(all_items))
    shards = [indexed[i :: len(gpu_ids)] for i in range(len(gpu_ids))]
    part_files = [str(work / f"manifest_g{g}.jsonl") for g in gpu_ids]

    print(f"=== Step 3: Encoding latents across {len(gpu_ids)} GPUs ({gpu_ids}) ===", flush=True)
    ctx = mp.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(max_workers=len(gpu_ids), mp_context=ctx) as ex:
        futs = [
            ex.submit(_gpu_encode_worker, g, sh, str(lat_dir), str(work), pf)
            for g, sh, pf in zip(gpu_ids, shards, part_files)
        ]
        stats = [f.result() for f in futs]

    # 4. Merge manifest
    final_manifest = work / "train_manifest.jsonl"
    total_rows = 0
    with final_manifest.open("w", encoding="utf-8") as fout:
        for pf in part_files:
            with open(pf, "r", encoding="utf-8") as fin:
                for line in fin:
                    fout.write(line)
                    total_rows += 1
            os.unlink(pf)

    tot_hours = round(sum(s["hours"] for s in stats), 2)
    lang_totals = {"zh": 0, "ja": 0, "en": 0}
    for s in stats:
        for k, v in s["by_lang"].items():
            lang_totals[k] = lang_totals.get(k, 0) + v
    summary = {
        "manifest": str(final_manifest),
        "total_clips": total_rows,
        "total_hours": tot_hours,
        "by_lang": lang_totals,
        "elapsed_sec": round(time.time() - t_all, 1),
        "gpu_stats": stats,
    }
    (work / "dataset_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"=== DATASET COMPLETE in {summary['elapsed_sec']}s: {total_rows} clips ({tot_hours}h) {lang_totals} ===", flush=True)


if __name__ == "__main__":
    main()
