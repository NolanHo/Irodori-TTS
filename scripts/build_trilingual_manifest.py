"""Build a balanced Trilingual (ZH / JA / EN) DACVAE-32dim training manifest for Irodori-TTS v5.

Sources (all ungated, high-expressiveness + multi-speaker):
  1. ylacombe/expresso (EN, 12 shards): studio expressive English with ground-truth
     whisper / laughing / happy / sad / confused / emphasis / enunciated style labels -> Irodori tags.
  2. parler-tts/libritts_r_filtered (EN, N shards of clean/train.clean.360): studio-clean
     multi-speaker English (400+ speakers) for strong zero-shot English generalization.
  3. hanamizuki-ai/genshin-voice-v3.5-mandarin (ZH, up to 67 shards): studio Mandarin anime acting
     with character speaker IDs & transcripts.
  4. Closed-TTS/Emilia-ZH (ZH, N shards): diverse conversational Mandarin speakers (DNSMOS filtered).
  5. Moear/AzurLane-Voice-20261118 (JA, via local index.sqlite3 + parallel tar shard cache):
     up to 45,063 studio Japanese anime clips (~113h) across 500+ seiyuu/characters.

Streams in resumable chunks across all visible GPUs (using PyAV, no system ffmpeg/torchcodec
required), keeps peak RAM low, and writes a shuffled Irodori-TTS JSONL manifest ready for `train.py`.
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

# Map ElevenLabs Scribe non-verbal vocal events -> clean Irodori-TTS v5 Tier-1 tags
SCRIBE_EVENT_MAP: dict[str, str] = {
    "laughs": "[laugh]",
    "laugh": "[laugh]",
    "laughing": "[laughing]",
    "laughter": "[laugh]",
    "chuckles": "[chuckle]",
    "chuckle": "[chuckle]",
    "giggles": "[giggle]",
    "giggle": "[giggle]",
    "snickers": "[giggle]",
    "sighs": "[sigh]",
    "sigh": "[sigh]",
    "gasps": "[gasp]",
    "gasp": "[gasp]",
    "whispers": "[whisper]",
    "whisper": "[whisper]",
    "coughs": "[cough]",
    "clears throat": "[clears throat]",
    "笑い": "[laugh]",
    "笑い声": "[laugh]",
    "ため息": "[sigh]",
    "くすくす笑い": "[giggle]",
}


def normalize_scribe_text(text: str, events: str) -> str:
    """Convert ElevenLabs Scribe inline [event] markers into Irodori-TTS vocal tags and drop
    non-vocal environmental noise brackets (e.g. [music], [applause], table knocks)."""
    s = str(text or "").strip()
    if not s:
        return ""

    def _repl_bracket(m: re.Match) -> str:
        inner = m.group(1).strip().lower()
        for k, tag in SCRIBE_EVENT_MAP.items():
            if k in inner:
                return f" {tag} "
        return " "

    s = re.sub(r"\[([^\[\]]+)\]", _repl_bracket, s)
    s = re.sub(r"<([^<>]+)>", _repl_bracket, s)
    s = re.sub(r"\s+", " ", s).strip()
    # If events_scribe had a vocal tag that wasn't inline, prepend it
    ev = str(events or "").lower()
    if "[" not in s and ev:
        for k, tag in SCRIBE_EVENT_MAP.items():
            if k in ev:
                s = f"{tag} {s}"
                break
    return s


def download_parallel(url: str, dst: Path, n_workers: int = 12, chunk_mb: int = 8) -> None:
    if dst.exists() and dst.stat().st_size > 10000:
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as r:
        final_url = r.geturl()
        total = int(r.headers["Content-Length"])
    tmp = dst.with_suffix(dst.suffix + ".part")
    with open(tmp, "wb") as f:
        f.truncate(total)
    chunk = chunk_mb * 1024 * 1024
    ranges = [(i, min(i + chunk - 1, total - 1)) for i in range(0, total, chunk)]

    def fetch(rng: tuple[int, int]) -> None:
        s, e = rng
        for att in range(6):
            try:
                rq = urllib.request.Request(
                    final_url, headers={"User-Agent": "Mozilla/5.0", "Range": f"bytes={s}-{e}"}
                )
                with urllib.request.urlopen(rq, timeout=60) as resp:
                    d = resp.read()
                if len(d) != (e - s + 1):
                    raise RuntimeError(f"Short read {len(d)} != {e-s+1}")
                with open(tmp, "r+b") as f:
                    f.seek(s)
                    f.write(d)
                return
            except Exception:
                if att == 5:
                    raise
                time.sleep(1.5 * (att + 1))

    with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as ex:
        list(ex.map(fetch, ranges))
    tmp.rename(dst)


def list_hf_parquet_urls(repo: str, subdir: str) -> list[tuple[str, str]]:
    u = f"https://huggingface.co/api/datasets/{repo}/tree/main/{subdir}"
    items = json.loads(
        urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "curl/8.0"}), timeout=25).read()
    )
    out = []
    for it in sorted(items, key=lambda x: x.get("path", "")):
        p = it.get("path", "")
        if p.endswith(".parquet"):
            out.append((Path(p).name, f"https://huggingface.co/datasets/{repo}/resolve/main/{p}"))
    return out


def list_libritts_clean360_urls() -> list[tuple[str, str]]:
    u = "https://huggingface.co/api/datasets/parler-tts/libritts_r_filtered/parquet/clean/train.clean.360"
    urls = json.loads(
        urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "curl/8.0"}), timeout=25).read()
    )
    return [(f"libritts_clean360_{i:03d}.parquet", url) for i, url in enumerate(urls)]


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


def extract_items_from_parquet(
    pq_path: Path, source_kind: str, *, emilia_min_dnsmos: float = 3.0
) -> list[dict[str, Any]]:
    pf = pq.ParquetFile(pq_path)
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
            elif source_kind == "libritts_en":
                txt = clean_dialogue_text(
                    r.get("text_normalized") or r.get("text_original") or r.get("text") or ""
                )
                if len(txt) < 6 or not re.search(r"[A-Za-z]", txt):
                    continue
                spk_raw = r.get("speaker_id") or r.get("speaker") or ""
                if not spk_raw:
                    continue
                items.append({
                    "audio_bytes": raw_bytes,
                    "text": txt,
                    "speaker_id": f"libritts_en:{spk_raw}",
                    "style_captions": ["Clear, natural studio-recorded English narration."],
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
                if dnsmos is not None and float(dnsmos) < emilia_min_dnsmos:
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
            elif source_kind == "ja_emilia":
                dnsmos = r.get("dnsmos")
                pq_score = r.get("PQ")
                if dnsmos is not None and float(dnsmos) < max(3.0, emilia_min_dnsmos - 0.1):
                    continue
                if pq_score is not None and float(pq_score) < 5.5:
                    continue
                raw_txt = r.get("text_scribe") or r.get("text_emilia") or r.get("text") or ""
                txt = normalize_scribe_text(raw_txt, r.get("events_scribe") or "")
                if len(txt) < 6 or not re.search(r"[\u3040-\u30ff\u4e00-\u9fff]", txt):
                    continue
                spk_raw = r.get("speaker") or r.get("speaker_id") or ""
                spk = f"ja_emilia:{str(spk_raw)[:48]}" if spk_raw else None
                items.append({
                    "audio_bytes": raw_bytes,
                    "text": txt,
                    "speaker_id": spk,
                    "style_captions": ["A natural, conversational Japanese delivery."],
                    "lang": "ja",
                })
            elif source_kind == "en_scribe":
                dnsmos = r.get("dnsmos")
                pq_score = r.get("PQ")
                if dnsmos is not None and float(dnsmos) < 3.0:
                    continue
                if pq_score is not None and float(pq_score) < 5.5:
                    continue
                raw_txt = r.get("text_scribe") or r.get("text_emilia") or r.get("text") or ""
                txt = normalize_scribe_text(raw_txt, r.get("events_scribe") or "")
                if len(txt) < 6 or not re.search(r"[A-Za-z]", txt):
                    continue
                spk_raw = r.get("speaker") or r.get("speaker_id") or ""
                spk = f"en_scribe:{str(spk_raw)[:48]}" if spk_raw else None
                items.append({
                    "audio_bytes": raw_bytes,
                    "text": txt,
                    "speaker_id": spk,
                    "style_captions": ["Natural, spontaneous conversational English speech."],
                    "lang": "en",
                })
    return items


def query_azurlane_jp_by_shard(sqlite_path: Path, max_clips: int) -> dict[str, list[dict[str, Any]]]:
    if not sqlite_path.exists() or max_clips <= 0:
        return {}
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
    all_rows = [dict(r) for r in rows]
    if len(all_rows) > max_clips:
        # Stratify by character while keeping priority seiyuu first
        by_char: dict[str, list[dict]] = {}
        for r in all_rows:
            by_char.setdefault(str(r["character_id"]), []).append(r)
        priority = ["30801", "30201", "20705", "40303", "30312", "30129", "30707", "10117", "10703", "30708", "20212", "20703"]
        rich_chars = [c for c, lst in by_char.items() if len(lst) >= 10]
        random.Random(42).shuffle(rich_chars)
        ordered = [c for c in priority if c in by_char] + [c for c in rich_chars if c not in priority]
        selected: list[dict] = []
        cap_per_char = max(45, (max_clips // max(len(ordered), 1)) + 20)
        for cid in ordered:
            clips = list(by_char[cid])
            random.Random(cid).shuffle(clips)
            selected.extend(clips[:cap_per_char])
            if len(selected) >= max_clips:
                break
        all_rows = selected[:max_clips]

    by_shard: dict[str, list[dict[str, Any]]] = {}
    for r in all_rows:
        by_shard.setdefault(str(r["shard_path"]), []).append(r)
    return by_shard


def extract_azl_items_from_local_tar(tar_path: Path, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    with open(tar_path, "rb") as f:
        for r in rows:
            off, sz = int(r["member_offset"]), int(r["byte_size"])
            f.seek(off)
            raw = f.read(sz)
            if raw[:4] not in (b"OggS", b"fLaC", b"RIFF"):
                continue
            txt = clean_dialogue_text(r["game_text_ja"])
            if len(txt) < 6:
                continue
            tagged, style_caps = heuristic_anime_tag(txt, "ja")
            out.append({
                "audio_bytes": raw,
                "text": tagged,
                "speaker_id": f"azl_jp:{r['character_id']}",
                "style_captions": style_caps,
                "lang": "ja",
            })
    return out


def _gpu_encode_worker(
    gpu_idx: int,
    chunk_name: str,
    shard_items: list[tuple[int, dict[str, Any]]],
    latent_dir: str,
    manifest_base: str,
    out_jsonl: str,
) -> dict[str, Any]:
    from irodori_tts.codec import DACVAECodec

    device = f"cuda:{gpu_idx}"
    codec = DACVAECodec.load(repo_id=CODEC_REPO, device=device, dtype=torch.float32)
    ldir = Path(latent_dir) / chunk_name
    ldir.mkdir(parents=True, exist_ok=True)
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
                if written % 1000 == 0:
                    print(
                        f"  [{chunk_name} gpu {gpu_idx}] {written}/{len(shard_items)} "
                        f"({total_sec/3600:.2f}h, {written/max(time.time()-t0,1):.1f} clips/s)",
                        flush=True,
                    )
            except Exception:
                skipped += 1
    return {
        "chunk": chunk_name,
        "gpu": gpu_idx,
        "written": written,
        "skipped": skipped,
        "hours": round(total_sec / 3600.0, 2),
        "by_lang": by_lang,
    }


def encode_chunk_resumable(
    chunk_name: str,
    items: list[dict[str, Any]],
    gpu_ids: list[int],
    work: Path,
    lat_dir: Path,
) -> dict[str, Any]:
    chunks_dir = work / "chunks"
    chunks_dir.mkdir(parents=True, exist_ok=True)
    done_jsonl = chunks_dir / f"{chunk_name}.done.jsonl"
    done_meta = chunks_dir / f"{chunk_name}.done.json"
    if done_jsonl.exists() and done_meta.exists():
        meta = json.loads(done_meta.read_text(encoding="utf-8"))
        print(f"  [resume] skipping completed chunk {chunk_name}: {meta['written']} clips ({meta['hours']}h)", flush=True)
        return meta

    if not items:
        done_jsonl.write_text("", encoding="utf-8")
        meta = {"chunk": chunk_name, "written": 0, "skipped": 0, "hours": 0.0, "by_lang": {"zh": 0, "ja": 0, "en": 0}}
        done_meta.write_text(json.dumps(meta), encoding="utf-8")
        return meta

    t0 = time.time()
    indexed = list(enumerate(items))
    shards = [indexed[i :: len(gpu_ids)] for i in range(len(gpu_ids))]
    part_files = [str(chunks_dir / f"{chunk_name}_g{g}.tmp.jsonl") for g in gpu_ids]

    ctx = mp.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(max_workers=len(gpu_ids), mp_context=ctx) as ex:
        futs = [
            ex.submit(_gpu_encode_worker, g, chunk_name, sh, str(lat_dir), str(work), pf)
            for g, sh, pf in zip(gpu_ids, shards, part_files)
        ]
        stats = [f.result() for f in futs]

    tmp_merged = chunks_dir / f"{chunk_name}.merged.tmp.jsonl"
    written = 0
    with tmp_merged.open("w", encoding="utf-8") as fout:
        for pf in part_files:
            with open(pf, "r", encoding="utf-8") as fin:
                for line in fin:
                    fout.write(line)
                    written += 1
            os.unlink(pf)
    tmp_merged.rename(done_jsonl)

    by_lang = {"zh": 0, "ja": 0, "en": 0}
    for s in stats:
        for k, v in s["by_lang"].items():
            by_lang[k] = by_lang.get(k, 0) + v
    meta = {
        "chunk": chunk_name,
        "written": written,
        "skipped": sum(s["skipped"] for s in stats),
        "hours": round(sum(s["hours"] for s in stats), 2),
        "by_lang": by_lang,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    done_meta.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(
        f"  [chunk done] {chunk_name}: {written} clips ({meta['hours']}h, {by_lang}) in {meta['elapsed_sec']}s",
        flush=True,
    )
    return meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", default="/root/irodori_work/trilingual")
    ap.add_argument("--raw-dir", default=None, help="Optional shared raw parquet/tar cache dir")
    ap.add_argument("--gpus", default="1,2,3,4,5,6,7")
    ap.add_argument("--expresso-shards", type=int, default=12)
    ap.add_argument("--libritts-shards", type=int, default=0)
    ap.add_argument("--en-scribe-shards", type=int, default=0)
    ap.add_argument("--genshin-shards", type=int, default=14)
    ap.add_argument("--emilia-shards", type=int, default=4)
    ap.add_argument("--emilia-min-dnsmos", type=float, default=3.0)
    ap.add_argument("--azl-jp-clips", type=int, default=6000)
    ap.add_argument("--ja-emilia-shards", type=int, default=0)
    ap.add_argument("--azl-sqlite", default="/root/irodori_work/ogura_refs/azl_meta/index.sqlite3")
    ap.add_argument("--chunk-shards", type=int, default=10, help="Parquet shards per streaming encode chunk")
    args = ap.parse_args()

    work = Path(args.work_dir)
    raw_dir = Path(args.raw_dir) if args.raw_dir else (work / "raw")
    lat_dir = work / "latents"
    raw_dir.mkdir(parents=True, exist_ok=True)
    lat_dir.mkdir(parents=True, exist_ok=True)
    gpu_ids = [int(x.strip()) for x in args.gpus.split(",") if x.strip()]

    t_all = time.time()
    all_chunk_metas: list[dict[str, Any]] = []

    def process_parquet_source(
        source_name: str,
        source_kind: str,
        shard_specs: list[tuple[str, Path]],
    ) -> None:
        if not shard_specs:
            return
        print(f"=== Source {source_name}: {len(shard_specs)} shards ===", flush=True)
        for batch_i in range(0, len(shard_specs), args.chunk_shards):
            sub = shard_specs[batch_i : batch_i + args.chunk_shards]
            chunk_name = f"{source_name}_c{batch_i // args.chunk_shards:02d}"
            done_jsonl = work / "chunks" / f"{chunk_name}.done.jsonl"
            done_meta = work / "chunks" / f"{chunk_name}.done.json"
            if done_jsonl.exists() and done_meta.exists():
                meta = json.loads(done_meta.read_text(encoding="utf-8"))
                print(f"  [resume] skipping {chunk_name}: {meta['written']} clips ({meta['hours']}h)", flush=True)
                all_chunk_metas.append(meta)
                continue
            items: list[dict[str, Any]] = []
            for url, dst in sub:
                t0 = time.time()
                existed = dst.exists() and dst.stat().st_size > 10000
                download_parallel(url, dst, n_workers=12, chunk_mb=8)
                if not existed:
                    print(f"    dl {dst.name} ({dst.stat().st_size/1e6:.1f} MB) in {time.time()-t0:.1f}s", flush=True)
                part = extract_items_from_parquet(dst, source_kind, emilia_min_dnsmos=args.emilia_min_dnsmos)
                items.extend(part)
            meta = encode_chunk_resumable(chunk_name, items, gpu_ids, work, lat_dir)
            all_chunk_metas.append(meta)

    # 1. Expresso (EN expressive)
    if args.expresso_shards > 0:
        specs = []
        for name, url in list_hf_parquet_urls("ylacombe/expresso", "read")[: args.expresso_shards]:
            idx = name.split("-")[1]
            specs.append((url, raw_dir / f"expresso_{int(idx)}.parquet"))
        process_parquet_source("expresso_en", "expresso", specs)

    # 2. LibriTTS-R Clean-360 (EN multi-speaker)
    if args.libritts_shards > 0:
        specs = [
            (url, raw_dir / name)
            for name, url in list_libritts_clean360_urls()[: args.libritts_shards]
        ]
        process_parquet_source("libritts_en", "libritts_en", specs)

    # 2b. Emilia-YODAS EN ScribeEvents (EN spontaneous conversational + vocal tags)
    if args.en_scribe_shards > 0:
        specs = [
            (url, raw_dir / f"en_scribe_{i:03d}.parquet")
            for i, (_, url) in enumerate(
                list_hf_parquet_urls("TTS-AGI/EN_Emilia_Yodas_ScribeEvents", "data")[: args.en_scribe_shards]
            )
        ]
        process_parquet_source("en_scribe", "en_scribe", specs)

    # 3. Genshin-ZH (ZH anime studio)
    if args.genshin_shards > 0:
        specs = [
            (url, raw_dir / f"genshin_zh_{i}.parquet")
            for i, (_, url) in enumerate(
                list_hf_parquet_urls("hanamizuki-ai/genshin-voice-v3.5-mandarin", "data")[: args.genshin_shards]
            )
        ]
        process_parquet_source("genshin_zh", "genshin_zh", specs)

    # 4. Emilia-ZH (ZH diverse conversational)
    if args.emilia_shards > 0:
        specs = [
            (url, raw_dir / f"emilia_zh_{i}.parquet")
            for i, (_, url) in enumerate(
                list_hf_parquet_urls("Closed-TTS/Emilia-ZH", "data")[: args.emilia_shards]
            )
        ]
        process_parquet_source("emilia_zh", "emilia_zh", specs)

    # 5. AzurLane JP (JA anime studio, downloaded by whole tar shard -> local seek!)
    if args.azl_jp_clips > 0:
        by_shard = query_azurlane_jp_by_shard(Path(args.azl_sqlite), max_clips=args.azl_jp_clips)
        shard_list = sorted(by_shard.items())
        azl_dir = raw_dir / "azl_tars"
        azl_dir.mkdir(parents=True, exist_ok=True)
        print(f"=== Source azl_jp: {len(shard_list)} tar shards ({sum(len(v) for _, v in shard_list)} clips) ===", flush=True)
        tar_batch = 10
        for batch_i in range(0, len(shard_list), tar_batch):
            sub = shard_list[batch_i : batch_i + tar_batch]
            chunk_name = f"azl_jp_c{batch_i // tar_batch:02d}"
            done_jsonl = work / "chunks" / f"{chunk_name}.done.jsonl"
            done_meta = work / "chunks" / f"{chunk_name}.done.json"
            if done_jsonl.exists() and done_meta.exists():
                meta = json.loads(done_meta.read_text(encoding="utf-8"))
                print(f"  [resume] skipping {chunk_name}: {meta['written']} clips ({meta['hours']}h)", flush=True)
                all_chunk_metas.append(meta)
                continue
            items: list[dict[str, Any]] = []
            for shard_path, rows in sub:
                url = "https://huggingface.co/datasets/Moear/AzurLane-Voice-20261118/resolve/main/" + shard_path
                dst = azl_dir / Path(shard_path).name
                t0 = time.time()
                existed = dst.exists() and dst.stat().st_size > 10000
                download_parallel(url, dst, n_workers=12, chunk_mb=8)
                if not existed:
                    print(f"    dl {dst.name} ({dst.stat().st_size/1e6:.1f} MB) in {time.time()-t0:.1f}s", flush=True)
                items.extend(extract_azl_items_from_local_tar(dst, rows))
            meta = encode_chunk_resumable(chunk_name, items, gpu_ids, work, lat_dir)
            all_chunk_metas.append(meta)

    # 5b. Emilia-YODAS JA 266h (JA real-world male+female spontaneous conversation + Scribe transcripts)
    if args.ja_emilia_shards > 0:
        specs = [
            (url, raw_dir / f"ja_emilia_{i}.parquet")
            for i, (_, url) in enumerate(
                list_hf_parquet_urls("MrDragonFox/JA_Emilia_Yodas_266h", "data")[: args.ja_emilia_shards]
            )
        ]
        process_parquet_source("ja_emilia", "ja_emilia", specs)

    # 6. Merge & deterministic shuffle into train_manifest.jsonl
    all_lines: list[str] = []
    for meta in all_chunk_metas:
        p = work / "chunks" / f"{meta['chunk']}.done.jsonl"
        if p.exists():
            with p.open("r", encoding="utf-8") as fin:
                all_lines.extend(line for line in fin if line.strip())
    random.Random(42).shuffle(all_lines)

    final_manifest = work / "train_manifest.jsonl"
    tmp_final = work / "train_manifest.tmp.jsonl"
    with tmp_final.open("w", encoding="utf-8") as fout:
        for line in all_lines:
            fout.write(line if line.endswith("\n") else (line + "\n"))
    tmp_final.rename(final_manifest)

    tot_hours = round(sum(m["hours"] for m in all_chunk_metas), 2)
    lang_totals = {"zh": 0, "ja": 0, "en": 0}
    for m in all_chunk_metas:
        for k, v in m["by_lang"].items():
            lang_totals[k] = lang_totals.get(k, 0) + v
    summary = {
        "manifest": str(final_manifest),
        "total_clips": len(all_lines),
        "total_hours": tot_hours,
        "by_lang": lang_totals,
        "elapsed_sec": round(time.time() - t_all, 1),
        "chunks": all_chunk_metas,
    }
    (work / "dataset_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"=== DATASET COMPLETE in {summary['elapsed_sec']}s: {len(all_lines)} clips ({tot_hours}h) {lang_totals} ===", flush=True)


if __name__ == "__main__":
    main()
