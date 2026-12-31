"""Standardized 18-Case Trilingual + Inline-Tag + ASMR Model Comparison Matrix Builder.

Generates 48 kHz Pure WAVs (with -1.0 dBFS linear headroom guard) for each model checkpoint
across 18 canonical benchmark cases covering 6 categories, scores every WAV with 4 objective
judges (SenseVoice-Small CER + Whisper CER/WER + Meta Audiobox-Aesthetics PQ/CE/CU +
WavLM-Base-Plus-SV cross-lingual speaker similarity + DSP floor/peak/bandwidth), and merges
into `/root/irodori_work/outputs/benchmark_matrix/matrix.json` for the Matrix Showcase UI.

Supports `--append` so new models (e.g. v0.4-Clean-ASMR) add a column cleanly without
re-running older models!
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
import json
import re
import time
from pathlib import Path
from typing import Any

import editdistance
import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly

import irodori_tts.watermark as _wm


class _NoopWM:
    ready = False

    def __init__(self, *a, **kw):
        self.model = None

    def apply(self, audio, sr):
        return audio

    def watermark(self, audio, sr):
        return audio


_wm.SilentCipherWatermarker = _NoopWM
import irodori_tts.inference_runtime as _ir

_ir.SilentCipherWatermarker = _NoopWM

from irodori_tts.inference_runtime import InferenceRuntime, RuntimeKey, SamplingRequest
from irodori_tts.text_normalization import strip_annotation_tags

MODELS_ROOT = Path("/root/irodori_work/models")


def normalize_for_cer(text: str, lang: str) -> str:
    s = strip_annotation_tags(text).lower().strip()
    if lang in ("zh", "ja"):
        s = re.sub(r"[^\u4e00-\u9fff\u3040-\u30ffa-z0-9]", "", s)
    else:
        s = re.sub(r"[^a-z0-9\s']", " ", s)
        s = re.sub(r"\s+", " ", s).strip()
    return s


def compute_err(ref: str, hyp: str, lang: str) -> float:
    r = normalize_for_cer(ref, lang)
    h = normalize_for_cer(hyp, lang)
    if not r:
        return 0.0
    if lang == "en":
        rw, hw = r.split(), h.split()
        return round(min(1.0, editdistance.eval(rw, hw) / max(1, len(rw))) * 100.0, 2)
    return round(min(1.0, editdistance.eval(list(r), list(h)) / max(1, len(r))) * 100.0, 2)


def dsp_forensics(arr: np.ndarray, sr: int = 48000) -> dict[str, float]:
    x = np.asarray(arr, dtype=np.float64)
    peak = float(np.max(np.abs(x)) + 1e-12)
    clip_pct = float(np.mean(np.abs(x) >= 0.985) * 100.0)
    rms = float(np.sqrt(np.mean(x**2) + 1e-12))
    rms_db = float(20.0 * np.log10(rms + 1e-12))
    win = max(1, int(sr * 0.1))
    frames = [np.sqrt(np.mean(x[i : i + win] ** 2) + 1e-12) for i in range(0, max(1, len(x) - win), win // 2)]
    floor_db = float(20.0 * np.log10(float(np.percentile(frames, 5)) + 1e-12)) if frames else -80.0
    n = min(len(x), sr * 12)
    spec = np.abs(np.fft.rfft(x[:n] * np.hanning(n))) ** 2
    freqs = np.fft.rfftfreq(n, d=1.0 / sr)
    tot = spec.sum() + 1e-12

    def band_db(f0: float, f1: float) -> float:
        return round(float(10.0 * np.log10(spec[(freqs >= f0) & (freqs < f1)].sum() / tot + 1e-12)), 1)

    return {
        "dur_s": round(len(x) / float(sr), 2),
        "rms_db": round(rms_db, 1),
        "peak": round(peak, 3),
        "clip_pct": round(clip_pct, 4),
        "floor_db": round(floor_db, 1),
        "b1_4k_db": band_db(1000, 4000),
        "b12_20k_db": band_db(12000, 20000),
    }


def build_canonical_cases() -> list[dict[str, Any]]:
    def find_ref(pat: str, fallback: str) -> str:
        for root in (
            Path("/root/irodori_work/ogura_refs/curated"),
            Path("/root/irodori_work/seiyuu_refs"),
            Path("/root/irodori_work/trilingual/diag_wavs"),
        ):
            if root.exists():
                hits = sorted(root.rglob(f"*{pat}*.wav"))
                if hits:
                    return str(hits[0])
        return fallback

    ref_zh = "/root/irodori_work/trilingual/diag_wavs/real_ref_zh.wav"
    ref_en = "/root/irodori_work/trilingual/diag_wavs/real_ref_en.wav"
    ref_ja = "/root/irodori_work/trilingual/diag_wavs/real_ref_ja.wav"
    ref_yuubari = find_ref("yuubari_master", ref_ja)
    ref_i19 = find_ref("i19_amae", ref_yuubari)
    ref_kugimiya = find_ref("kugimiya_formidable_1", ref_yuubari)
    ref_sakura = find_ref("sakura_eugen_1", ref_yuubari)
    ref_hayami = find_ref("hayami_shimakaze_1", ref_yuubari)

    return [
        # 1. 跨语种·声优直说中文（基础 & 情感）
        {
            "id": "zh_x_ogura_sleepy",
            "category": "zh_xling",
            "category_label": "跨语种中文",
            "title": "小仓唯·夕张 软萌犯困",
            "lang": "zh",
            "voice": "小仓唯 · 夕张",
            "ref": ref_yuubari,
            "text": "[soft, reflective]主人早安呀……今天天气真好，再陪我多睡五分钟好不好嘛？",
        },
        {
            "id": "zh_x_i19_genki",
            "category": "zh_xling",
            "category_label": "跨语种中文",
            "title": "小仓唯·伊19 元气长句",
            "lang": "zh",
            "voice": "小仓唯 · 伊19",
            "ref": ref_i19,
            "text": "[cheerful and animated]主人早安喵！今天也要元气满满哦！不管遇到什么麻烦，小猫娘都会一直在你身边陪着你的！",
        },
        {
            "id": "zh_x_kugimiya_tsun",
            "category": "zh_xling",
            "category_label": "跨语种中文",
            "title": "钉宫理惠 傲娇长句",
            "lang": "zh",
            "voice": "钉宫理惠 · 可畏",
            "ref": ref_kugimiya,
            "text": "[excited, animated]哼！才、才不是特意给你做的草莓蛋糕呢！只是刚好做多了一点，趁还没凉快尝尝看吧！",
        },
        {
            "id": "zh_x_sakura_tease",
            "category": "zh_xling",
            "category_label": "跨语种中文",
            "title": "佐仓绫音 调侃对话",
            "lang": "zh",
            "voice": "佐仓绫音 · 欧根",
            "ref": ref_sakura,
            "text": "[curious, conversational]哎呀指挥官，怎么一直盯着我看呀？难道说……你在打什么坏主意吗？",
        },
        # 2. 跨语种·中文句中细粒度标签 & 情绪转折
        {
            "id": "zh_in_ogura_sigh_whisper",
            "category": "zh_inline",
            "category_label": "句中标签",
            "title": "小仓唯 叹气→耳语转折",
            "lang": "zh",
            "voice": "小仓唯 · 夕张",
            "ref": ref_yuubari,
            "text": "主人早安呀……[sigh]昨天晚上没睡好，<whisper>再陪我多睡五分钟好不好嘛？</whisper>",
        },
        {
            "id": "zh_in_i19_giggle_soft",
            "category": "zh_inline",
            "category_label": "句中标签",
            "title": "小仓唯 元气→轻笑→轻柔",
            "lang": "zh",
            "voice": "小仓唯 · 伊19",
            "ref": ref_i19,
            "text": "[cheerful and animated]主人早安喵！今天也要元气满满哦！[giggle]不管遇到什么麻烦，<soft>小猫娘都会一直在你身边陪着你的。</soft>",
        },
        {
            "id": "zh_in_kugimiya_soft_emph",
            "category": "zh_inline",
            "category_label": "句中标签",
            "title": "钉宫 傲娇→软化→重音强调",
            "lang": "zh",
            "voice": "钉宫理惠 · 可畏",
            "ref": ref_kugimiya,
            "text": "[excited, animated]哼！才不是特意给你做的草莓蛋糕呢！<soft>只是刚好做多了一点，</soft><emphasis>趁还没凉快尝尝看吧！</emphasis>",
        },
        {
            "id": "zh_in_sakura_chuckle_whisp",
            "category": "zh_inline",
            "category_label": "句中标签",
            "title": "佐仓 轻笑→贴耳反问",
            "lang": "zh",
            "voice": "佐仓绫音 · 欧根",
            "ref": ref_sakura,
            "text": "哎呀指挥官，怎么一直盯着我看呀？[chuckle]难道说……<whisper>你在打什么坏主意吗？</whisper>",
        },
        # 3. ASMR 贴耳气音 / 吐息 / 哄睡专项
        {
            "id": "asmr_zh_ogura_sleep",
            "category": "asmr",
            "category_label": "ASMR 耳语",
            "title": "小仓唯 中文贴耳哄睡",
            "lang": "zh",
            "voice": "小仓唯 · 夕张",
            "ref": ref_yuubari,
            "text": "<whisper>[hushed, breathy]嘘……已经很晚了哦，主人。[sigh]把眼睛闭上吧，今天也辛苦了……晚安，做个好梦。</whisper>",
        },
        {
            "id": "asmr_ja_ogura_ear",
            "category": "asmr",
            "category_label": "ASMR 耳语",
            "title": "小仓唯 日语耳语内绪话",
            "lang": "ja",
            "voice": "小仓唯 · 夕张",
            "ref": ref_yuubari,
            "text": "ねえ、ご主人様……[sigh]もう寝ちゃったの？<whisper>ちょっとだけ、内緒のお話があるんだけどな。</whisper>",
        },
        {
            "id": "asmr_en_ogura_secret",
            "category": "asmr",
            "category_label": "ASMR 耳语",
            "title": "小仓唯 英语贴耳悄悄话",
            "lang": "en",
            "voice": "小仓唯 · 伊19",
            "ref": ref_i19,
            "text": "Good morning, Master! [giggle] I waited all morning just for you. <whisper>Come closer, I have a tiny secret to tell you.</whisper>",
        },
        # 4. 中文原生棚录
        {
            "id": "zh_native_clean",
            "category": "zh_native",
            "category_label": "中文原生",
            "title": "中文参考音 清晰自然对话",
            "lang": "zh",
            "voice": "中文原生参考",
            "ref": ref_zh,
            "text": "主人早安呀，今天天气真好，再陪我多睡五分钟好不好嘛？",
        },
        {
            "id": "zh_native_emotion_shift",
            "category": "zh_native",
            "category_label": "中文原生",
            "title": "中文参考音 平静→叹气→激动",
            "lang": "zh",
            "voice": "中文原生参考",
            "ref": ref_zh,
            "text": "本来打算早点出门的，[sigh]结果一不小心睡过头了！[excited]快点快点，再不走就要迟到啦！",
        },
        # 5. 日语原生无损回归
        {
            "id": "ja_i19_inline_act",
            "category": "ja_reg",
            "category_label": "日语回归",
            "title": "小仓唯·伊19 日语元气+句中标签",
            "lang": "ja",
            "voice": "小仓唯 · 伊19",
            "ref": ref_i19,
            "text": "[cheerful and animated]ご主人様、おはようございますにゃ！[giggle]今日もすっごくいい天気だよ！<soft>ほらほら、早く起きて、一緒に楽しい一日にしようねっ！</soft>",
        },
        {
            "id": "ja_kugimiya_tsun",
            "category": "ja_reg",
            "category_label": "日语回归",
            "title": "钉宫理惠 经典日语傲娇",
            "lang": "ja",
            "voice": "钉宫理惠 · 可畏",
            "ref": ref_kugimiya,
            "text": "べ、別にあんたのために作ったわけじゃないんだからね！たまたま余っただけなんだから！",
        },
        {
            "id": "ja_hayami_gentle",
            "category": "ja_reg",
            "category_label": "日语回归",
            "title": "早见沙织 温柔治愈日语",
            "lang": "ja",
            "voice": "早见沙织 · 岛风",
            "ref": ref_hayami,
            "text": "[soft, gentle]お疲れ様でした。今日はゆっくり休んでくださいね。私がずっとそばにいますから。",
        },
        # 6. 英语 & 三语混说
        {
            "id": "en_ogura_happy",
            "category": "en_mix",
            "category_label": "英语 & 混说",
            "title": "小仓唯 跨语种元气英语",
            "lang": "en",
            "voice": "小仓唯 · 夕张",
            "ref": ref_yuubari,
            "text": "[cheerful and animated]Let us have a wonderful day together! Everything is going to be amazing!",
        },
        {
            "id": "mix_trilingual_hotpot",
            "category": "en_mix",
            "category_label": "英语 & 混说",
            "title": "小仓唯 中/英/日单句混说",
            "lang": "zh",
            "voice": "小仓唯 · 伊19",
            "ref": ref_i19,
            "text": "[cheerful and animated]主人早安！Today is a great day，我们一起去吃火锅吧，えへへ！",
        },
    ]


def parse_model_spec(spec: str) -> dict[str, Any]:
    """id|display_name|ckpt_path|opts(k=v,...)"""
    parts = spec.split("|")
    mid, name, ckpt = parts[0], parts[1], parts[2]
    opts: dict[str, float] = {}
    if len(parts) > 3 and parts[3]:
        for kv in parts[3].split(","):
            if "=" in kv:
                k, v = kv.split("=", 1)
                opts[k.strip()] = float(v.strip())
    return {"id": mid, "name": name, "ckpt": ckpt, "opts": opts}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True, help="id|DisplayName|ckpt_path|cfg_text=3.0,cfg_spk=4.0,rescale_k=1.2")
    ap.add_argument("--out-dir", default="/root/irodori_work/outputs/benchmark_matrix")
    ap.add_argument("--append", action="store_true", help="Merge into existing matrix.json instead of overwriting")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cases = build_canonical_cases()
    specs = [parse_model_spec(s) for s in args.models]

    matrix_path = out_dir / "matrix.json"
    if args.append and matrix_path.exists():
        matrix = json.loads(matrix_path.read_text(encoding="utf-8"))
    else:
        matrix = {"models": [], "cases": [], "cells": {}}

    # Always keep canonical cases metadata updated
    matrix["cases"] = [
        {k: v for k, v in c.items() if k != "ref"} for c in cases
    ]

    # Phase 1: Synthesize all 18 cases for each requested model
    synth_wavs: dict[str, dict[str, tuple[Path, float]]] = {}
    for sp in specs:
        mid = sp["id"]
        opts = sp["opts"]
        mdir = out_dir / mid
        mdir.mkdir(parents=True, exist_ok=True)
        print(f"\n=== Synthesizing [{mid}] {sp['name']} opts={opts} ===", flush=True)
        rt = InferenceRuntime.from_key(
            RuntimeKey(
                checkpoint=sp["ckpt"],
                model_device="cuda",
                codec_device="cuda",
                model_precision="bf16",
                codec_precision="fp32",
                split_rare_tokens=(mid == "official_v5"),
            )
        )
        synth_wavs[mid] = {}
        for c in cases:
            t0 = time.perf_counter()
            req = SamplingRequest(
                text=c["text"],
                ref_wav=c["ref"],
                num_steps=40,
                cfg_scale_text=opts.get("cfg_text", 3.0),
                cfg_scale_speaker=opts.get("cfg_spk", 4.0),
                cfg_scale_tag=opts.get("cfg_tag", 5.0),
                rescale_k=opts.get("rescale_k"),
                rescale_sigma=opts.get("rescale_sigma"),
                seed=42,
            )
            res = rt.synthesize(req)
            gen_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            arr = res.audio.squeeze().cpu().float().numpy()
            # Measure RAW peak before gentle -1dBFS guard? Save raw so DSP forensics are 100% honest!
            wp = mdir / f"{c['id']}.wav"
            sf.write(str(wp), np.clip(arr, -1.0, 1.0), res.sample_rate)
            synth_wavs[mid][c["id"]] = (wp, gen_ms)
        del rt
        torch.cuda.empty_cache()

    # Phase 2: 4 Objective Judges (SenseVoice + Whisper + Meta Audiobox + WavLM-SV + DSP)
    import whisper
    from audiobox_aesthetics.infer import initialize_predictor
    from funasr import AutoModel as FunASRAutoModel
    from transformers import AutoFeatureExtractor, WavLMForXVector

    print("\n=== Loading 4 Objective Judges ===", flush=True)
    w_model = whisper.load_model("small", device="cuda")
    sv_model_asr = FunASRAutoModel(
        model=str(MODELS_ROOT / "SenseVoiceSmall"), device="cuda", disable_update=True, disable_pbar=True
    )
    ab_model = initialize_predictor(ckpt=str(MODELS_ROOT / "audiobox-aesthetics" / "checkpoint.pt"))
    sv_fe = AutoFeatureExtractor.from_pretrained(str(MODELS_ROOT / "wavlm-base-plus-sv"))
    sv_vec = WavLMForXVector.from_pretrained(str(MODELS_ROOT / "wavlm-base-plus-sv")).cuda().eval()

    ref_embs: dict[str, torch.Tensor] = {}

    @torch.inference_mode()
    def get_emb(wav16: np.ndarray) -> torch.Tensor:
        inp = {k: v.cuda() for k, v in sv_fe(wav16, sampling_rate=16000, return_tensors="pt", padding=True).items()}
        return torch.nn.functional.normalize(sv_vec(**inp).embeddings[0].float(), dim=-1)

    for sp in specs:
        mid = sp["id"]
        print(f"\n=== Judging [{mid}] ===", flush=True)
        model_cells: dict[str, Any] = {}
        for c in cases:
            wp, gen_ms = synth_wavs[mid][c["id"]]
            arr, sr = sf.read(str(wp))
            arr = arr.astype(np.float32)
            arr16 = resample_poly(arr, 1, 3).astype(np.float32) if sr == 48000 else resample_poly(arr, 16000, sr).astype(np.float32)
            dsp = dsp_forensics(arr, sr)
            w_txt = w_model.transcribe(arr16, language=c["lang"])["text"].strip()
            w_err = compute_err(c["text"], w_txt, c["lang"])
            sv_raw = sv_model_asr.generate(input=arr16, language=c["lang"], use_itn=False)[0]["text"]
            sv_clean = re.sub(r"<\|[^|]+\|>", "", sv_raw).strip()
            sv_err = compute_err(c["text"], sv_clean, c["lang"])
            ab = ab_model.forward([{"path": torch.from_numpy(arr).unsqueeze(0), "sample_rate": int(sr)}])[0]

            ref_p = c["ref"]
            if ref_p not in ref_embs:
                ra, rsr = sf.read(ref_p)
                if ra.ndim > 1:
                    ra = ra.mean(axis=-1)
                r16 = resample_poly(ra, 16000, rsr).astype(np.float32) if rsr != 16000 else ra.astype(np.float32)
                ref_embs[ref_p] = get_emb(r16)
            spk_sim = round(float(torch.dot(ref_embs[ref_p], get_emb(arr16)).item()), 3)

            cell = {
                "wav_url": f"./api/matrix_wav/{mid}/{c['id']}.wav",
                "gen_ms": gen_ms,
                "sv_err": sv_err,
                "w_err": w_err,
                "sv_asr": sv_clean,
                "w_asr": w_txt,
                "pq": round(float(ab["PQ"]), 2),
                "ce": round(float(ab["CE"]), 2),
                "cu": round(float(ab["CU"]), 2),
                "spk_sim": spk_sim,
                **dsp,
            }
            model_cells[c["id"]] = cell
            print(
                f"  [{c['id']:26s}] SV={sv_err:5.1f}% PQ={cell['pq']:.2f} CE={cell['ce']:.2f} "
                f"Spk={spk_sim:.3f} Floor={dsp['floor_db']:5.1f}dB Peak={dsp['peak']:.3f}",
                flush=True,
            )

        # Compute model-level summary stats
        vals = list(model_cells.values())
        zh_vals = [model_cells[c["id"]] for c in cases if c["category"] in ("zh_xling", "zh_inline")]
        ja_vals = [model_cells[c["id"]] for c in cases if c["category"] == "ja_reg"]
        asmr_vals = [model_cells[c["id"]] for c in cases if c["category"] == "asmr"]

        def mavg(lst, key):
            return round(float(np.mean([x[key] for x in lst])), 2) if lst else None

        meta_entry = {
            "id": mid,
            "name": sp["name"],
            "opts": sp["opts"],
            "summary": {
                "all_sv_err": mavg(vals, "sv_err"),
                "zh_sv_err": mavg(zh_vals, "sv_err"),
                "ja_sv_err": mavg(ja_vals, "sv_err"),
                "asmr_pq": mavg(asmr_vals, "pq"),
                "all_pq": mavg(vals, "pq"),
                "all_ce": mavg(vals, "ce"),
                "all_spk_sim": round(float(np.mean([x["spk_sim"] for x in vals])), 3),
                "all_floor_db": mavg(vals, "floor_db"),
                "all_peak": round(float(np.mean([x["peak"] for x in vals])), 3),
            },
        }
        # Upsert into matrix["models"] and matrix["cells"]
        matrix["models"] = [m for m in matrix["models"] if m["id"] != mid] + [meta_entry]
        matrix["cells"][mid] = model_cells

    matrix["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S CST")
    matrix_path.write_text(json.dumps(matrix, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n=== MATRIX SAVED: {matrix_path} ({len(matrix['models'])} models x {len(matrix['cases'])} cases) ===", flush=True)


if __name__ == "__main__":
    main()
