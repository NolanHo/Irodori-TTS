"""5-Judge Automated TTS Evaluation Suite for Irodori-TTS Trilingual Models.

Judges every synthesized sample across 5 independent axes:
  1. Dual-ASR Intelligibility (CER/WER): FunASR SenseVoice-Small (ZH/JA/EN + emotion/events) + Whisper small
  2. Production Quality & Aesthetics: Meta audiobox-aesthetics (PQ, CE, CU, PC)
  3. Cross-Lingual Speaker Similarity: microsoft/wavlm-base-plus-sv cosine similarity vs reference audio
  4. DSP Studio Forensics: true peak, clip%, RMS dB, noise floor dB, 1-4kHz vocal body, 12-20kHz studio air
  5. Audio-MLLM Blind Critic: Qwen2-Audio-7B-Instruct listening directly to rate (1-5):
     fullness, no_distortion (anti-clipping), expressiveness, tag_adherence.

Usage:
  CUDA_VISIBLE_DEVICES=1 python scripts/eval_multijudge.py \
      --models official:/root/irodori_work/checkpoints/v5-Small/model.safetensors \
               v02_def:/root/irodori_work/trilingual_v2/export/model.safetensors \
      --out-dir /root/irodori_work/eval_v3/baseline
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

# Bypass SilentCipher so we measure pure 48 kHz model output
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
    s = strip_annotation_tags(text)
    s = s.lower().strip()
    if lang in ("zh", "ja"):
        # Keep CJK + kana + ASCII alnum, drop punctuation/spaces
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
    crest_db = float(20.0 * np.log10(peak / (rms + 1e-12) + 1e-12))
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
        "crest_db": round(crest_db, 1),
        "floor_db": round(floor_db, 1),
        "b1_4k_db": band_db(1000, 4000),
        "b8_12k_db": band_db(8000, 12000),
        "b12_20k_db": band_db(12000, 20000),
    }


def build_test_suite() -> list[dict[str, Any]]:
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

    return [
        # --- Cross-lingual Seiyuu -> Chinese (with inline & scoped tags!) ---
        {
            "id": "zh_ogura_inline_whisper",
            "lang": "zh",
            "group": "zh_xling",
            "voice": "ogura_yuubari",
            "ref": ref_yuubari,
            "text": "主人早安呀……[sigh]昨天晚上没睡好，<whisper>再陪我多睡五分钟好不好嘛？</whisper>",
        },
        {
            "id": "zh_i19_inline_genki",
            "lang": "zh",
            "group": "zh_xling",
            "voice": "ogura_i19",
            "ref": ref_i19,
            "text": "[cheerful and animated]主人早安喵！今天也要元气满满哦！[giggle]不管遇到什么麻烦，<soft>小猫娘都会一直在你身边陪着你的。</soft>",
        },
        {
            "id": "zh_kugimiya_inline_tsun",
            "lang": "zh",
            "group": "zh_xling",
            "voice": "kugimiya",
            "ref": ref_kugimiya,
            "text": "[excited, animated]哼！才不是特意给你做的草莓蛋糕呢！<soft>只是刚好做多了一点，</soft><emphasis>趁还没凉快尝尝看吧！</emphasis>",
        },
        {
            "id": "zh_sakura_inline_tease",
            "lang": "zh",
            "group": "zh_xling",
            "voice": "sakura",
            "ref": ref_sakura,
            "text": "哎呀指挥官，怎么一直盯着我看呀？[chuckle]难道说……<whisper>你在打什么坏主意吗？</whisper>",
        },
        # --- Same-language Chinese ---
        {
            "id": "zh_same_inline_switch",
            "lang": "zh",
            "group": "zh_same",
            "voice": "ref_zh",
            "ref": ref_zh,
            "text": "今天天气真好，本来打算早点出门的，[sigh]结果一不小心睡过头了！<fast>快点快点，要赶不上啦！</fast>",
        },
        {
            "id": "zh_same_clean",
            "lang": "zh",
            "group": "zh_same",
            "voice": "ref_zh",
            "ref": ref_zh,
            "text": "主人早安呀，今天天气真好，再陪我多睡五分钟好不好嘛？",
        },
        # --- Japanese (for apples-to-apples comparison vs Official v5-Small!) ---
        {
            "id": "ja_i19_inline_act",
            "lang": "ja",
            "group": "ja",
            "voice": "ogura_i19",
            "ref": ref_i19,
            "text": "[cheerful and animated]ご主人様、おはようございますにゃ！[giggle]今日もすっごくいい天気だよ！<soft>ほらほら、早く起きて、一緒に楽しい一日にしようねっ！</soft>",
        },
        {
            "id": "ja_yuubari_inline_whisper",
            "lang": "ja",
            "group": "ja",
            "voice": "ogura_yuubari",
            "ref": ref_yuubari,
            "text": "ねえ、ご主人様……[sigh]もう寝ちゃったの？<whisper>ちょっとだけ、内緒のお話があるんだけどな。</whisper>",
        },
        {
            "id": "ja_kugimiya_clean",
            "lang": "ja",
            "group": "ja",
            "voice": "kugimiya",
            "ref": ref_kugimiya,
            "text": "べ、別にあんたのために作ったわけじゃないんだからね！たまたま余っただけなんだから！",
        },
        # --- English (Same-lang + Cross-lingual Seiyuu) ---
        {
            "id": "en_same_clean",
            "lang": "en",
            "group": "en",
            "voice": "ref_en",
            "ref": ref_en,
            "text": "Good morning! The weather is wonderful today, let us get started.",
        },
        {
            "id": "en_ogura_inline_whisper",
            "lang": "en",
            "group": "en",
            "voice": "ogura_i19",
            "ref": ref_i19,
            "text": "Good morning, Master! [giggle] I waited all morning just for you. <whisper>Come closer, I have a secret to tell you.</whisper>",
        },
        {
            "id": "en_ogura_happy",
            "lang": "en",
            "group": "en",
            "voice": "ogura_yuubari",
            "ref": ref_yuubari,
            "text": "[cheerful and animated]Let us have a wonderful day together! Everything is going to be amazing!",
        },
    ]


class MultiJudgePanel:
    def __init__(self, device: str = "cuda", use_mllm: bool = True) -> None:
        self.device = device
        self.use_mllm = use_mllm
        self._load_judges()

    def _load_judges(self) -> None:
        import whisper
        from audiobox_aesthetics.infer import initialize_predictor
        from funasr import AutoModel as FunASRAutoModel
        from transformers import AutoFeatureExtractor, WavLMForXVector

        print("[judge] Loading Whisper small ...", flush=True)
        self.whisper = whisper.load_model("small", device=self.device)

        print("[judge] Loading FunASR SenseVoiceSmall ...", flush=True)
        sv_dir = str(MODELS_ROOT / "SenseVoiceSmall")
        self.sensevoice = FunASRAutoModel(
            model=sv_dir,
            device=self.device,
            disable_update=True,
            disable_pbar=True,
        )

        print("[judge] Loading Meta audiobox-aesthetics (PQ/CE/CU/PC) ...", flush=True)
        ab_ckpt = str(MODELS_ROOT / "audiobox-aesthetics" / "checkpoint.pt")
        self.audiobox = initialize_predictor(ckpt=ab_ckpt if Path(ab_ckpt).exists() else None)

        print("[judge] Loading WavLM-Base-Plus-SV (Speaker Similarity) ...", flush=True)
        wdir = str(MODELS_ROOT / "wavlm-base-plus-sv")
        self.sv_fe = AutoFeatureExtractor.from_pretrained(wdir)
        self.sv_model = WavLMForXVector.from_pretrained(wdir).to(self.device).eval()
        self._ref_emb_cache: dict[str, torch.Tensor] = {}

        self.qwen_audio = None
        self.qwen_proc = None
        if self.use_mllm:
            qdir = str(MODELS_ROOT / "Qwen2-Audio-7B-Instruct")
            if Path(qdir).exists():
                print("[judge] Loading Qwen2-Audio-7B-Instruct (Blind MLLM Critic) ...", flush=True)
                from transformers import AutoProcessor, Qwen2AudioForConditionalGeneration

                self.qwen_proc = AutoProcessor.from_pretrained(qdir)
                self.qwen_audio = Qwen2AudioForConditionalGeneration.from_pretrained(
                    qdir, torch_dtype=torch.bfloat16, device_map={"": self.device}
                ).eval()

    @torch.inference_mode()
    def _spk_embed(self, wav16: np.ndarray) -> torch.Tensor:
        inp = self.sv_fe(wav16, sampling_rate=16000, return_tensors="pt", padding=True)
        inp = {k: v.to(self.device) for k, v in inp.items()}
        emb = self.sv_model(**inp).embeddings[0]
        return torch.nn.functional.normalize(emb.float(), dim=-1)

    def speaker_similarity(self, ref_path: str, synth_wav16: np.ndarray) -> float:
        if ref_path not in self._ref_emb_cache:
            r_arr, r_sr = sf.read(ref_path)
            if r_arr.ndim > 1:
                r_arr = r_arr.mean(axis=-1)
            r16 = resample_poly(r_arr, 16000, r_sr).astype(np.float32) if r_sr != 16000 else r_arr.astype(np.float32)
            self._ref_emb_cache[ref_path] = self._spk_embed(r16)
        e_syn = self._spk_embed(synth_wav16)
        return round(float(torch.dot(self._ref_emb_cache[ref_path], e_syn).item()), 4)

    @torch.inference_mode()
    def mllm_judge(self, wav16: np.ndarray, target_text: str, lang: str) -> dict[str, Any]:
        if self.qwen_audio is None or self.qwen_proc is None:
            return {}
        prompt_txt = (
            f"You are a strict studio audio mastering & TTS judge. Listen carefully to this {lang.upper()} speech clip.\n"
            f"Intended script (with emotion/delivery tags in [] or <>): {target_text}\n"
            "Rate each metric honestly on a 1.0 to 5.0 scale with 0.1 precision (do NOT copy a default number; penalize any thinness, clipping, mispronunciation, or missed tag):\n"
            "- fullness: vocal warmth, studio richness, body, clear high-frequency air (not thin/muffled)\n"
            "- no_distortion: absence of clipping, crackling, metallic artifacts, or harshness (5.0 = crystal clean)\n"
            "- expressiveness: natural acting, intonation, emotional liveliness\n"
            "- tag_adherence: how faithfully the speaker executes the [] / <> emotion, whisper, laugh, or pace tags\n"
            "Output ONLY compact JSON with keys fullness, no_distortion, expressiveness, tag_adherence, note."
        )
        conversation = [
            {
                "role": "user",
                "content": [
                    {"type": "audio", "audio_url": "placeholder.wav"},
                    {"type": "text", "text": prompt_txt},
                ],
            }
        ]
        text_in = self.qwen_proc.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False)
        inputs = self.qwen_proc(
            text=text_in, audio=[wav16], sampling_rate=16000, return_tensors="pt", padding=True
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        out_ids = self.qwen_audio.generate(**inputs, max_new_tokens=120, do_sample=False)
        gen = self.qwen_proc.batch_decode(
            out_ids[:, inputs["input_ids"].shape[1] :], skip_special_tokens=True
        )[0].strip()
        m = re.search(r"\{.*\}", gen, re.DOTALL)
        if m:
            try:
                return json.loads(m.group(0))
            except Exception:
                pass
        return {"raw": gen[:140]}

    def score_sample(self, wav_path: Path, item: dict[str, Any]) -> dict[str, Any]:
        arr, sr = sf.read(str(wav_path))
        if arr.ndim > 1:
            arr = arr.mean(axis=-1)
        arr = arr.astype(np.float32)
        arr16 = resample_poly(arr, 1, 3).astype(np.float32) if sr == 48000 else resample_poly(arr, 16000, sr).astype(np.float32)

        # 1. DSP forensics
        dsp = dsp_forensics(arr, sr)

        # 2. Whisper ASR
        w_txt = self.whisper.transcribe(arr16, language=item["lang"])["text"].strip()
        w_err = compute_err(item["text"], w_txt, item["lang"])

        # 3. SenseVoice ASR + acoustic emotion/events
        sv_res = self.sensevoice.generate(input=arr16, language=item["lang"], use_itn=False)[0]["text"]
        sv_tags = re.findall(r"<\|([^|]+)\|>", sv_res)
        sv_clean = re.sub(r"<\|[^|]+\|>", "", sv_res).strip()
        sv_err = compute_err(item["text"], sv_clean, item["lang"])

        # 4. Meta audiobox-aesthetics (PQ, CE, CU, PC) via in-memory tensor (avoids torchcodec!)
        ab = self.audiobox.forward([{"path": torch.from_numpy(arr).unsqueeze(0), "sample_rate": int(sr)}])[0]
        ab_scores = {k: round(float(v), 3) for k, v in ab.items()}

        # 5. WavLM-SV speaker similarity
        spk_sim = self.speaker_similarity(item["ref"], arr16)

        # 6. Qwen2-Audio blind MLLM critic
        mllm = self.mllm_judge(arr16, item["text"], item["lang"])

        return {
            "id": item["id"],
            "lang": item["lang"],
            "group": item["group"],
            "voice": item["voice"],
            "wav": wav_path.name,
            "whisper_asr": w_txt,
            "whisper_err%": w_err,
            "sensevoice_asr": sv_clean,
            "sensevoice_err%": sv_err,
            "sensevoice_tags": sv_tags,
            "audiobox": ab_scores,
            "spk_sim": spk_sim,
            "dsp": dsp,
            "mllm": mllm,
        }


def parse_model_spec(spec: str) -> dict[str, Any]:
    """Format: label=ckpt_path[:cfg_text=3.0:cfg_spk=4.0:rescale_k=1.2:rescale_sigma=3.0]"""
    label, rest = spec.split("=", 1)
    parts = rest.split(":")
    ckpt = parts[0]
    opts: dict[str, float] = {}
    for kv in parts[1:]:
        if "=" in kv:
            k, v = kv.split("=", 1)
            opts[k] = float(v)
    return {"label": label, "ckpt": ckpt, "opts": opts}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True, help="label=ckpt[:cfg_text=..:cfg_spk=..:rescale_k=..]")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--no-mllm", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    suite = build_test_suite()
    specs = [parse_model_spec(s) for s in args.models]

    # Phase 1: Synthesize all WAVs per model (keeps VRAM clean!)
    synth_map: dict[str, list[tuple[dict[str, Any], Path]]] = {}
    for sp in specs:
        lbl = sp["label"]
        opts = sp["opts"]
        print(f"\n=== Synthesizing model [{lbl}] ({sp['ckpt']}) opts={opts} ===", flush=True)
        mdir = out_dir / lbl
        mdir.mkdir(parents=True, exist_ok=True)
        rt = InferenceRuntime.from_key(
            RuntimeKey(
                checkpoint=sp["ckpt"],
                model_device="cuda",
                codec_device="cuda",
                model_precision="bf16",
                codec_precision="fp32",
            )
        )
        pairs = []
        for item in suite:
            req = SamplingRequest(
                text=item["text"],
                ref_wav=item["ref"],
                num_steps=40,
                cfg_scale_text=opts.get("cfg_text", 3.0),
                cfg_scale_speaker=opts.get("cfg_spk", 4.0),
                cfg_scale_tag=opts.get("cfg_tag", 5.0),
                rescale_k=opts.get("rescale_k"),
                rescale_sigma=opts.get("rescale_sigma"),
                seed=42,
            )
            res = rt.synthesize(req)
            arr = res.audio.squeeze().cpu().float().numpy()
            wp = mdir / f"{item['id']}.wav"
            sf.write(str(wp), arr, res.sample_rate)
            pairs.append((item, wp))
        synth_map[lbl] = pairs
        del rt
        torch.cuda.empty_cache()

    # Phase 2: Run 5-Judge Panel across all synthesized WAVs
    panel = MultiJudgePanel(device="cuda", use_mllm=not args.no_mllm)
    report: dict[str, Any] = {}
    for lbl, pairs in synth_map.items():
        print(f"\n=== Judging [{lbl}] ({len(pairs)} clips) ===", flush=True)
        rows = []
        for item, wp in pairs:
            sc = panel.score_sample(wp, item)
            rows.append(sc)
            m = sc["mllm"]
            print(
                f"  [{item['id']:25s}] SV_ERR={sc['sensevoice_err%']:5.1f}% W_ERR={sc['whisper_err%']:5.1f}% "
                f"PQ={sc['audiobox'].get('PQ',0):.2f} CE={sc['audiobox'].get('CE',0):.2f} "
                f"SpkSim={sc['spk_sim']:.3f} Peak={sc['dsp']['peak']:.3f} b12_20={sc['dsp']['b12_20k_db']:5.1f}dB "
                f"MLLM(full={m.get('fullness','-')}/clean={m.get('no_distortion','-')}/tag={m.get('tag_adherence','-')})",
                flush=True,
            )
        # Aggregate summary by group and overall
        def agg(subset):
            if not subset:
                return {}
            def mean_of(fn):
                vals = [fn(r) for r in subset if fn(r) is not None]
                return round(float(np.mean(vals)), 3) if vals else None
            return {
                "n": len(subset),
                "sv_err%": mean_of(lambda r: r["sensevoice_err%"]),
                "w_err%": mean_of(lambda r: r["whisper_err%"]),
                "PQ": mean_of(lambda r: r["audiobox"].get("PQ")),
                "CE": mean_of(lambda r: r["audiobox"].get("CE")),
                "CU": mean_of(lambda r: r["audiobox"].get("CU")),
                "spk_sim": mean_of(lambda r: r["spk_sim"]),
                "peak": mean_of(lambda r: r["dsp"]["peak"]),
                "clip%": mean_of(lambda r: r["dsp"]["clip_pct"]),
                "b1_4k_db": mean_of(lambda r: r["dsp"]["b1_4k_db"]),
                "b12_20k_db": mean_of(lambda r: r["dsp"]["b12_20k_db"]),
                "mllm_fullness": mean_of(lambda r: r["mllm"].get("fullness") if isinstance(r["mllm"].get("fullness"), (int, float)) else None),
                "mllm_clean": mean_of(lambda r: r["mllm"].get("no_distortion") if isinstance(r["mllm"].get("no_distortion"), (int, float)) else None),
                "mllm_expr": mean_of(lambda r: r["mllm"].get("expressiveness") if isinstance(r["mllm"].get("expressiveness"), (int, float)) else None),
                "mllm_tag": mean_of(lambda r: r["mllm"].get("tag_adherence") if isinstance(r["mllm"].get("tag_adherence"), (int, float)) else None),
            }

        summary = {
            "overall": agg(rows),
            "zh_xling": agg([r for r in rows if r["group"] == "zh_xling"]),
            "zh_same": agg([r for r in rows if r["group"] == "zh_same"]),
            "ja": agg([r for r in rows if r["group"] == "ja"]),
            "en": agg([r for r in rows if r["group"] == "en"]),
        }
        report[lbl] = {"summary": summary, "samples": rows}

    out_json = out_dir / "multijudge_report.json"
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n================ MULTI-JUDGE SUMMARY ================", flush=True)
    for grp in ("overall", "zh_xling", "ja", "en"):
        print(f"\n--- Group: {grp} ---", flush=True)
        for lbl, data in report.items():
            s = data["summary"].get(grp, {})
            print(
                f"  {lbl:16s} | SV_ERR={s.get('sv_err%')}% W_ERR={s.get('w_err%')}% | "
                f"PQ={s.get('PQ')} CE={s.get('CE')} | SpkSim={s.get('spk_sim')} | "
                f"Peak={s.get('peak')} b1_4k={s.get('b1_4k_db')} b12_20k={s.get('b12_20k_db')} | "
                f"MLLM(full={s.get('mllm_fullness')} clean={s.get('mllm_clean')} expr={s.get('mllm_expr')} tag={s.get('mllm_tag')})",
                flush=True,
            )


if __name__ == "__main__":
    main()
