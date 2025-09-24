# -*- coding: utf-8 -*-
"""
ComfyUI Orpheus TTS (local) - Loader + Generator in one file
- Loader: Hugging Face에서 Orpheus LLM(FT/Prod) + SNAC 코덱 로드
- Generator: 텍스트 → LLM이 생성한 <custom_token_*> 시퀀스 → SNAC 디코더로 24kHz waveform 복원
- Comfy Audio 규격으로 반환:
    audio = {
        "samples": 1D float32 torch.Tensor [T],       # SaveAudio용
        "waveform": 2D float32 torch.Tensor [1, T],   # PreviewAudio용
        "sample_rate": 24000
    }

참고:
- Orpheus 토큰을 파싱하고 SNAC로 복원하는 공식 흐름(24kHz)은 Parasail 문서의 cookbook을 기반으로 함.
  https://docs.parasail.io/.../text-to-speech-orpheus (페이지 중 "convert_to_audio" 로직)
"""

import re
from typing import Any, Dict, Tuple, Optional

import numpy as np

try:
    import torch
except Exception:
    torch = None

# 의존 패키지:
#   transformers, huggingface_hub, snac, torch, soundfile(옵션)
try:
    from transformers import AutoTokenizer, AutoModelForCausalLM
except Exception:
    AutoTokenizer = None
    AutoModelForCausalLM = None

try:
    import snac
except Exception:
    snac = None

try:
    import soundfile as sf
except Exception:
    sf = None


DEFAULT_ORPHEUS_MODEL = "canopylabs/orpheus-3b-0.1-ft"  # 또는 "canopylabs/orpheus-tts-0.1-finetune-prod"
DEFAULT_SNAC_MODEL = "hubertsiuzdak/snac_24khz"
DEFAULT_SR = 24000

AUDIO_TOKENS_REGEX = re.compile(r"<custom_token_(\d+)>")


# ----------------- Loader -----------------
class OrpheusLoader:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "orpheus_model": (
                    "STRING",
                    {"default": DEFAULT_ORPHEUS_MODEL, "multiline": False},
                ),
                "snac_model": (
                    "STRING",
                    {"default": DEFAULT_SNAC_MODEL, "multiline": False},
                ),
                "device": (
                    "STRING",
                    {"default": "auto", "multiline": False},  # "cuda", "cpu", "auto"
                ),
                "dtype": (
                    "STRING",
                    {"default": "auto", "multiline": False},  # "float16","bfloat16","float32","auto"
                ),
                "use_auth_token": ("STRING", {"default": "", "multiline": False}),
            }
        }

    RETURN_TYPES = ("ORPHEUS_MODEL",)
    RETURN_NAMES = ("ORPHEUS_MODEL",)
    FUNCTION = "load"
    CATEGORY = "OrpheusTTS"

    def _pick_device(self, preferred: str) -> str:
        if preferred and preferred != "auto":
            return preferred
        if torch is not None and torch.cuda.is_available():
            return "cuda"
        return "cpu"

    def _pick_dtype(self, preferred: str):
        if preferred == "auto":
            if torch is None:
                return None
            return torch.float16 if torch.cuda.is_available() else torch.float32
        if torch is None:
            return None
        m = {
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
        }
        return m.get(preferred.lower(), None)

    def load(self, orpheus_model: str, snac_model: str, device: str, dtype: str, use_auth_token: str):
        if AutoTokenizer is None or AutoModelForCausalLM is None:
            raise Exception("❌ transformers가 설치되어 있지 않습니다. `pip install transformers`")

        if snac is None:
            raise Exception("❌ snac가 설치되어 있지 않습니다. `pip install snac` (WSL이면 git 설치 권장)")

        auth = use_auth_token.strip() or None
        dev = self._pick_device(device)
        dt = self._pick_dtype(dtype)

        # 1) Orpheus LLM 로드
        try:
            tokenizer = AutoTokenizer.from_pretrained(orpheus_model, token=auth)
            model = AutoModelForCausalLM.from_pretrained(
                orpheus_model,
                token=auth,
                torch_dtype=dt if dt is not None else None,
                device_map="auto" if dev == "cuda" else None,
            )
            if dev == "cpu":
                model = model.to("cpu")
        except Exception as e:
            raise Exception(f"❌ Orpheus 모델 로드 실패: {e}")

        # 2) SNAC 디코더 로드 (24kHz)
        try:
            snac_model_obj = snac.SNAC.from_pretrained(snac_model)
        except Exception as e:
            raise Exception(f"❌ SNAC 모델 로드 실패: {e}")

        handle: Dict[str, Any] = {
            "llm": model,
            "tokenizer": tokenizer,
            "snac": snac_model_obj,
            "device": dev,
            "dtype": str(dt) if dt is not None else "auto",
            "sr": DEFAULT_SR,
        }
        return (handle,)


# ----------------- Generator -----------------
class OrpheusGenerate:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "ORPHEUS_MODEL": ("ORPHEUS_MODEL",),
                "text": ("STRING", {"multiline": True, "default": "Hello world."}),
                # Orpheus가 권장하는 보이스 이름들(영문): tara/leah/jess/leo/dan/mia/zac/zoe
                "voice": ("STRING", {"default": "tara"}),
                "max_new_tokens": ("INT", {"default": 1024, "min": 64, "max": 12288, "step": 64}),
                "temperature": ("FLOAT", {"default": 0.6, "min": 0.0, "max": 2.0, "step": 0.05}),
                "top_p": ("FLOAT", {"default": 0.9, "min": 0.0, "max": 1.0, "step": 0.01}),
                "repetition_penalty": ("FLOAT", {"default": 1.1, "min": 1.0, "max": 2.0, "step": 0.05}),
                "output_path": ("STRING", {"default": "ComfyUI/output/orpheus_out.wav"}),
            }
        }

    RETURN_TYPES = ("AUDIO", "STRING")
    RETURN_NAMES = ("audio", "wav_path")
    OUTPUT_NODE = True
    FUNCTION = "generate"
    CATEGORY = "OrpheusTTS"

    # ---- 내부 유틸: tokens → audio (Parasail cookbook 로직을 기반으로) ----
    def _snac_tokens_to_audio(self, audio_ids, snac_model):
        """
        audio_ids: SNAC 코드 인덱스 시퀀스 (list[int])
        snac_model: snac.SNAC.from_pretrained(...) 로드된 객체
        반환: torch.Tensor [1, T] (24kHz mono)
        """
        if torch is None:
            raise RuntimeError("torch가 필요합니다.")
        audio_ids = torch.tensor(audio_ids, dtype=torch.int32).reshape(-1, 7)
        codes_0 = audio_ids[:, 0].unsqueeze(0)
        codes_1 = torch.stack((audio_ids[:, 1], audio_ids[:, 4])).t().flatten().unsqueeze(0)
        codes_2 = (
            torch.stack((audio_ids[:, 2], audio_ids[:, 3], audio_ids[:, 5], audio_ids[:, 6]))
            .t()
            .flatten()
            .unsqueeze(0)
        )
        with torch.inference_mode():
            audio_hat = snac_model.decode([codes_0, codes_1, codes_2])
        # audio_hat: [1, T] float32 (보장)
        return audio_hat

    def _prepare_prompt(self, voice: str, user_text: str) -> str:
        # Parasail 문서의 예시와 같은 프롬프트 틀 (보이스 + 감정태그 허용)
        # https://docs.parasail.io/.../text-to-speech-orpheus
        return f"<custom_token_3><|begin_of_text|>{voice}: {user_text}<|eot_id|><custom_token_4><custom_token_5><custom_token_1>"

    def generate(
        self,
        ORPHEUS_MODEL,
        text: str,
        voice: str,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        repetition_penalty: float,
        output_path: str,
    ):
        if not isinstance(ORPHEUS_MODEL, dict):
            raise ValueError("ORPHEUS_MODEL 핸들을 올바르게 연결하세요 (Loader 출력).")

        model = ORPHEUS_MODEL.get("llm")
        tok = ORPHEUS_MODEL.get("tokenizer")
        snac_model = ORPHEUS_MODEL.get("snac")
        sr = ORPHEUS_MODEL.get("sr", DEFAULT_SR)

        if model is None or tok is None or snac_model is None:
            raise RuntimeError("Loader가 제공한 모델/토크나이저/SNAC이 누락되었습니다.")

        prompt = self._prepare_prompt(voice.strip(), text.strip())

        # 1) LLM으로 토큰 텍스트 생성
        if torch is not None and hasattr(torch, "inference_mode"):
            context = torch.inference_mode()
        else:
            # fallback
            class _nullctx:
                def __enter__(self): pass
                def __exit__(self, *a): pass
            context = _nullctx()

        with context:
            inputs = tok(prompt, return_tensors="pt")
            if next(model.parameters()).device.type == "cuda":
                inputs = {k: v.to(model.device) for k, v in inputs.items()}

            gen_out = model.generate(
                **inputs,
                do_sample=True,
                temperature=float(temperature),
                top_p=float(top_p),
                repetition_penalty=float(repetition_penalty),  # 안정성 위해 1.1 이상 권장
                max_new_tokens=int(max_new_tokens),
                eos_token_id=128258,  # <|eot_id|>로 알려진 종료 토큰 (문서 기준)
                use_cache=True,
            )
            text_out = tok.decode(gen_out[0], skip_special_tokens=False)

        # 2) 생성 텍스트에서 <custom_token_*> 추출 → SNAC 코드 인덱스로 변환
        #    Parasail cookbook의 변환식을 따름:
        #      audio_ids = int(token) - 10 - ((index % 7) * 4096)
        matches = AUDIO_TOKENS_REGEX.findall(text_out)
        if not matches:
            raise RuntimeError("오디오 토큰을 생성하지 못했습니다. (프롬프트/샘플링 파라미터를 조정해 보세요)")

        audio_ids = [
            int(tok_id) - 10 - ((idx % 7) * 4096)
            for idx, tok_id in enumerate(matches)
        ]

        # 3) SNAC decode → waveform [1, T]
        waveform_2d = self._snac_tokens_to_audio(audio_ids, snac_model)  # [1, T], float32 torch
        # SaveAudio 호환을 위한 1D
        waveform_1d = waveform_2d[0].detach().cpu().float().clamp_(-1.0, 1.0)

        audio = {
            "samples": waveform_1d,          # 1D [T]
            "waveform": waveform_2d,         # 2D [1, T]
            "sample_rate": int(sr),          # 24000
        }

        # 4) (옵션) 즉시 파일로 저장해 주고 싶을 때
        if sf is not None:
            try:
                import os
                os.makedirs(os.path.dirname(output_path), exist_ok=True)
                sf.write(output_path, waveform_1d.numpy(), int(sr))
            except Exception:
                pass

        return (audio, output_path)


# ----- ComfyUI registry -----
NODE_CLASS_MAPPINGS = {
    "OrpheusLoader": OrpheusLoader,
    "OrpheusGenerate": OrpheusGenerate,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "OrpheusLoader": "Orpheus Loader (local)",
    "OrpheusGenerate": "Orpheus Generate (local)",
}
