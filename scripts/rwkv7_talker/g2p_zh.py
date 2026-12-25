"""Lightweight deterministic Chinese Pinyin Phoneme (Initial + Final + Tone) G2P frontend (~125 tokens total).

Solves Chinese character sparsity in 25h datasets: every Chinese word decomposes into ~125 shared
phoneme tokens (each seen 5,000-50,000+ times in our 26,421 utterances), giving 0% Chinese OOV.
"""
from __future__ import annotations

import re
from typing import Dict, List

from pypinyin import Style, pinyin

# Canonical fixed vocabulary (never changes across train/eval/deploy)
SPECIALS = ["<pad>", "<bos>", "<eos>", "<unk>", "<sep>"]
PUNCTS = [",", ".", "!", "?", ";", ":", "…", " "]
INITIALS = [
    "I_b", "I_p", "I_m", "I_f", "I_d", "I_t", "I_n", "I_l",
    "I_g", "I_k", "I_h", "I_j", "I_q", "I_x",
    "I_zh", "I_ch", "I_sh", "I_r", "I_z", "I_c", "I_s", "I_y", "I_w", "I_zero",
]
FINALS = [
    "F_a", "F_o", "F_e", "F_i", "F_u", "F_v",
    "F_ai", "F_ei", "F_ui", "F_ao", "F_ou", "F_iu", "F_ie", "F_ve", "F_er",
    "F_an", "F_en", "F_in", "F_un", "F_vn",
    "F_ang", "F_eng", "F_ing", "F_ong",
    "F_ia", "F_iao", "F_ian", "F_iang", "F_iong", "F_io",
    "F_ua", "F_uo", "F_uai", "F_uan", "F_uang", "F_ueng", "F_van", "F_other",
]
TONES = ["T_1", "T_2", "T_3", "T_4", "T_5"]
ASCII_LETTERS = [f"L_{c}" for c in "abcdefghijklmnopqrstuvwxyz"]

VOCAB: List[str] = SPECIALS + PUNCTS + INITIALS + FINALS + TONES + ASCII_LETTERS
TOK2ID: Dict[str, int] = {t: i for i, t in enumerate(VOCAB)}
ID2TOK: Dict[int, str] = {i: t for i, t in enumerate(VOCAB)}
VOCAB_SIZE: int = len(VOCAB)

PUNCT_NORM = {
    "，": ",", "、": ",", "。": ".", "！": "!", "？": "?",
    "；": ";", "：": ":", "……": "…", "—": ",", "–": ",", "-": ",",
}

_CN_DIGITS = "零一二三四五六七八九"
_PCT_RE = re.compile(r"(\d+(?:\.\d+)?)%")
_DEC_RE = re.compile(r"(\d+)\.(\d+)")
_INT_RE = re.compile(r"\d+")


def _int_to_zh(n_str: str) -> str:
    n = int(n_str)
    if n == 0:
        return "零"
    if len(n_str) >= 5 and n_str.startswith("20") and len(n_str) == 4:
        return "".join(_CN_DIGITS[int(c)] for c in n_str)
    if n >= 100000:
        return "".join(_CN_DIGITS[int(c)] for c in n_str)
    units = ["", "十", "百", "千", "万"]
    s = str(n)
    out = []
    zero_flag = False
    for idx, ch in enumerate(s):
        d = int(ch)
        pos = len(s) - 1 - idx
        if d == 0:
            zero_flag = True
        else:
            if zero_flag and out:
                out.append("零")
            zero_flag = False
            if not (d == 1 and pos == 1 and not out):
                out.append(_CN_DIGITS[d])
            out.append(units[pos])
    return "".join(out)


def normalize_numbers_zh(text: str) -> str:
    def _pct(m: re.Match) -> str:
        val = m.group(1)
        if "." in val:
            a, b = val.split(".", 1)
            return "百分之" + _int_to_zh(a) + "点" + "".join(_CN_DIGITS[int(c)] for c in b)
        return "百分之" + _int_to_zh(val)

    def _dec(m: re.Match) -> str:
        return _int_to_zh(m.group(1)) + "点" + "".join(_CN_DIGITS[int(c)] for c in m.group(2))

    text = _PCT_RE.sub(_pct, text)
    text = _DEC_RE.sub(_dec, text)
    text = _INT_RE.sub(lambda m: _int_to_zh(m.group(0)), text)
    return text


def text_to_phoneme_ids(text: str) -> List[int]:
    """Converts Chinese/bilingual text into a flat list of phoneme token IDs (0..VOCAB_SIZE-1)."""
    text = normalize_numbers_zh(text.strip())
    for k, v in PUNCT_NORM.items():
        text = text.replace(k, v)

    ids: List[int] = [TOK2ID["<bos>"]]
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if "\u4e00" <= ch <= "\u9fff":
            # Consume contiguous Chinese span together so pypinyin resolves polyphones in context!
            j = i + 1
            while j < n and "\u4e00" <= text[j] <= "\u9fff":
                j += 1
            span = text[i:j]
            inits = pinyin(span, style=Style.INITIALS, strict=False)
            fins = pinyin(span, style=Style.FINALS_TONE3, strict=False)
            for ini_l, fin_l in zip(inits, fins):
                ini = ini_l[0] if ini_l else ""
                fin_t = fin_l[0] if fin_l else ""
                tone = "5"
                if fin_t and fin_t[-1] in "12345":
                    tone = fin_t[-1]
                    fin = fin_t[:-1]
                else:
                    fin = fin_t
                fin = fin.replace("ü", "v")
                ini_tok = f"I_{ini}" if ini else "I_zero"
                fin_tok = f"F_{fin}" if f"F_{fin}" in TOK2ID else "F_other"
                tone_tok = f"T_{tone}"
                ids.append(TOK2ID.get(ini_tok, TOK2ID["I_zero"]))
                ids.append(TOK2ID[fin_tok])
                ids.append(TOK2ID[tone_tok])
            i = j
        elif ch in TOK2ID:
            if not (ch == " " and ids and ids[-1] == TOK2ID[" "]):
                ids.append(TOK2ID[ch])
            i += 1
        elif "a" <= ch.lower() <= "z":
            ids.append(TOK2ID[f"L_{ch.lower()}"])
            i += 1
        else:
            i += 1
    ids.append(TOK2ID["<eos>"])
    return ids


def text_to_syllable_triples(text: str) -> List[List[int]]:
    """Converts text into compact atomic syllable slots: each slot is [ini_or_tok_id, fin_id, tone_id].

    Every Chinese character becomes ONE atomic slot (3x shorter than flat phonemes, 0% OOV),
    so Cross-Attention always retrieves (Initial + Final + Tone) jointly in one attention lookup.
    """
    text = normalize_numbers_zh(text.strip())
    for k, v in PUNCT_NORM.items():
        text = text.replace(k, v)

    slots: List[List[int]] = [[TOK2ID["<bos>"], 0, 0]]
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if "\u4e00" <= ch <= "\u9fff":
            j = i + 1
            while j < n and "\u4e00" <= text[j] <= "\u9fff":
                j += 1
            span = text[i:j]
            inits = pinyin(span, style=Style.INITIALS, strict=False)
            fins = pinyin(span, style=Style.FINALS_TONE3, strict=False)
            for ini_l, fin_l in zip(inits, fins):
                ini = ini_l[0] if ini_l else ""
                fin_t = fin_l[0] if fin_l else ""
                tone = "5"
                if fin_t and fin_t[-1] in "12345":
                    tone = fin_t[-1]
                    fin = fin_t[:-1]
                else:
                    fin = fin_t
                fin = fin.replace("ü", "v")
                ini_tok = f"I_{ini}" if ini else "I_zero"
                fin_tok = f"F_{fin}" if f"F_{fin}" in TOK2ID else "F_other"
                tone_tok = f"T_{tone}"
                slots.append([
                    TOK2ID.get(ini_tok, TOK2ID["I_zero"]),
                    TOK2ID[fin_tok],
                    TOK2ID[tone_tok],
                ])
            i = j
        elif ch in TOK2ID:
            if not (ch == " " and slots and slots[-1][0] == TOK2ID[" "]):
                slots.append([TOK2ID[ch], 0, 0])
            i += 1
        elif "a" <= ch.lower() <= "z":
            slots.append([TOK2ID[f"L_{ch.lower()}"], 0, 0])
            i += 1
        else:
            i += 1
    slots.append([TOK2ID["<eos>"], 0, 0])
    return slots


def decode_phoneme_ids(ids: List[int]) -> str:
    return " ".join(ID2TOK.get(i, "?") for i in ids)
