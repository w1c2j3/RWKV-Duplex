"""Deterministic Bilingual (Mandarin Pinyin + English Stressed ARPAbet + Code-Switching) G2P Frontend (~215 tokens).

Key features & V3->V4 upgrades:
  1. Mandarin `[Initial I_*, Final F_*, Tone T_1..5]` via `pypinyin` with all V3 audit bugfixes:
     - Fixes `jue/que/xue/yue` (228 common chars) `ue -> F_ve` collapse, plus `j/q/x/y + uan -> F_van`,
       `j/q/x/y + un -> F_vn`, and syllabic nasals `嗯/呣` (`F_n / F_ng / F_m`).
     - Word-aware third-tone sandhi (`T_3 T_3 -> T_2 T_3`), `'不'` sandhi (`T_4 -> T_2` before `T_4`),
       and `'一'` sandhi (`T_1 -> T_2` before `T_4`, `T_1 -> T_4` before `T_1/2/3`).
  2. Context-aware Bilingual Number & Unit Normalization:
     - Numbers in English context normalize to spoken English words (`12` -> `twelve`, `-9 dB` -> `minus nine decibels`,
       `0.4B` -> `zero point four B`, `12Hz` -> `twelve hertz`, `7th` -> `seventh`).
     - Numbers in Chinese context normalize to spoken Mandarin (`12` -> `十二`, `9点05分` -> `九点零五分`,
       `气温-3度` -> `气温负三度`, `2026年` -> `二零二六年`, `99.5%` -> `百分之九十九点五`).
  3. Full English ARPAbet with lexical stress (`0, 1, 2` prefixed with `E_`) + `<wb>` word-boundary token:
     - Uses `g2p_en` automatically when installed,
     - Deterministic acronym / initialism pronunciation (`GPU -> E_JH E_IY1 E_P E_IY1 E_Y E_UW1`, `RWKV`, `TTS`, `LLM`),
     - Built-in core CMU ARPAbet lexicon + optional local US pronunciation dictionary (`lexicon-us-en.txt`) +
       morphological/grapheme-to-ARPAbet rule engine fallback so 100% of English words & OOVs work offline.
"""
from __future__ import annotations

import os
from pathlib import Path
import re
from typing import Dict, List, Optional, Sequence, Tuple

from pypinyin import Style, pinyin as _pypinyin
from pypinyin.seg.mmseg import seg as _mmseg

# ---------------------------------------------------------------------------
# 1. Canonical Fixed Bilingual Phoneme Vocabulary (212 tokens)
# ---------------------------------------------------------------------------

SPECIALS: List[str] = [
    "<pad>",   # 0 (strictly reserved for right-padding)
    "<bos>",   # 1
    "<eos>",   # 2
    "<unk>",   # 3
    "<sep>",   # 4
    "<wb>",    # 5 (explicit word / code-switch boundary token)
    "<zh>",    # 6
    "<en>",    # 7
]

PUNCTS: List[str] = [",", ".", "!", "?", ";", ":", "…", "-", "'", " "]

# 24 Mandarin Initials
INITIALS: List[str] = [
    "I_b", "I_p", "I_m", "I_f", "I_d", "I_t", "I_n", "I_l",
    "I_g", "I_k", "I_h", "I_j", "I_q", "I_x",
    "I_zh", "I_ch", "I_sh", "I_r", "I_z", "I_c", "I_s", "I_y", "I_w", "I_zero",
]

# 41 Mandarin Finals (including F_ve, F_van, F_vn, F_n, F_m, F_ng)
FINALS: List[str] = [
    "F_a", "F_o", "F_e", "F_i", "F_u", "F_v",
    "F_ai", "F_ei", "F_ui", "F_ao", "F_ou", "F_iu", "F_ie", "F_ve", "F_er",
    "F_an", "F_en", "F_in", "F_un", "F_vn",
    "F_ang", "F_eng", "F_ing", "F_ong",
    "F_ia", "F_iao", "F_ian", "F_iang", "F_iong", "F_io",
    "F_ua", "F_uo", "F_uai", "F_uan", "F_uang", "F_ueng", "F_van",
    "F_n", "F_m", "F_ng", "F_other",
]

# 5 Mandarin Lexical Tones
TONES: List[str] = ["T_1", "T_2", "T_3", "T_4", "T_5"]

# 69 Canonical English ARPAbet Phonemes with Lexical Stress (0, 1, 2)
EN_VOWEL_BASES: Tuple[str, ...] = (
    "AA", "AE", "AH", "AO", "AW", "AY", "EH", "ER", "EY", "IH", "IY", "OW", "OY", "UH", "UW",
)
EN_CONSONANTS: Tuple[str, ...] = (
    "B", "CH", "D", "DH", "F", "G", "HH", "JH", "K", "L", "M", "N", "NG",
    "P", "R", "S", "SH", "T", "TH", "V", "W", "Y", "Z", "ZH",
)
EN_ARPABET: List[str] = sorted(
    [f"E_{v}{s}" for v in EN_VOWEL_BASES for s in ("0", "1", "2")]
    + [f"E_{c}" for c in EN_CONSONANTS]
)

# 26 Latin grapheme fallback slots + 10 digits + 4 prosodic emotion tags + 15 prosody/paralinguistic slots = 212 total
ASCII_LETTERS: List[str] = [f"L_{c}" for c in "abcdefghijklmnopqrstuvwxyz"]
DIGIT_TOKENS: List[str] = [f"D_{d}" for d in "0123456789"]
PROSODY_TOKENS: List[str] = [
    "<tone_natural>", "<tone_relaxed>", "<tone_warm>", "<tone_serious>",
    "<pause_short>", "<pause_med>", "<breath>", "<laugh>", "<sigh>",
    "<emph>", "<question_rise>", "<clause_break>", "<quote_l>", "<quote_r>", "<hesitate>",
]

VOCAB: List[str] = (
    SPECIALS
    + PUNCTS
    + INITIALS
    + FINALS
    + TONES
    + EN_ARPABET
    + ASCII_LETTERS
    + DIGIT_TOKENS
    + PROSODY_TOKENS
)
TOK2ID: Dict[str, int] = {t: i for i, t in enumerate(VOCAB)}
ID2TOK: Dict[int, str] = {i: t for i, t in enumerate(VOCAB)}
VOCAB_SIZE: int = len(VOCAB)  # 212 (~215 tokens)

PAD_ID: int = TOK2ID["<pad>"]
BOS_ID: int = TOK2ID["<bos>"]
EOS_ID: int = TOK2ID["<eos>"]
WB_ID: int = TOK2ID["<wb>"]

# ---------------------------------------------------------------------------
# 2. Letter-by-Letter Acronym Table & Built-in Core CMU ARPAbet Dictionary
# ---------------------------------------------------------------------------

LETTER_ARPABET: Dict[str, Tuple[str, ...]] = {
    "A": ("EY1",),
    "B": ("B", "IY1"),
    "C": ("S", "IY1"),
    "D": ("D", "IY1"),
    "E": ("IY1",),
    "F": ("EH1", "F"),
    "G": ("JH", "IY1"),
    "H": ("EY1", "CH"),
    "I": ("AY1",),
    "J": ("JH", "EY1"),
    "K": ("K", "EY1"),
    "L": ("EH1", "L"),
    "M": ("EH1", "M"),
    "N": ("EH1", "N"),
    "O": ("OW1",),
    "P": ("P", "IY1"),
    "Q": ("K", "Y", "UW1"),
    "R": ("AA1", "R"),
    "S": ("EH1", "S"),
    "T": ("T", "IY1"),
    "U": ("Y", "UW1"),
    "V": ("V", "IY1"),
    "W": ("D", "AH1", "B", "AH0", "L", "Y", "UW0"),
    "X": ("EH1", "K", "S"),
    "Y": ("W", "AY1"),
    "Z": ("Z", "IY1"),
}

# Acronyms / initialisms that MUST always be spelled letter-by-letter (even if g2p_en tries to read them as words)
EXPLICIT_ACRONYMS = {
    "AI", "API", "AR", "ARM", "ASR", "AEC", "AMD", "BF", "BPE", "CER", "CFG", "CLI", "CNN", "CPU",
    "CSS", "CTC", "DB", "DDP", "DNS", "DSH", "EN", "EOS", "BOS", "F0", "FP", "FPS", "GB", "GIB",
    "GPU", "GPT", "GTX", "GUI", "HR", "HTML", "HTTP", "HTTPS", "HZ", "KHZ", "MHZ", "GHZ", "ID", "IDE", "IO", "IP",
    "IPC", "KIB", "KL", "LAN", "LFR", "LLM", "LORA", "MLP", "MB", "MIB", "MP", "MSE", "NPU", "NVCC",
    "NVME", "OOD", "OS", "PC", "PCM", "PDF", "PID", "PR", "QA", "QC", "QKV", "QNN", "RGB", "RL",
    "RMS", "RNN", "RTF", "RTX", "RVQ", "SDK", "SDPA", "SFT", "SM", "SQL", "SR", "SSD", "SSH",
    "SSL", "SSRF", "TCP", "TPU", "TTFA", "TTS", "TV", "UDP", "UI", "UK", "URL", "US", "USA",
    "USB", "UTF", "UX", "VAD", "VR", "WS", "WSD", "WKV", "RWKV", "XSS", "ZH",
}

# Pronounceable tech/brand terms & high-frequency conversational English words (CMU ARPAbet)
_CORE_ARPABET_RAW: Dict[str, str] = {
    # Tech & RWKV-SpeechChat domain terms
    "cuda": "K UW1 D AH0",
    "qwen": "K W EH1 N",
    "anime": "AE1 N AH0 M EY2",
    "wifi": "W AY1 F AY2",
    "wi-fi": "W AY1 F AY2",
    "vram": "V IY1 R AE2 M",
    "json": "JH EY1 S AH0 N",
    "wav": "W EY1 V",
    "onnx": "AA1 N IH0 K S",
    "nora": "N AO1 R AH0",
    "muon": "M Y UW1 AA0 N",
    "pinyin": "P IH1 N Y IH2 N",
    "arpabet": "AA1 R P AH0 B EH2 T",
    "bilingual": "B AY0 L IH1 NG G W AH0 L",
    "duplex": "D UW1 P L EH2 K S",
    "latency": "L EY1 T AH0 N S IY0",
    "streaming": "S T R IY1 M IH0 NG",
    "talker": "T AO1 K ER0",
    "thinker": "TH IH1 NG K ER0",
    "arbiter": "AA1 R B AH0 T ER0",
    "backchannel": "B AE1 K CH AE2 N AH0 L",
    "barge": "B AA1 R JH",
    "hertz": "HH ER1 T S",
    "kilohertz": "K IH1 L AH0 HH ER2 T S",
    "millisecond": "M IH1 L AH0 S EH2 K AH0 N D",
    "milliseconds": "M IH1 L AH0 S EH2 K AH0 N D Z",
    "decibel": "D EH1 S AH0 B AH0 L",
    "decibels": "D EH1 S AH0 B AH0 L Z",
    "gigabyte": "G IH1 G AH0 B AY2 T",
    "gigabytes": "G IH1 G AH0 B AY2 T S",
    "gib": "G IH1 G AH0 B AY2 T S",
    "megabyte": "M EH1 G AH0 B AY2 T",
    "megabytes": "M EH1 G AH0 B AY2 T S",
    "mib": "M EH1 G AH0 B AY2 T S",
    "kilobytes": "K IH1 L AH0 B AY2 T S",
    "kib": "K IH1 L AH0 B AY2 T S",
    "blackwell": "B L AE1 K W EH2 L",
    "furina": "F UH0 R IY1 N AH0",
    "furi": "F UH1 R IY0",
    "fontaine": "F AA0 N T EY1 N",
    "epiclese": "EH2 P IH0 K L IY1 Z",
    "liyue": "L IY1 Y W EH2",
    "chengdu": "CH AH2 NG D UW1",
    "chongqing": "CH AO2 NG CH IH1 NG",
    "deepseek": "D IY1 P S IY2 K",
    "pytorch": "P AY1 T AO2 R CH",
    "github": "G IH1 T HH AH2 B",
    "openai": "OW2 P AH0 N EY2 AY1",
    "kafka": "K AA1 F K AH0",
    "zhongli": "JH OW2 NG L IY1",
    "aventurine": "AH0 V EH1 N CH ER0 IH0 N",
    "firefly": "F AY1 ER0 F L AY2",
    "silverwolf": "S IH1 L V ER0 W UH2 L F",
    "mandarin": "M AE1 N D ER0 IH0 N",
    "english": "IH1 NG G L IH0 SH",
    "chinese": "CH AY0 N IY1 Z",
    "dan": "D AE1 N",
    "heng": "HH EH1 NG",
    "opera": "AA1 P ER0 AH0",
    "hydro": "HH AY1 D R OW0",
    "archon": "AA1 R K AA2 N",
    "express": "IH0 K S P R EH1 S",
    "astral": "AE1 S T R AH0 L",
    "recurrence": "R IH0 K ER1 AH0 N S",
    "prosody": "P R AA1 S AH0 D IY0",
    "written": "R IH1 T AH0 N",
    "attention": "AH0 T EH1 N SH AH0 N",
    "drizzle": "D R IH1 Z AH0 L",
    "celsius": "S EH1 L S IY0 AH0 S",
    "degrees": "D IH0 G R IY1 Z",
    # Numbers & Ordinals
    "zero": "Z IH1 R OW0", "oh": "OW1", "one": "W AH1 N", "two": "T UW1", "three": "TH R IY1",
    "four": "F AO1 R", "five": "F AY1 V", "six": "S IH1 K S", "seven": "S EH1 V AH0 N",
    "eight": "EY1 T", "nine": "N AY1 N", "ten": "T EH1 N", "eleven": "IH0 L EH1 V AH0 N",
    "twelve": "T W EH1 L V", "thirteen": "TH ER2 T IY1 N", "fourteen": "F AO2 R T IY1 N",
    "fifteen": "F IH2 F T IY1 N", "sixteen": "S IH2 K S T IY1 N", "seventeen": "S EH2 V AH0 N T IY1 N",
    "eighteen": "EY2 T IY1 N", "nineteen": "N AY2 N T IY1 N", "twenty": "T W EH1 N T IY0",
    "thirty": "TH ER1 T IY0", "forty": "F AO1 R T IY0", "fifty": "F IH1 F T IY0",
    "sixty": "S IH1 K S T IY0", "seventy": "S EH1 V AH0 N T IY0", "eighty": "EY1 T IY0",
    "ninety": "N AY1 N T IY0", "hundred": "HH AH1 N D R AH0 D", "thousand": "TH AW1 Z AH0 N D",
    "million": "M IH1 L Y AH0 N", "billion": "B IH1 L Y AH0 N",
    "first": "F ER1 S T", "second": "S EH1 K AH0 N D", "third": "TH ER1 D", "fourth": "F AO1 R TH",
    "fifth": "F IH1 F TH", "sixth": "S IH1 K S TH", "seventh": "S EH1 V AH0 N TH",
    "eighth": "EY1 T TH", "ninth": "N AY1 N TH", "tenth": "T EH1 N TH",
    "eleventh": "IH0 L EH1 V AH0 N TH", "twelfth": "T W EH1 L F TH", "twentieth": "T W EH1 N T IY0 AH0 TH",
    "point": "P OY1 N T", "percent": "P ER0 S EH1 N T", "minus": "M AY1 N AH0 S", "plus": "P L AH1 S",
    # High-frequency function & conversational words
    "a": "AH0", "an": "AE1 N", "the": "DH AH0", "and": "AE1 N D", "or": "AO1 R", "but": "B AH1 T",
    "if": "IH1 F", "of": "AH1 V", "to": "T UW1", "in": "IH1 N", "on": "AA1 N", "at": "AE1 T",
    "by": "B AY1", "for": "F AO1 R", "with": "W IH1 DH", "from": "F R AH1 M", "into": "IH1 N T UW0",
    "about": "AH0 B AW1 T", "after": "AE1 F T ER0", "before": "B IH0 F AO1 R", "between": "B IH0 T W IY1 N",
    "through": "TH R UW1", "during": "D UH1 R IH0 NG", "without": "W IH0 TH AW1 T", "under": "AH1 N D ER0",
    "over": "OW1 V ER0", "again": "AH0 G EH1 N", "here": "HH IH1 R", "there": "DH EH1 R",
    "where": "W EH1 R", "when": "W EH1 N", "why": "W AY1", "how": "HH AW1", "what": "W AH1 T",
    "which": "W IH1 CH", "who": "HH UW1", "all": "AO1 L", "any": "EH1 N IY0", "both": "B OW1 TH",
    "each": "IY1 CH", "few": "F Y UW1", "more": "M AO1 R", "most": "M OW1 S T", "other": "AH1 DH ER0",
    "some": "S AH1 M", "such": "S AH1 CH", "no": "N OW1", "not": "N AA1 T", "only": "OW1 N L IY0",
    "own": "OW1 N", "same": "S EY1 M", "so": "S OW1", "than": "DH AE1 N", "too": "T UW1",
    "very": "V EH1 R IY0", "just": "JH AH1 S T", "now": "N AW1", "then": "DH EH1 N",
    "i": "AY1", "me": "M IY1", "my": "M AY1", "mine": "M AY1 N", "we": "W IY1", "us": "AH1 S",
    "our": "AW1 ER0", "you": "Y UW1", "your": "Y AO1 R", "yours": "Y AO1 R Z", "he": "HH IY1",
    "him": "HH IH1 M", "his": "HH IH1 Z", "she": "SH IY1", "her": "HH ER1", "it": "IH1 T",
    "its": "IH1 T S", "they": "DH EY1", "them": "DH EH1 M", "their": "DH EH1 R",
    "this": "DH IH1 S", "that": "DH AE1 T", "these": "DH IY1 Z", "those": "DH OW1 Z",
    "am": "AE1 M", "is": "IH1 Z", "are": "AA1 R", "was": "W AA1 Z", "were": "W ER1",
    "be": "B IY1", "been": "B IH1 N", "being": "B IY1 IH0 NG",
    "have": "HH AE1 V", "has": "HH AE1 Z", "had": "HH AE1 D", "having": "HH AE1 V IH0 NG",
    "do": "D UW1", "does": "D AH1 Z", "did": "D IH1 D", "doing": "D UW1 IH0 NG", "done": "D AH1 N",
    "can": "K AE1 N", "could": "K UH1 D", "will": "W IH1 L", "would": "W UH1 D",
    "shall": "SH AE1 L", "should": "SH UH1 D", "may": "M EY1", "might": "M AY1 T", "must": "M AH1 S T",
    # Common contractions
    "i'm": "AY1 M", "i've": "AY1 V", "i'll": "AY1 L", "i'd": "AY1 D",
    "you're": "Y UH1 R", "you've": "Y UW1 V", "you'll": "Y UW1 L", "you'd": "Y UW1 D",
    "he's": "HH IY1 Z", "she's": "SH IY1 Z", "it's": "IH1 T S", "we're": "W IH1 R",
    "we've": "W IY1 V", "we'll": "W IY1 L", "they're": "DH EH1 R", "they've": "DH EY1 V",
    "they'll": "DH EY1 L", "that's": "DH AE1 T S", "there's": "DH EH1 R Z", "here's": "HH IH1 R Z",
    "what's": "W AH1 T S", "who's": "HH UW1 Z", "how's": "HH AW1 Z", "where's": "W EH1 R Z",
    "let's": "L EH1 T S", "don't": "D OW1 N T", "doesn't": "D AH1 Z AH0 N T", "didn't": "D IH1 D AH0 N T",
    "can't": "K AE1 N T", "couldn't": "K UH1 D AH0 N T", "won't": "W OW1 N T",
    "wouldn't": "W UH1 D AH0 N T", "shouldn't": "SH UH1 D AH0 N T", "isn't": "IH1 Z AH0 N T",
    "aren't": "AA1 R AH0 N T", "wasn't": "W AA1 Z AH0 N T", "weren't": "W ER1 AH0 N T",
    "haven't": "HH AE1 V AH0 N T", "hasn't": "HH AE1 Z AH0 N T", "hadn't": "HH AE1 D AH0 N T",
    # Conversational & voice-assistant words
    "hello": "HH AH0 L OW1", "hi": "HH AY1", "hey": "HH EY1", "yeah": "Y AE1", "yes": "Y EH1 S",
    "yep": "Y EH1 P", "nope": "N OW1 P", "okay": "OW2 K EY1", "ok": "OW2 K EY1",
    "uh": "AH1", "um": "AH1 M", "hmm": "HH M", "huh": "HH AH1", "uh-huh": "AH0 HH AH1",
    "gotcha": "G AA1 CH AH0", "sure": "SH UH1 R", "right": "R AY1 T", "well": "W EH1 L",
    "please": "P L IY1 Z", "thanks": "TH AE1 NG K S", "thank": "TH AE1 NG K", "sorry": "S AA1 R IY0",
    "wait": "W EY1 T", "hold": "HH OW1 L D", "repeat": "R IH0 P IY1 T", "stop": "S T AA1 P",
    "full": "F UH1 L", "fast": "F AE1 S T", "real": "R IY1 L", "time": "T AY1 M",
    "test": "T EH1 S T", "testing": "T EH1 S T IH0 NG", "model": "M AA1 D AH0 L",
    "models": "M AA1 D AH0 L Z", "voice": "V OY1 S", "speech": "S P IY1 CH",
    "audio": "AA1 D IY0 OW0", "sound": "S AW1 N D", "system": "S IH1 S T AH0 M",
    "state": "S T EY1 T", "states": "S T EY1 T S", "layer": "L EY1 ER0", "layers": "L EY1 ER0 Z",
    "token": "T OW1 K AH0 N", "tokens": "T OW1 K AH0 N Z", "frame": "F R EY1 M", "frames": "F R EY1 M Z",
    "hidden": "HH IH1 D AH0 N", "teacher": "T IY1 CH ER0", "student": "S T UW1 D AH0 N T",
    "frozen": "F R OW1 Z AH0 N", "studio": "S T UW1 D IY0 OW0", "code": "K OW1 D",
    "codes": "K OW1 D Z", "switch": "S W IH1 CH", "switching": "S W IH1 CH IH0 NG",
    "today": "T AH0 D EY1", "tomorrow": "T AH0 M AA1 R OW2", "weather": "W EH1 DH ER0",
    "march": "M AA1 R CH", "photo": "F OW1 T OW2", "photos": "F OW1 T OW2 Z",
    "camera": "K AE1 M ER0 AH0", "coffee": "K AO1 F IY0", "tea": "T IY1",
    "good": "G UH1 D", "great": "G R EY1 T", "nice": "N AY1 S", "cool": "K UW1 L",
    "warm": "W AO1 R M", "calm": "K AA1 M", "gentle": "JH EH1 N T AH0 L",
    "world": "W ER1 L D", "native": "N EY1 T IH0 V", "natural": "N AE1 CH ER0 AH0 L",
    "character": "K EH1 R AH0 K T ER0", "question": "K W EH1 S CH AH0 N", "answer": "AE1 N S ER0",
    "ready": "R EH1 D IY0", "check": "CH EH1 K", "let": "L EH1 T", "know": "N OW1",
    "think": "TH IH1 NG K", "thought": "TH AO1 T", "actually": "AE1 K CH UW2 AH0 L IY0",
    "because": "B IH0 K AO1 Z", "though": "DH OW1", "although": "AO2 L DH OW1",
    "enough": "IH0 N AH1 F", "listen": "L IH1 S AH0 N", "listening": "L IH1 S AH0 N IH0 NG",
    "speak": "S P IY1 K", "speaking": "S P IY1 K IH0 NG", "chat": "CH AE1 T",
    "chatting": "CH AE1 T IH0 NG", "friend": "F R EH1 N D", "friends": "F R EH1 N D Z",
    "apple": "AE1 P AH0 L", "apples": "AE1 P AH0 L Z", "water": "W AO1 T ER0",
    "music": "M Y UW1 Z IH0 K", "game": "G EY1 M", "games": "G EY1 M Z",
    "version": "V ER1 ZH AH0 N", "stage": "S T EY1 JH", "step": "S T EH1 P",
    "train": "T R EY1 N", "training": "T R EY1 N IH0 NG",
}

CORE_ARPABET: Dict[str, Tuple[str, ...]] = {
    k: tuple(v.split()) for k, v in _CORE_ARPABET_RAW.items()
}

# Normalize rare CMU/TIMIT phoneme variants into our canonical 69 ARPAbet tokens
_ARPABET_ALIAS: Dict[str, str] = {
    "AX": "AH0", "AX0": "AH0", "AX1": "AH1", "AX2": "AH2",
    "AXR": "ER0", "AXR0": "ER0",
    "IX": "IH0", "IX0": "IH0", "IX1": "IH1", "IX2": "IH2",
    "UX": "UW0", "DX": "D", "NX": "N", "Q": "T",
    "EL": "L", "EM": "M", "EN": "N", "HH0": "HH",
}
for _vb in EN_VOWEL_BASES:
    _ARPABET_ALIAS[_vb] = f"{_vb}1"


# ---------------------------------------------------------------------------
# 3. Optional `g2p_en` Backend + Local US Lexicon (`lexicon-us-en.txt`) + Rule Engine
# ---------------------------------------------------------------------------

_G2P_EN_INSTANCE = None
_G2P_EN_CHECKED = False
_US_LEXICON_CACHE: Optional[Dict[str, Tuple[str, ...]]] = None
_US_LEXICON_CHECKED = False

_MISAKI_CONSONANTS: Dict[str, Optional[str]] = {
    "b": "B", "d": "D", "f": "F", "h": "HH", "j": "Y", "k": "K", "l": "L",
    "m": "M", "n": "N", "p": "P", "s": "S", "t": "T", "v": "V", "w": "W",
    "z": "Z", "ð": "DH", "ŋ": "NG", "ɡ": "G", "ɹ": "R", "ɾ": "T", "ʃ": "SH",
    "ʒ": "ZH", "ʔ": None, "ʤ": "JH", "ʧ": "CH", "θ": "TH",
}
_MISAKI_VOWELS: Dict[str, str] = {
    "A": "EY", "I": "AY", "O": "OW", "W": "AW", "Y": "OY",
    "i": "IY", "u": "UW", "æ": "AE", "ɑ": "AA", "ɔ": "AO",
    "ə": "AH", "ᵊ": "AH", "ɛ": "EH", "ɜ": "ER", "ɪ": "IH",
    "ᵻ": "IH", "ʊ": "UH", "ʌ": "AH",
}


def _get_g2p_en():
    """Lazily initializes `g2p_en.G2p()` when installed and offline-functional."""
    global _G2P_EN_INSTANCE, _G2P_EN_CHECKED
    if _G2P_EN_CHECKED:
        return _G2P_EN_INSTANCE
    _G2P_EN_CHECKED = True
    try:
        from g2p_en import G2p  # type: ignore

        inst = G2p()
        # Probe once to verify NLTK resources exist without network error
        probe = inst("testing")
        if probe and any(p.startswith("T") for p in probe):
            _G2P_EN_INSTANCE = inst
    except Exception:
        _G2P_EN_INSTANCE = None
    return _G2P_EN_INSTANCE


# Connected-speech weak forms for English closed-class function words (used when non-prepausal)
_EN_FUNCTION_WEAK_FORMS: Dict[str, Tuple[str, ...]] = {
    "a": ("AH0",),
    "an": ("AH0", "N"),
    "the": ("DH", "AH0"),
    "to": ("T", "AH0"),
    "of": ("AH0", "V"),
    "for": ("F", "ER0"),
    "from": ("F", "R", "AH0", "M"),
    "in": ("IH0", "N"),
    "on": ("AA0", "N"),
    "at": ("AH0", "T"),
    "by": ("B", "AY0"),
    "with": ("W", "IH0", "DH"),
    "into": ("IH0", "N", "T", "UW0"),
    "as": ("AH0", "Z"),
    "than": ("DH", "AH0", "N"),
    "and": ("AH0", "N", "D"),
    "or": ("AO0", "R"),
    "but": ("B", "AH0", "T"),
    "if": ("IH0", "F"),
    "you": ("Y", "UW0"),
    "your": ("Y", "ER0"),
    "me": ("M", "IY0"),
    "my": ("M", "AY0"),
    "he": ("HH", "IY0"),
    "him": ("HH", "IH0", "M"),
    "his": ("HH", "IH0", "Z"),
    "she": ("SH", "IY0"),
    "her": ("HH", "ER0"),
    "it": ("IH0", "T"),
    "its": ("IH0", "T", "S"),
    "it's": ("IH0", "T", "S"),
    "we": ("W", "IY0"),
    "us": ("AH0", "S"),
    "they": ("DH", "EY0"),
    "them": ("DH", "AH0", "M"),
    "their": ("DH", "EH0", "R"),
    "am": ("AH0", "M"),
    "is": ("IH0", "Z"),
    "are": ("ER0",),
    "was": ("W", "AH0", "Z"),
    "were": ("W", "ER0"),
    "be": ("B", "IY0"),
    "been": ("B", "IH0", "N"),
    "have": ("HH", "AH0", "V"),
    "has": ("HH", "AH0", "Z"),
    "had": ("HH", "AH0", "D"),
    "do": ("D", "UW0"),
    "does": ("D", "AH0", "Z"),
    "can": ("K", "AH0", "N"),
    "could": ("K", "UH0", "D"),
    "will": ("W", "IH0", "L"),
    "would": ("W", "UH0", "D"),
    "shall": ("SH", "AH0", "L"),
    "should": ("SH", "UH0", "D"),
    "just": ("JH", "AH0", "S", "T"),
    "some": ("S", "AH0", "M"),
    "i": ("AY2",),
    "i'm": ("AY2", "M"),
}


def _convert_misaki_to_arpabet(syms: Sequence[str], word: str = "") -> Tuple[str, ...]:
    """Converts single-token Misaki/US-IPA pronunciation from `lexicon-us-en.txt` to stressed ARPAbet."""
    out: List[str] = []
    pending_stress = "0"
    n = len(syms)
    i = 0
    while i < n:
        s = syms[i]
        if s == "ˈ":
            pending_stress = "1"
            i += 1
            continue
        if s == "ˌ":
            pending_stress = "2"
            i += 1
            continue
        # Glottalized /t/ before syllabic /n/ (`written: ɹ ˈ ɪ ʔ n -> R IH1 T AH0 N`, `button -> B AH1 T AH0 N`)
        if s == "ʔ":
            if i + 1 < n and syms[i + 1] == "n":
                out.extend(["T", "AH0", "N"])
                i += 2
                continue
            out.append("T")
            i += 1
            continue
        # R-colored vowel fusion: ɜ + ɹ -> ER{stress}; unstressed ə + ɹ (at end or before consonant) -> ER0
        if s == "ɜ":
            st = pending_stress if pending_stress != "0" else "1"
            pending_stress = "0"
            out.append(f"ER{st}")
            if i + 1 < n and syms[i + 1] == "ɹ":
                i += 2
            else:
                i += 1
            continue
        if s in ("ə", "ᵊ") and i + 1 < n and syms[i + 1] == "ɹ":
            next_is_vowel = (i + 2 < n) and (
                syms[i + 2] in _MISAKI_VOWELS or syms[i + 2] in ("ˈ", "ˌ")
            )
            if not next_is_vowel:
                st = pending_stress
                pending_stress = "0"
                out.append(f"ER{st}")
                i += 2
                continue
        if s in _MISAKI_VOWELS:
            vbase = _MISAKI_VOWELS[s]
            if s in ("ə", "ᵊ", "ᵻ") and pending_stress == "0":
                st = "0"
            else:
                st = pending_stress
            pending_stress = "0"
            out.append(f"{vbase}{st}")
            i += 1
            continue
        if s in _MISAKI_CONSONANTS:
            c = _MISAKI_CONSONANTS[s]
            if c is not None:
                out.append(c)
            i += 1
            continue
        i += 1
    # Ensure single-vowel content words receive primary stress 1 (including Misaki `make: m ˌ A k` with `2 -> 1`),
    # without over-stressing weak function words (`as`, `to`, `of`, `for`, `can`).
    vowel_idxs = [idx for idx, ph in enumerate(out) if ph[-1] in "012"]
    if len(vowel_idxs) == 1 and word.lower() not in _EN_FUNCTION_WEAK_FORMS:
        vi = vowel_idxs[0]
        if out[vi][-1] == "2" or (out[vi][-1] == "0" and not out[vi].startswith(("AH0", "ER0"))):
            out[vi] = out[vi][:-1] + "1"
    return tuple(out)


def _get_local_us_lexicon() -> Dict[str, Tuple[str, ...]]:
    """Optional offline US lexicon loader (175k words) if `lexicon-us-en.txt` exists locally."""
    global _US_LEXICON_CACHE, _US_LEXICON_CHECKED
    if _US_LEXICON_CHECKED:
        return _US_LEXICON_CACHE or {}
    _US_LEXICON_CHECKED = True
    root = Path(__file__).resolve().parents[2]
    env_p = os.environ.get("RWKV_EN_LEXICON", "")
    candidates = [
        Path(env_p) if env_p else None,
        root / "models/kokoro-multi-lang-v1_1/lexicon-us-en.txt",
    ]
    for cand in candidates:
        if cand is not None and cand.is_file():
            lex: Dict[str, Tuple[str, ...]] = {}
            try:
                with cand.open("r", encoding="utf-8") as f:
                    for line in f:
                        parts = line.strip().split()
                        if len(parts) >= 2:
                            w = parts[0].lower()
                            if w not in lex:
                                arp = _convert_misaki_to_arpabet(parts[1:], word=w)
                                if arp:
                                    lex[w] = arp
                _US_LEXICON_CACHE = lex
                return lex
            except Exception:
                pass
    _US_LEXICON_CACHE = {}
    return _US_LEXICON_CACHE


def _rule_g2p_english_word(word_low: str) -> Tuple[str, ...]:
    """Deterministic English grapheme-to-ARPAbet fallback for arbitrary OOV words (zero dependencies)."""
    w = re.sub(r"[^a-z]", "", word_low.lower())
    if not w:
        return ()
    # If word has no vowels at all (e.g. consonant initialism 'rtx', 'rwkv', 'llm'), spell letter-by-letter
    if not any(ch in "aeiouy" for ch in w):
        out_ac: List[str] = []
        for ch in w.upper():
            out_ac.extend(LETTER_ARPABET.get(ch, ()))
        return tuple(out_ac)

    # Morphological suffix decomposition against known base words
    known = CORE_ARPABET
    us_lex = _get_local_us_lexicon()

    def _lookup_base(stem: str) -> Optional[Tuple[str, ...]]:
        if stem in known:
            return known[stem]
        if stem in us_lex:
            return us_lex[stem]
        return None

    if len(w) > 3:
        if w.endswith("ing"):
            base = _lookup_base(w[:-3]) or _lookup_base(w[:-3] + "e")
            if base is None and len(w) > 5 and w[-4] == w[-5]:
                base = _lookup_base(w[:-4])
            if base:
                return base + ("IH0", "NG")
        if w.endswith("ly"):
            base = _lookup_base(w[:-2]) or (w.endswith("ily") and _lookup_base(w[:-3] + "y"))
            if base:
                return base + ("L", "IY0")
        if w.endswith("ed"):
            base = _lookup_base(w[:-2]) or _lookup_base(w[:-1])
            if base is None and len(w) > 4 and w[-3] == w[-4]:
                base = _lookup_base(w[:-3])
            if base:
                last = base[-1]
                if last in ("T", "D"):
                    return base + ("IH0", "D")
                if last in ("P", "K", "F", "S", "SH", "CH", "TH"):
                    return base + ("T",)
                return base + ("D",)
        if w.endswith("s") and not w.endswith("ss"):
            base = _lookup_base(w[:-1]) or (w.endswith("es") and _lookup_base(w[:-2]))
            if base is None and w.endswith("ies") and len(w) > 4:
                base = _lookup_base(w[:-3] + "y")
            if base:
                last = base[-1]
                if last in ("S", "Z", "SH", "ZH", "CH", "JH"):
                    return base + ("IH0", "Z")
                if last in ("P", "T", "K", "F", "TH"):
                    return base + ("S",)
                return base + ("Z",)

    # Deterministic phonics scan
    # Detect silent final 'e' (magic-e) lengthening preceding single vowel + single consonant
    magic_e = (
        len(w) >= 4
        and w.endswith("e")
        and w[-2] not in "aeiouy"
        and w[-3] in "aeiou"
        and (len(w) < 5 or w[-4] not in "aeiou")
    )
    end_limit = len(w) - 1 if magic_e else len(w)

    phs: List[str] = []
    vowel_seen = False
    i = 0
    while i < end_limit:
        rem = w[i:]
        stress = "1" if not vowel_seen else "0"
        # Multi-char suffixes & clusters
        if rem.startswith("tion") or rem.startswith("sion"):
            phs.extend(["SH", f"AH{stress}", "N"])
            vowel_seen = True
            i += 4
            continue
        if rem.startswith("ture"):
            phs.extend(["CH", "ER0"])
            vowel_seen = True
            i += 4
            continue
        if rem.startswith("igh"):
            phs.append(f"AY{stress}")
            vowel_seen = True
            i += 3
            continue
        if rem.startswith("tch"):
            phs.append("CH")
            i += 3
            continue
        if rem.startswith("dge"):
            phs.append("JH")
            i += 3
            continue
        # Digraph consonants
        if rem.startswith("ch"):
            phs.append("CH")
            i += 2
            continue
        if rem.startswith("sh"):
            phs.append("SH")
            i += 2
            continue
        if rem.startswith("th"):
            phs.append("TH")
            i += 2
            continue
        if rem.startswith("ph"):
            phs.append("F")
            i += 2
            continue
        if rem.startswith("wh"):
            phs.append("W")
            i += 2
            continue
        if rem.startswith("ck"):
            phs.append("K")
            i += 2
            continue
        if rem.startswith("ng"):
            phs.append("NG")
            i += 2
            continue
        if rem.startswith("qu"):
            phs.extend(["K", "W"])
            i += 2
            continue
        # R-controlled & vowel digraphs
        if rem.startswith(("er", "ir", "ur")) and (i + 2 >= end_limit or w[i + 2] not in "aeiou"):
            phs.append(f"ER{stress}")
            vowel_seen = True
            i += 2
            continue
        if rem.startswith("ar") and (i + 2 >= end_limit or w[i + 2] not in "aeiou"):
            phs.append(f"AA{stress}")
            phs.append("R")
            vowel_seen = True
            i += 2
            continue
        if rem.startswith("or") and (i + 2 >= end_limit or w[i + 2] not in "aeiou"):
            phs.append(f"AO{stress}")
            phs.append("R")
            vowel_seen = True
            i += 2
            continue
        for dg, vph in (
            ("ee", "IY"), ("ea", "IY"), ("oo", "UW"), ("ou", "AW"), ("ow", "OW"),
            ("oi", "OY"), ("oy", "OY"), ("ai", "EY"), ("ay", "EY"), ("au", "AO"),
            ("aw", "AO"), ("oa", "OW"), ("ie", "IY"), ("ei", "EY"), ("ew", "UW"),
        ):
            if rem.startswith(dg):
                phs.append(f"{vph}{stress}")
                vowel_seen = True
                i += 2
                break
        else:
            ch = w[i]
            # Double consonant collapse (e.g. 'll', 'tt', 'ss', 'pp')
            if i + 1 < end_limit and w[i + 1] == ch and ch not in "aeiouy":
                i += 1
                continue
            if ch in "aeiouy":
                if magic_e and i == len(w) - 3:
                    vmap = {"a": "EY", "e": "IY", "i": "AY", "o": "OW", "u": "UW", "y": "AY"}
                elif ch == "y":
                    if i == 0:
                        phs.append("Y")
                        i += 1
                        continue
                    vmap = {"y": "IY" if i == len(w) - 1 else "IH"}
                else:
                    vmap = {"a": "AE", "e": "EH", "i": "IH", "o": "AA", "u": "AH"}
                phs.append(f"{vmap[ch]}{stress}")
                vowel_seen = True
            else:
                if ch == "c":
                    phs.append("S" if (i + 1 < len(w) and w[i + 1] in "eiy") else "K")
                elif ch == "g":
                    phs.append("JH" if (i + 1 < len(w) and w[i + 1] in "eiy") else "G")
                elif ch == "x":
                    phs.extend(["K", "S"])
                elif ch == "j":
                    phs.append("JH")
                elif ch == "h":
                    phs.append("HH")
                else:
                    cmap = {
                        "b": "B", "d": "D", "f": "F", "k": "K", "l": "L", "m": "M",
                        "n": "N", "p": "P", "r": "R", "s": "S", "t": "T", "v": "V",
                        "w": "W", "z": "Z",
                    }
                    if ch in cmap:
                        phs.append(cmap[ch])
            i += 1

    return tuple(phs) if phs else ("AH0",)


def _sanitize_arpabet_seq(raw_seq: Sequence[str]) -> List[str]:
    """Maps raw ARPAbet sequence (`['JH', 'IY1', ...]`) to validated `E_*` tokens in `TOK2ID`."""
    out: List[str] = []
    for p in raw_seq:
        u = p.strip().upper()
        if not u:
            continue
        if u.startswith("E_"):
            u = u[2:]
        u = _ARPABET_ALIAS.get(u, u)
        etok = f"E_{u}"
        if etok in TOK2ID:
            out.append(etok)
    return out


def _is_acronym_token(word: str, all_caps_context: bool = False) -> Tuple[bool, str, bool]:
    """Detects acronyms/initialisms (`GPU`, `GPUs`, `RWKV`, `TTS`, `BPE`).

    Returns `(is_acronym, upper_letters, has_plural_s)`.
    """
    # Plural acronym like 'GPUs', 'LLMs', 'APIs'
    m_pl = re.fullmatch(r"([A-Z]{2,8})s", word)
    if m_pl:
        return True, m_pl.group(1), True

    if not re.fullmatch(r"[A-Z]{2,8}", word):
        return False, "", False

    if word in EXPLICIT_ACRONYMS:
        return True, word, False

    low = word.lower()
    # Pronounceable known tech names written in caps (e.g. CUDA, QWEN, WIFI, ANIME, NORA, MUON)
    if low in ("cuda", "qwen", "wifi", "anime", "nora", "muon", "pinyin"):
        return False, "", False

    # Consonant-only uppercase token (e.g. 'RWKV', 'LSTM', 'GRPO') is always an initialism
    if not any(c in "AEIOUY" for c in word):
        return True, word, False

    # Short 2-4 uppercase letters not in shouted ALL-CAPS sentence and not a core everyday word
    if not all_caps_context and len(word) <= 4 and low not in CORE_ARPABET:
        return True, word, False

    return False, "", False


def english_word_to_arpabet_tokens(word: str, all_caps_context: bool = False) -> List[str]:
    """Converts a single English word or acronym into `['E_...', ...]` stressed ARPAbet tokens."""
    w = word.strip("'")
    if not w:
        return []

    # 1. Explicit single-letter capital (other than pronoun 'I' or article 'A' in normal prose)
    if len(w) == 1 and w.isalpha():
        if w == "I" or w == "i":
            return ["E_AY1"]
        if w == "a" or (w == "A" and not all_caps_context):
            return ["E_AH0"]
        return _sanitize_arpabet_seq(LETTER_ARPABET[w.upper()])

    # 2. Acronym / initialism check FIRST: English nuclear stress (`2-2-...-1`) on the final letter, smooth coarticulation!
    is_ac, letters, plural_s = _is_acronym_token(w, all_caps_context=all_caps_context)
    if is_ac:
        out_ac_toks: List[str] = []
        n_let = len(letters)
        for idx_l, ch in enumerate(letters):
            l_seq = list(LETTER_ARPABET.get(ch, ()))
            if idx_l < n_let - 1:
                l_seq = [(ph[:-1] + "2") if ph[-1:] == "1" else ph for ph in l_seq]
            elif plural_s and l_seq:
                l_seq.append("S" if l_seq[-1] in ("P", "T", "K", "F", "TH") else "Z")
            san_l = _sanitize_arpabet_seq(l_seq)
            if san_l:
                out_ac_toks.extend(san_l)
        return out_ac_toks

    low = w.lower()

    # 3. Domain overrides that standard CMUdict lacks (`qwen`, `cuda`, `wifi`, `rwkv`, etc.)
    if low in (
        "cuda", "qwen", "wifi", "wi-fi", "vram", "onnx", "muon", "pinyin", "arpabet",
        "furina", "furi", "fontaine", "epiclese", "liyue", "chengdu", "chongqing", "deepseek",
        "pytorch", "github", "openai", "gib", "mib", "kib",
        "zhongli", "aventurine", "silverwolf", "uh-huh", "gotcha", "written", "attention",
    ):
        return _sanitize_arpabet_seq(CORE_ARPABET[low])

    # 3b. Mixed-case initialisms like `ChatGPT`, `macOS`, `iOS` (`2-...-1` nuclear stress, 0 intra-word pause!)
    if low == "chatgpt":
        return ["E_CH", "E_AE2", "E_T", "E_JH", "E_IY2", "E_P", "E_IY2", "E_T", "E_IY1"]
    if low == "ios":
        return ["E_AY2", "E_OW2", "E_EH1", "E_S"]
    if low == "macos":
        return ["E_M", "E_AE2", "E_K", "E_OW2", "E_EH1", "E_S"]

    # 4. Hyphenated compound English word (e.g. 'rock-solid', 'crystal-clear', 'front-row': `1 + 2` compound stress)
    if "-" in low:
        parts = [p for p in w.split("-") if p]
        out_h: List[str] = []
        for idx_p, p in enumerate(parts):
            sub_t = english_word_to_arpabet_tokens(p, all_caps_context=all_caps_context)
            if sub_t:
                if idx_p > 0 and any(t.endswith("1") for t in out_h):
                    sub_t = [(t[:-1] + "2") if t.endswith("1") else t for t in sub_t]
                out_h.extend(sub_t)
        return out_h

    # 5. Primary `g2p_en` backend when installed
    g2p = _get_g2p_en()
    if g2p is not None:
        raw = g2p(low)
        toks = _sanitize_arpabet_seq(raw)
        if toks:
            return toks

    # 6. Built-in core CMU ARPAbet lexicon + local 175k US lexicon + deterministic rule engine
    if low in CORE_ARPABET:
        return _sanitize_arpabet_seq(CORE_ARPABET[low])
    us_lex = _get_local_us_lexicon()
    if low in us_lex:
        return _sanitize_arpabet_seq(us_lex[low])
    # Possessive `'s`
    if low.endswith("'s") and len(low) > 2:
        base_toks = english_word_to_arpabet_tokens(w[:-2], all_caps_context=all_caps_context)
        if base_toks:
            last = base_toks[-1][2:]
            if last in ("S", "Z", "SH", "ZH", "CH", "JH"):
                return base_toks + ["E_IH0", "E_Z"]
            if last in ("P", "T", "K", "F", "TH"):
                return base_toks + ["E_S"]
            return base_toks + ["E_Z"]

    return _sanitize_arpabet_seq(_rule_g2p_english_word(low))


# ---------------------------------------------------------------------------
# 4. Context-Aware Bilingual Number & Unit Normalization
# ---------------------------------------------------------------------------

_CN_DIGITS = "零一二三四五六七八九"
_EMO_PREFIX_RE = re.compile(r"^\s*(?:\[(?:自然|轻松|关切|认真)\]|【(?:自然|轻松|关切|认真)】)\s*")

_EN_ONES = (
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
    "seventeen", "eighteen", "nineteen",
)
_EN_TENS = ("", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety")
_EN_ORD_IRREG = {
    1: "first", 2: "second", 3: "third", 5: "fifth", 8: "eighth", 9: "ninth", 12: "twelfth",
}

_CJK_MEASURE_CHARS = set(
    "年月日号点分秒度个位名次遍层步轮句字词条张块元角毛万亿倍成折岁米克斤两天周代路线版级类种项集章页秒钟小时分钟"
)

_UNIT_EN_EXPANSION = {
    "hz": "hertz",
    "khz": "kilohertz",
    "mhz": "megahertz",
    "ghz": "gigahertz",
    "ms": "milliseconds",
    "db": "decibels",
    "gb": "gigabytes",
    "gib": "gigabytes",
    "mb": "megabytes",
    "mib": "megabytes",
    "kb": "kilobytes",
}


def _int_to_en(n_str: str, is_year_ctx: bool = False) -> str:
    if not n_str:
        return ""
    if len(n_str) > 1 and n_str.startswith("0"):
        return " ".join("zero" if c == "0" else _EN_ONES[int(c)] for c in n_str)
    n = int(n_str)
    if n == 0:
        return "zero"
    if is_year_ctx and len(n_str) == 4 and 1900 <= n <= 2099:
        hi, lo = n // 100, n % 100
        if n == 2000:
            return "two thousand"
        if 2001 <= n <= 2009:
            return f"two thousand {_EN_ONES[lo]}"
        if lo == 0:
            return f"{_int_to_en(str(hi))} hundred"
        if lo < 10:
            return f"{_int_to_en(str(hi))} oh {_EN_ONES[lo]}"
        return f"{_int_to_en(str(hi))} {_int_to_en(str(lo))}"
    if len(n_str) > 12:
        return " ".join(_EN_ONES[int(c)] for c in n_str)

    def _under_1000(v: int) -> List[str]:
        parts: List[str] = []
        if v >= 100:
            parts.extend([_EN_ONES[v // 100], "hundred"])
            v %= 100
        if v >= 20:
            parts.append(_EN_TENS[v // 10])
            if v % 10:
                parts.append(_EN_ONES[v % 10])
        elif v > 0:
            parts.append(_EN_ONES[v])
        return parts

    chunks: List[str] = []
    for scale_val, scale_name in ((1_000_000_000, "billion"), (1_000_000, "million"), (1_000, "thousand")):
        if n >= scale_val:
            chunks.extend(_under_1000(n // scale_val))
            chunks.append(scale_name)
            n %= scale_val
    if n > 0:
        chunks.extend(_under_1000(n))
    return " ".join(chunks)


def _ordinal_to_en(n_str: str) -> str:
    n = int(n_str)
    if n <= 0:
        return _int_to_en(n_str)
    base_words = _int_to_en(str(n)).split()
    last_two = n % 100
    last_one = n % 10
    if last_two in _EN_ORD_IRREG:
        base_words[-1] = _EN_ORD_IRREG[last_two]
    elif last_two < 20 and last_one in _EN_ORD_IRREG:
        base_words[-1] = _EN_ORD_IRREG[last_one]
    elif last_two >= 20 and last_one in _EN_ORD_IRREG:
        base_words[-1] = _EN_ORD_IRREG[last_one]
    elif base_words[-1].endswith("y"):
        base_words[-1] = base_words[-1][:-1] + "ieth"
    else:
        base_words[-1] = base_words[-1] + "th"
    return " ".join(base_words)


def _int_to_zh(n_str: str) -> str:
    if len(n_str) > 1 and n_str.startswith("0"):
        return "".join(_CN_DIGITS[int(c)] for c in n_str)
    n = int(n_str)
    if n == 0:
        return "零"
    if len(n_str) >= 9 or (len(n_str) == 4 and 1900 <= n <= 2099):
        return "".join(_CN_DIGITS[int(c)] for c in n_str)

    def _section_under_10000(val: int, leading_section: bool) -> str:
        units = ["", "十", "百", "千"]
        s = str(val)
        out: List[str] = []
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
                if not (leading_section and d == 1 and pos == 1 and not out):
                    out.append(_CN_DIGITS[d])
                out.append(units[pos])
        return "".join(out)

    if n >= 10000:
        wan = n // 10000
        rem = n % 10000
        head = _section_under_10000(wan, leading_section=True) + "万"
        if rem == 0:
            return head
        tail = _section_under_10000(rem, leading_section=False)
        if rem < 1000:
            return head + "零" + tail
        return head + tail
    return _section_under_10000(n, leading_section=True)


def _is_cjk(ch: str) -> bool:
    return "\u4e00" <= ch <= "\u9fff"


def _detect_number_is_english(text: str, start: int, end: int, has_any_cjk: bool) -> bool:
    """Determines whether a numeric span `[start:end]` belongs to English or Mandarin context."""
    if not has_any_cjk:
        return True

    # Inspect nearest non-whitespace character on the right
    r_idx = end
    while r_idx < len(text) and text[r_idx] == " ":
        r_idx += 1
    r_ch = text[r_idx] if r_idx < len(text) else ""

    # Immediate CJK classifier / time / unit character forces Mandarin reading ('12个', '9点05分', '-3度', '2026年')
    if r_ch and r_ch in _CJK_MEASURE_CHARS:
        return False

    # Inspect nearest non-whitespace character on the left
    l_idx = start - 1
    while l_idx >= 0 and text[l_idx] == " ":
        l_idx -= 1
    l_ch = text[l_idx] if l_idx >= 0 else ""

    l_ascii = bool(l_ch and ("A" <= l_ch <= "Z" or "a" <= l_ch <= "z"))
    r_ascii = bool(r_ch and ("A" <= r_ch <= "Z" or "a" <= r_ch <= "z"))
    l_cjk = bool(l_ch and _is_cjk(l_ch))
    r_cjk = bool(r_ch and _is_cjk(r_ch))

    # Attached or adjacent English word on the left (e.g. 'RWKV 7', 'version 12', 'top 50', 'at -9 dB')
    if l_ascii and not r_cjk:
        return True
    if l_ascii and r_cjk and r_ch not in _CJK_MEASURE_CHARS:
        # e.g. "测试 RWKV 7 的效果" -> 'RWKV seven 的效果'
        return True
    if r_ascii and not l_cjk:
        return True
    if l_ascii and r_ascii:
        return True
    return False


_ORDINAL_RE = re.compile(r"(?<![A-Za-z0-9])(\d+)(st|nd|rd|th)(?![A-Za-z0-9])", re.IGNORECASE)
_ALNUM_CHAIN_RE = re.compile(
    r"(?<![A-Za-z0-9])([A-Za-z]{1,8})-?(\d+)([A-Za-z]{1,6}\d+)(?![A-Za-z0-9])"
)
_ALNUM_SPLIT_RE = re.compile(
    r"(?<![A-Za-z0-9])([A-Za-z]{1,8})-?(\d+(?:\.\d+)?)([A-Za-z]{1,6})?(?![A-Za-z0-9])"
)
_NUM_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9])(-?)(\d+(?:\.\d+)?)(?:\s*(%|kHz|khz|MHz|GHz|Hz|hz|ms|dB|db|GiB|GB|MiB|MB|KiB|KB|B(?![a-zA-Z])))?"
)
_BRACKET_NOISE_RE = re.compile(r"\[(?:UNK|unk|PAD|pad|笑|哭|叹气|咳嗽|吸气|换气)\]")


def normalize_bilingual_text(text: str) -> str:
    """Normalizes emotion prefix tags, alphanumeric tech tokens, context-aware numbers, and punctuation."""
    text = _EMO_PREFIX_RE.sub("", text.strip())
    text = _BRACKET_NOISE_RE.sub(" ", text)
    if not text:
        return ""

    # 1. English ordinals ('7th' -> 'seventh', '1st' -> 'first', '12th' -> 'twelfth')
    text = _ORDINAL_RE.sub(lambda m: " " + _ordinal_to_en(m.group(1)) + " ", text)

    # 2. Alphanumeric tech tokens like 'W8A16' -> 'W 8 A 16', 'RTX5090' -> 'RTX 5090', 'RWKV-7' -> 'RWKV 7'
    def _split_alnum(m: re.Match) -> str:
        p1, num, p2 = m.group(1), m.group(2), m.group(3) or ""
        if (num + p2).lower() in _UNIT_EN_EXPANSION:
            return m.group(0)
        if p2:
            if p2.lower() in _UNIT_EN_EXPANSION or p2 == "B":
                return f" {p1} {num}{p2} "
            rest = _ALNUM_SPLIT_RE.sub(lambda m2: f"{m2.group(1)} {m2.group(2)} {m2.group(3) or ''}".strip(), p2)
            return f" {p1} {num} {rest} "
        return f" {p1} {num} "

    text = _ALNUM_CHAIN_RE.sub(lambda m: f" {m.group(1)} {m.group(2)} {m.group(3)} ", text)
    text = _ALNUM_SPLIT_RE.sub(_split_alnum, text)

    has_cjk = any(_is_cjk(c) for c in text)

    # 3. Context-aware number + sign + unit/percent expansion
    def _replace_num(m: re.Match) -> str:
        sign, num_s, suffix = m.group(1), m.group(2), m.group(3) or ""
        start, end = m.start(), m.end()
        # Check whether '-' is a range dash between two numbers ('4-8度') vs negative sign ('气温-3度', 'at -9 dB')
        is_neg = False
        if sign == "-":
            prev_ch = text[start - 1] if start > 0 else ""
            if not prev_ch.isdigit():
                is_neg = True

        # Explicit ASCII tech units ('12Hz', '24kHz', '80ms', '-9dB', '0.4B') default to English if unit attached
        unit_forces_en = suffix.lower() in _UNIT_EN_EXPANSION or suffix == "B"
        use_en = unit_forces_en or _detect_number_is_english(text, start, end, has_cjk)

        if use_en:
            left_ctx = text[max(0, start - 6) : start].lower()
            is_year = ("in " in left_ctx or "year" in left_ctx) and "." not in num_s and not is_neg and not suffix
            parts: List[str] = []
            if is_neg:
                parts.append("minus")
            if "." in num_s:
                ip, fp = num_s.split(".", 1)
                parts.append(_int_to_en(ip))
                parts.append("point")
                parts.extend(_EN_ONES[int(c)] for c in fp)
            else:
                parts.append(_int_to_en(num_s, is_year_ctx=is_year))
            if suffix == "%":
                parts.append("percent")
            elif suffix == "B":
                parts.append("B")
            elif suffix.lower() in _UNIT_EN_EXPANSION:
                parts.append(_UNIT_EN_EXPANSION[suffix.lower()])
            return " " + " ".join(parts) + " "

        # Mandarin reading
        zh_out = ""
        if suffix == "%":
            if "." in num_s:
                ip, fp = num_s.split(".", 1)
                body = _int_to_zh(ip) + "点" + "".join(_CN_DIGITS[int(c)] for c in fp)
            else:
                body = _int_to_zh(num_s)
            zh_out = ("负" if is_neg else "") + "百分之" + body
        elif "." in num_s:
            ip, fp = num_s.split(".", 1)
            zh_out = ("负" if is_neg else "") + _int_to_zh(ip) + "点" + "".join(_CN_DIGITS[int(c)] for c in fp)
        else:
            zh_out = ("负" if is_neg else "") + _int_to_zh(num_s)
        if suffix and suffix != "%":
            zh_out += " " + suffix + " "
        return ("" if ( is_neg or start == 0 or sign != "-" ) else ",") + zh_out

    text = _NUM_TOKEN_RE.sub(_replace_num, text)

    # 4. Normalize punctuation while preserving English intra-word apostrophes ("don't") & hyphens ("Wi-Fi")
    punct_map = {
        "，": ",", "、": ",", "。": ".", "！": "!", "？": "?",
        "；": ";", "：": ":", "……": "…", "—": ",", "–": ",",
        "“": "", "”": "", "\"": "", "《": "", "》": "", "「": "", "」": "", "『": "", "』": "",
        "（": " ", "）": " ", "(": " ", ")": " ",
    }
    for k, v in punct_map.items():
        text = text.replace(k, v)
    text = re.sub(r"(?<![A-Za-z])-|-(?![A-Za-z])", ",", text)
    text = re.sub(r",\s*,+", ",", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


# ---------------------------------------------------------------------------
# 5. Mandarin Pinyin + Obligatory Neutral Tone (`轻声`), Foot-Aware Sandhi & Polyphones
# ---------------------------------------------------------------------------

_OBLIGATORY_NEUTRAL_2ND = {
    "漂亮", "晚上", "早上", "味道", "衣服", "打听", "明白", "舒服", "喜欢", "东西", "地方",
    "先生", "朋友", "故事", "清楚", "聪明", "客气", "厉害", "热闹", "消息", "主意", "招呼",
    "耳朵", "月亮", "太阳", "玻璃", "葡萄", "窗户", "暖和", "便宜", "模糊", "含糊", "迷糊",
    "答应", "告诉", "认识", "知道", "欺负", "商量", "收拾", "伺候", "折腾", "哆嗦", "溜达",
    "对付", "见识", "本事", "规矩", "福气", "脾气", "力气", "运气", "阔气", "秀气", "小气",
    "名气", "风筝", "灯笼", "棉花", "庄稼", "粮食", "烧饼", "馒头", "豆腐", "萝卜", "黄瓜",
    "西瓜", "甜瓜", "芝麻", "核桃", "石榴", "琵琶", "喇叭", "钥匙", "戒指", "首饰", "衣裳",
    "行李", "包袱", "口袋", "脑袋", "头发", "眉毛", "眼睛", "鼻子", "嘴巴", "舌头", "下巴",
    "胳膊", "巴掌", "指甲", "脊梁", "屁股", "女婿", "外甥", "街坊", "邻居", "护士", "大夫",
    "师父", "师傅", "徒弟", "伙计", "妖怪", "神仙", "亲戚", "姑娘", "媳妇", "老婆", "丈人",
    "里边", "外边", "前边", "后边", "上边", "下边", "左边", "右边", "这边", "那边", "旁边",
    "里头", "外头", "前头", "后头", "上头", "下头", "家里", "心里", "手里", "屋里", "城里", "夜里",
}
_KINSHIP_COURTESY_AA = {
    "妈妈", "爸爸", "哥哥", "姐姐", "弟弟", "妹妹", "奶奶", "爷爷", "叔叔", "伯伯",
    "姑姑", "婶婶", "舅舅", "姥姥", "婆婆", "公公", "宝宝", "娃娃", "星星", "猩猩", "谢谢",
}
_NON_NEUTRAL_AA = {
    "慢慢", "天天", "人人", "年年", "月月", "日日", "处处", "家家", "户户", "常常", "刚刚",
    "往往", "偏偏", "渐渐", "纷纷", "恰恰", "明明", "白白", "平平", "安安", "层层", "叠叠",
    "清清", "楚楚", "高高", "兴兴", "快快", "乐乐", "整整", "齐齐", "实实", "在在",
}
_LOCATIVE_NEUTRAL_SHANG = {
    "路上", "桥上", "街上", "身上", "脸上", "手上", "头上", "心上", "山上", "江上", "湖上",
    "海上", "河上", "车上", "船上", "桌上", "床上", "墙上", "地上", "天上", "世上", "嘴上",
    "纸上", "书上", "班上", "会上", "楼上", "院上",
}
_EXPERIENTIAL_NEUTRAL_GUO = {
    "去过", "来过", "看过", "见过", "说过", "听过", "吃过", "喝过", "买过", "去过", "想过", "做过", "问过", "玩过",
}
_COMPOUND_NEUTRAL_DE = {
    "觉得", "记得", "懂得", "值得", "舍得", "认得", "晓得", "显得", "变得", "免得", "懒得", "怪不得", "恨不得", "巴不得",
}
_CLASSIFIER_GE_PREFIX = set("一二两三四五六七八九十半几这那哪每整")
_HANG_NUM_PREFIX = set("一二两三四五六七八九十百千几多单双每")
_XING_RIGHT_CTX = set("走驶人程动为政星业李列云书医")
_DI4_NOUN_LEFT = {
    "土地", "大地", "天地", "草地", "工地", "场地", "基地", "当地", "本地", "外地", "内地",
    "实地", "原地", "平地", "山地", "林地", "湿地", "空地", "圣地", "阵地", "领地", "盆地",
    "高地", "洼地", "荒地", "耕地", "绿地", "墓地", "营地", "驻地", "腹地", "质地", "余地",
}
_DI4_NOUN_RIGHT = set("方区铁图面板球址位步点带盘狱震毯主产基理标平下表壳上")
_DEI3_VERB_RIGHT = set("去听看说想做把让给在用靠花等找赶马先早多加小注记学买吃穿走回拿交付")
_DE5_COMP_RIGHT = set("很真太好快慢多少香早晚远近高久清楚明白漂亮舒服开心高兴干净整齐精彩轻松")
_MANDARIN_PREPOSITIONS = {"比", "把", "被", "给", "往", "向", "在", "从", "和", "与", "跟", "对", "连", "等"}
_PROSODIC_2CHAR_WORDS = {
    # Preposition + pronoun clitic feet & high-frequency disyllabic prosodic words missing from pypinyin's polyphone-only mmseg
    "向你", "给你", "为你", "替你", "跟你", "对你", "比你", "把你", "被你", "陪你",
    "向我", "给我", "为我", "替我", "跟我", "对我", "比我", "把我", "被我", "陪我",
    "还有", "哪些", "哪里", "哪个", "哪怕", "流水", "小桥", "西湖", "上海", "杭州",
    "外滩", "夜景", "散步", "注意", "坚定", "前进", "感受", "纯血", "循环", "语音",
    "对话", "系统", "准备", "出发", "光芒", "清晰", "温暖", "回应", "链路", "显存",
    "双语", "双工", "游戏", "轻松", "通关", "列车", "即将", "启程", "无论", "停顿",
    "中途", "打断", "稳定", "应对", "天气", "周边", "景点", "推荐", "傍晚", "安静",
    "光线", "柔和", "经典", "步行", "灯光", "壮观", "味道", "防风", "外套", "概率",
    "明天", "阴天", "气温", "早晚", "降水", "基本", "不用", "最好", "临时", "改签",
}


def _segment_mandarin_words(span: str) -> List[str]:
    """Deterministic prosodic-foot segmenter combining pypinyin `_mmseg` with obligatory neutral-tone,
    reduplicated `AA`, and core disyllabic Mandarin lexical items (`pypinyin` mmseg alone only stores polyphones)."""
    lex2 = (
        _OBLIGATORY_NEUTRAL_2ND
        | _KINSHIP_COURTESY_AA
        | _NON_NEUTRAL_AA
        | _LOCATIVE_NEUTRAL_SHANG
        | _EXPERIENTIAL_NEUTRAL_GUO
        | _COMPOUND_NEUTRAL_DE
        | _PROSODIC_2CHAR_WORDS
    )
    raw_words = [w for w in _mmseg.cut(span) if w]
    # Re-join 1-char runs produced by polyphone-only `_mmseg` and apply deterministic longest-match over `lex2` + `AA`!
    merged: List[str] = []
    i_w = 0
    while i_w < len(raw_words):
        if len(raw_words[i_w]) > 1:
            merged.append(raw_words[i_w])
            i_w += 1
            continue
        j_w = i_w + 1
        while j_w < len(raw_words) and len(raw_words[j_w]) == 1:
            j_w += 1
        run = "".join(raw_words[i_w:j_w])
        p = 0
        rl = len(run)
        while p < rl:
            if p + 3 <= rl and run[p : p + 3] in _COMPOUND_NEUTRAL_DE:
                merged.append(run[p : p + 3])
                p += 3
            elif p + 2 <= rl and (run[p : p + 2] in lex2 or (run[p] == run[p + 1] and run[p] not in "的了呢吗吧呀啦")):
                merged.append(run[p : p + 2])
                p += 2
            else:
                merged.append(run[p])
                p += 1
        i_w = j_w
    return merged


def _apply_mandarin_prosody_and_sandhi(
    span: str,
    inits: List[List[str]],
    fins: List[List[str]],
) -> Tuple[List[str], List[str], List[str]]:
    """Applies contextual polyphones, obligatory neutral tones (`轻声`), `AA` verb reduplication,
    and prosodic-foot-aware Third-Tone / `'不'` / `'一'` sandhi on `_segment_mandarin_words(span)`."""
    n = len(span)
    ini_out = [(il[0] if il else "") for il in inits]
    fin_out = [(fl[0] if fl else "") for fl in fins]
    words = _segment_mandarin_words(span)
    if n == 0 or len(fin_out) != n or len(ini_out) != n:
        return ini_out, fin_out, words

    def _tone(ft: str) -> str:
        return ft[-1] if (ft and ft[-1] in "12345") else "5"

    def _set_tone(ft: str, nt: str) -> str:
        if ft and ft[-1] in "12345":
            return ft[:-1] + nt
        return (ft + nt) if ft else ft

    # Word boundary table `[(start, end, word)]`
    w_spans: List[Tuple[int, int, str]] = []
    pos = 0
    for w in words:
        wl = len(w)
        if pos + wl <= n:
            w_spans.append((pos, pos + wl, w))
        pos += wl

    # Step A: Contextual polyphone disambiguation (`照片/相片`, numeral+`行`, adverbial `地`, modal/complement `得`)
    for idx_w, (s0, s1, w) in enumerate(w_spans):
        if w in ("照片", "相片") and s1 - s0 == 2:
            ini_out[s0 + 1] = "p"
            fin_out[s0 + 1] = "ian4"
        elif w in _COMPOUND_NEUTRAL_DE:
            ini_out[s1 - 1] = "d"
            fin_out[s1 - 1] = "e5"
        elif w == "地" and s0 > 0:
            nxt_ch = span[s1] if s1 < n else ""
            pair_l = span[max(0, s0 - 1) : s0 + 1]
            prev_w = w_spans[idx_w - 1][2] if idx_w > 0 else ""
            is_abb = s0 >= 2 and span[s0 - 1] == span[s0 - 2]
            if (
                nxt_ch
                and nxt_ch not in _DI4_NOUN_RIGHT
                and pair_l not in _DI4_NOUN_LEFT
                and not span[max(0, s0 - 2) : s0 + 1].endswith(("目的", "所在", "发源", "殖民", "根据", "集散", "栖息"))
                and (len(prev_w) >= 2 or is_abb or span[s0 - 1] in "慢好快轻悄静暗紧渐早深重稳猛严实真")
            ):
                ini_out[s0] = "d"
                fin_out[s0] = "e5"
        elif w == "得":
            prev_ch = span[s0 - 1] if s0 > 0 else ""
            nxt_ch = span[s1] if s1 < n else ""
            nxt_w = w_spans[idx_w + 1][2] if (idx_w + 1 < len(w_spans)) else ""
            if prev_ch != "不" and (nxt_ch in _DEI3_VERB_RIGHT or nxt_w in ("赶紧", "马上", "好好", "注意", "小心")):
                # When preceded by modal adverbs (`不仅/还/就/也/真/总/非/一定/必须`) or clause start -> modal `děi`!
                prev_w = w_spans[idx_w - 1][2] if idx_w > 0 else ""
                if s0 == 0 or prev_ch in "仅还就也真总非定须都只可" or prev_w in ("不仅", "一定", "必须", "还是", "可能"):
                    ini_out[s0] = "d"
                    fin_out[s0] = "ei3"
                elif nxt_ch in _DE5_COMP_RIGHT or nxt_w in _DE5_COMP_RIGHT:
                    ini_out[s0] = "d"
                    fin_out[s0] = "e5"
            elif prev_ch and prev_ch not in "不觉记懂值舍认晓显变免懒" and (nxt_ch in _DE5_COMP_RIGHT or nxt_w in _DE5_COMP_RIGHT):
                ini_out[s0] = "d"
                fin_out[s0] = "e5"

    for k in range(n):
        if span[k] == "行" and k > 0 and span[k - 1] in _HANG_NUM_PREFIX:
            nxt_ch = span[k + 1] if k + 1 < n else ""
            if nxt_ch not in _XING_RIGHT_CTX:
                ini_out[k] = "h"
                fin_out[k] = "ang2"
        elif k + 1 < n and span[k : k + 2] in ("照片", "相片"):
            ini_out[k + 1] = "p"
            fin_out[k + 1] = "ian4"

    # Step B: Pre-sandhi obligatory neutral-tone words (`漂亮/晚上/味道/衣服/打听/明白/舒服/路上/姐姐`)
    # Applied BEFORE T3 sandhi so `晚上 -> wǎn shang (3-5)`, `喜欢 -> xǐ huan (3-5)`, `姐姐 -> jiě jie (3-5)`!
    neutral_pairs = _OBLIGATORY_NEUTRAL_2ND | _KINSHIP_COURTESY_AA | _LOCATIVE_NEUTRAL_SHANG | _EXPERIENTIAL_NEUTRAL_GUO
    for s0, s1, w in w_spans:
        wl = s1 - s0
        if wl == 2 and w in neutral_pairs:
            fin_out[s0 + 1] = _set_tone(fin_out[s0 + 1], "5")
        elif wl == 1 and s0 > 0 and span[s0 - 1 : s0 + 1] in neutral_pairs:
            # Catches `_mmseg` false splits like `[有味] + [道]` in `"很有味道"`, `[不明] + [白]` in `"不明白"`!
            fin_out[s0] = _set_tone(fin_out[s0], "5")
        elif wl >= 3 and span[s1 - 2 : s1] in neutral_pairs and not span[s1 - 2 : s1].startswith(("马", "以", "之", "至", "向")):
            fin_out[s1 - 1] = _set_tone(fin_out[s1 - 1], "5")

    # Step C: Monosyllabic verb reduplication (`走走 -> zóu zou 2-5`, `看看 -> kàn kan 4-5`, `说说 -> shuō shuo 1-5`)
    for s0, s1, w in w_spans:
        if (s1 - s0) == 2 and w[0] == w[1] and w not in _KINSHIP_COURTESY_AA and w not in _NON_NEUTRAL_AA:
            if _tone(fin_out[s0]) == "3":
                fin_out[s0] = _set_tone(fin_out[s0], "2")
            fin_out[s0 + 1] = _set_tone(fin_out[s0 + 1], "5")

    # Catch `路 + 上` / `桥 + 上` even when `_mmseg` segments `[南京路] + [上]` across two tokens!
    for idx_w in range(1, len(w_spans)):
        s0, s1, w = w_spans[idx_w]
        if w == "上" and s0 > 0:
            pair = span[s0 - 1 : s0 + 1]
            if pair in _LOCATIVE_NEUTRAL_SHANG:
                fin_out[s0] = _set_tone(fin_out[s0], "5")

    # Step D1: Within-word Third-Tone sandhi (`你好 -> 2-3`, `早晚 -> 2-3`, `景点 -> 2-3`, `哪里 -> 2-3`)
    for s0, s1, w in w_spans:
        if (s1 - s0) >= 2:
            for k in range(s0, s1 - 1):
                if _tone(fin_out[k]) == "3" and _tone(fin_out[k + 1]) == "3":
                    fin_out[k] = _set_tone(fin_out[k], "2")

    # Step D2: Prosodic-foot-aware cross-word Third-Tone sandhi (evaluated right-to-left so `我很好 -> 3-2-3`, `也很有 -> 3-2-3`,
    # `我想 -> 2-3`, while blocking false cross-foot sandhi on completed >=2-char words like `[上海 4-3]|[晚上]`, `[流水 2-3]|[比]`!)
    for idx_w in range(len(w_spans) - 2, -1, -1):
        s_a0, s_a1, w_a = w_spans[idx_w]
        s_b0, s_b1, w_b = w_spans[idx_w + 1]
        k = s_a1 - 1
        if s_b0 == k + 1 and _tone(fin_out[k]) == "3" and _tone(fin_out[k + 1]) == "3":
            len_a = s_a1 - s_a0
            len_b = s_b1 - s_b0
            if len_a == 1 or (len_b == 1 and w_b not in _MANDARIN_PREPOSITIONS):
                fin_out[k] = _set_tone(fin_out[k], "2")

    # Step D3: `'不'` before T_4 -> T_2, `'一'` sandhi (before T_4 -> T_2, before T_1..3 -> T_4), THEN classifier `-个 -> ge5`!
    digit_set = set("零一二三四五六七八九十百千万第")
    for k in range(n - 1):
        t_cur, t_nxt = _tone(fin_out[k]), _tone(fin_out[k + 1])
        if span[k] == "不" and t_cur == "4" and t_nxt == "4":
            fin_out[k] = _set_tone(fin_out[k], "2")
        elif span[k] == "一" and t_cur == "1":
            prev_is_num = (k > 0 and span[k - 1] in digit_set) or (span[k + 1] in set("二三四五六七八九零十月"))
            if not prev_is_num:
                if t_nxt == "4":
                    fin_out[k] = _set_tone(fin_out[k], "2")
                elif t_nxt in ("1", "2", "3"):
                    fin_out[k] = _set_tone(fin_out[k], "4")

    for k in range(1, n):
        if span[k] == "个" and span[k - 1] in _CLASSIFIER_GE_PREFIX:
            nxt_ch = span[k + 1] if k + 1 < n else ""
            if nxt_ch not in set("人别性体子中"):
                fin_out[k] = _set_tone(fin_out[k], "5")
            elif span[k - 1] in set("一二两三四五六七八九十半几这那哪每整") and span[k - 1 : k + 2] != "个人主":
                # Keep clitic `ge5` in `一个人`, `整个人`, `这个人` (distinct from noun `个人` "individual" when standalone)
                if span[k - 1] != "个" and not (k == 1 and span[:2] == "个人"):
                    fin_out[k] = _set_tone(fin_out[k], "5")

    return ini_out, fin_out, words


def _apply_mandarin_sandhi(span: str, fins: List[List[str]]) -> List[List[str]]:
    """Backward-compatible wrapper returning `[[fin_tone], ...]`."""
    inits = _pypinyin(span, style=Style.INITIALS, strict=False)
    _, fin_out, _ = _apply_mandarin_prosody_and_sandhi(span, inits, fins)
    return [[ft] for ft in fin_out]


_LEXICAL_ER_WORDS = {
    "儿子", "儿童", "儿女", "儿歌", "儿科", "儿戏", "儿孙", "儿媳",
    "女儿", "婴儿", "少儿", "幼儿", "孤儿", "胎儿", "新生儿", "宠儿", "健儿", "男儿",
}


def _detect_erhua_mask(span: str) -> List[bool]:
    """Marks diminutive suffix `儿` (`哪儿`, `玩儿`, `一点儿`, `一会儿`) vs lexical Tone-2 `儿` (`儿子`, `女儿`)."""
    n = len(span)
    is_dim = [False] * n
    if "儿" not in span or n < 2:
        return is_dim
    pos = 0
    for word in _mmseg.cut(span):
        wlen = len(word)
        if "儿" in word and word not in _LEXICAL_ER_WORDS:
            for k in range(pos, min(n, pos + wlen)):
                if span[k] == "儿" and k > 0:
                    is_dim[k] = True
        pos += wlen
    for k in range(1, n):
        if span[k] == "儿" and not is_dim[k]:
            pair_l = span[k - 1 : k + 1]
            pair_r = span[k : min(n, k + 2)]
            if pair_l not in _LEXICAL_ER_WORDS and pair_r not in _LEXICAL_ER_WORDS:
                if span[k - 1] in "哪这那玩点会块天事门花孩味劲弯边头伴歌画串空道面":
                    is_dim[k] = True
    return is_dim


def mandarin_span_to_tokens(span: str, emit_word_wb: bool = False) -> List[str]:
    """Converts a contiguous CJK span into flat `[I_*, F_*, T_*]` Mandarin Pinyin triples."""
    raw_inits = _pypinyin(span, style=Style.INITIALS, strict=False)
    raw_fins = _pypinyin(span, style=Style.FINALS_TONE3, strict=False)
    ini_out, fin_out, words = _apply_mandarin_prosody_and_sandhi(span, raw_inits, raw_fins)
    erhua_dim = _detect_erhua_mask(span)
    word_starts = set()
    if emit_word_wb:
        p_w = 0
        for w in words:
            if p_w > 0:
                word_starts.add(p_w)
            p_w += len(w)
    toks: List[str] = []
    for idx_c, (ini, fin_t) in enumerate(zip(ini_out, fin_out)):
        if idx_c in word_starts:
            toks.append("<wb>")
        tone = "5"
        if fin_t and fin_t[-1] in "12345":
            tone = fin_t[-1]
            fin = fin_t[:-1]
        else:
            fin = fin_t
        fin = fin.replace("ü", "v")
        # Fix ALL palatal `j/q/x/y` + `u/ue/uan/un` and `y` + `e/an` orthographic Pinyin finals:
        if fin == "ue":
            fin = "ve"
        elif ini in ("j", "q", "x", "y") and fin == "u":
            fin = "v"
        elif ini in ("j", "q", "x", "y") and fin == "uan":
            fin = "van"
        elif ini in ("j", "q", "x", "y") and fin == "un":
            fin = "vn"
        elif ini == "y" and fin == "e":
            fin = "ie"
        elif ini == "y" and fin == "an":
            fin = "ian"
        if idx_c < len(erhua_dim) and erhua_dim[idx_c]:
            tone = "5"
        ini_tok = f"I_{ini}" if (ini and f"I_{ini}" in TOK2ID) else "I_zero"
        fin_tok = f"F_{fin}" if f"F_{fin}" in TOK2ID else "F_other"
        tone_tok = f"T_{tone}"
        toks.extend([ini_tok, fin_tok, tone_tok])
    return toks


# ---------------------------------------------------------------------------
# 6. Unified Bilingual + Code-Switching Phoneme Frontend
# ---------------------------------------------------------------------------

_EN_WORD_RE = re.compile(r"[A-Za-z]+(?:['-][A-Za-z]+)*")
_PUNCT_KEEP = {",", ".", "!", "?", ";", ":", "…"}


def _resolve_english_contextual_tokens(
    w: str,
    next_en_word: Optional[str],
    next_is_punct_or_end: bool,
    is_clause_initial: bool,
    all_caps_ctx: bool,
) -> List[str]:
    """Applies connected-speech weak forms to non-prepausal English function words & prenominal stress retraction."""
    if all_caps_ctx:
        return english_word_to_arpabet_tokens(w, all_caps_context=True)
    low = w.lower()
    # Keep strong citation stress when a function word stands right before punctuation/EOS (e.g. "to chat with.", "Yes I can!")
    if not next_is_punct_or_end:
        if low in ("the", "to"):
            nxt_toks = english_word_to_arpabet_tokens(next_en_word, all_caps_context=False) if next_en_word else []
            nxt_vowel = bool(nxt_toks and nxt_toks[0].startswith("E_") and nxt_toks[0][-1:] in ("0", "1", "2"))
            if low == "the":
                return ["E_DH", "E_IY0" if nxt_vowel else "E_AH0"]
            return ["E_T", "E_UW0" if nxt_vowel else "E_AH0"]
        if low in _EN_FUNCTION_WEAK_FORMS:
            return _sanitize_arpabet_seq(_EN_FUNCTION_WEAK_FORMS[low])
        if low == "who" and not is_clause_initial:
            return ["E_HH", "E_UW0"]
        if low == "that" and not is_clause_initial and next_en_word:
            return ["E_DH", "E_AH0", "E_T"]
        if low == "compact" and next_en_word:
            # Avoid `AE2 + AE1` stress clash before stressed head nouns ("compact stack" -> `CÓM-pact STÁCK` `1-0-1`)
            return ["E_K", "E_AA1", "E_M", "E_P", "E_AE0", "E_K", "E_T"]
    return english_word_to_arpabet_tokens(w, all_caps_context=False)


def text_to_phoneme_tokens(text: str, mandarin_word_sep: bool = False) -> List[str]:
    """Converts Mandarin, English, or ZH-EN code-switching text into canonical phoneme token strings."""
    norm = normalize_bilingual_text(text)
    if not norm:
        return ["<bos>", "<eos>"]

    # Detect shouted ALL-CAPS English sentence (>= 3 all-caps words of len >= 3)
    en_words = _EN_WORD_RE.findall(norm)
    caps_long = sum(1 for w in en_words if len(w) >= 3 and w.isupper() and w not in EXPLICIT_ACRONYMS)
    all_caps_ctx = len(en_words) >= 3 and caps_long >= max(2, int(len(en_words) * 0.75))

    # Pre-tokenize into typed spans `('zh'|'en'|'punct', text_piece)` so English words can inspect right-context!
    spans: List[Tuple[str, str]] = []
    i = 0
    n = len(norm)
    while i < n:
        ch = norm[i]
        if _is_cjk(ch):
            j = i + 1
            while j < n and _is_cjk(norm[j]):
                j += 1
            spans.append(("zh", norm[i:j]))
            i = j
        elif "A" <= ch <= "Z" or "a" <= ch <= "z":
            m = _EN_WORD_RE.match(norm, i)
            w = m.group(0) if m else ch
            spans.append(("en", w))
            i += len(w)
        elif ch in _PUNCT_KEEP:
            spans.append(("punct", ch))
            i += 1
        else:
            i += 1

    toks: List[str] = ["<bos>"]
    last_kind = "bos"  # 'bos' | 'zh' | 'en' | 'punct' | 'wb'

    def _maybe_insert_wb(next_kind: str) -> None:
        nonlocal last_kind
        # Emit <wb> between English words and across Mandarin <-> English code-switch boundaries!
        if last_kind == "en" and next_kind in ("en", "zh"):
            toks.append("<wb>")
            last_kind = "wb"
        elif last_kind == "zh" and next_kind == "en":
            toks.append("<wb>")
            last_kind = "wb"

    n_sp = len(spans)
    for idx_s, (kind, piece) in enumerate(spans):
        if kind == "zh":
            _maybe_insert_wb("zh")
            zh_toks = mandarin_span_to_tokens(piece, emit_word_wb=mandarin_word_sep)
            if zh_toks:
                toks.extend(zh_toks)
                last_kind = "zh"
        elif kind == "en":
            prev_kind = spans[idx_s - 1][0] if idx_s > 0 else "bos"
            nxt_kind = spans[idx_s + 1][0] if (idx_s + 1 < n_sp) else "eos"
            nxt_en = spans[idx_s + 1][1] if (nxt_kind == "en") else None
            next_is_punct_or_end = nxt_kind in ("punct", "eos")
            is_clause_initial = prev_kind in ("bos", "punct")
            en_toks = _resolve_english_contextual_tokens(
                piece,
                next_en_word=nxt_en,
                next_is_punct_or_end=next_is_punct_or_end,
                is_clause_initial=is_clause_initial,
                all_caps_ctx=all_caps_ctx,
            )
            if en_toks:
                _maybe_insert_wb("en")
                toks.extend(en_toks)
                last_kind = "en"
        elif kind == "punct":
            if toks and toks[-1] == "<wb>":
                toks.pop()
            if not (toks and toks[-1] == piece):
                toks.append(piece)
                last_kind = "punct"

    if toks and toks[-1] == "<wb>":
        toks.pop()
    toks.append("<eos>")
    return toks


def text_to_phoneme_ids(text: str) -> List[int]:
    """Converts bilingual Mandarin/English/Code-Switching text to phoneme IDs `[BOS_ID, ..., EOS_ID]`."""
    return [TOK2ID.get(t, TOK2ID["<unk>"]) for t in text_to_phoneme_tokens(text)]


# ---------------------------------------------------------------------------
# 7. True Segmental Acoustic Units for Monotonic Duration-Aligned Flow TTS (`V7`)
# ---------------------------------------------------------------------------
# Eliminates ALL three MAS alignment defects while preserving `VOCAB_SIZE == 212`:
#   1. Fuses Mandarin lexical tone `T_1..T_5` simultaneously onto `[I_*, F_*]` (0 mid-vowel `T_*` split!).
#   2. Drops dummy `I_zero` segments on vowel-initial Mandarin syllables (`啊`, `爱`, `嗯`) & fuses diminutive `儿` (`erhua`).
#   3. Absorbs `<wb>` into `wb_flags` on word-initial English phonemes (0 fake `<wb>` gaps breaking English liaison!)
#      and separates dental apical `[ɿ]` (`z/c/s + i`) & retroflex apical `[ʅ]` (`zh/ch/sh/r + i`) from palatal `[i]`.

N_TONE_STRESS_MODS: int = 20
_DENTAL_APICAL_INITS = {"I_z", "I_c", "I_s"}
_RETRO_APICAL_INITS = {"I_zh", "I_ch", "I_sh", "I_r"}


def flat_tokens_to_segmental(
    toks: Sequence[str],
    has_mandarin_wb: bool = False,
) -> Tuple[List[int], List[int], List[int]]:
    """Converts `text_to_phoneme_tokens` output into `(seg_ids, tone_mod_ids, wb_flags)` of equal length `L_seg`."""
    seg_ids: List[int] = []
    tone_mods: List[int] = []
    wb_flags: List[int] = []

    pending_wb = 2  # 2 = phrase/utterance onset, 1 = word/syllable onset, 0 = continuation
    n = len(toks)
    i = 0
    while i < n:
        tk = toks[i]
        if tk == "<wb>":
            if pending_wb == 0:
                pending_wb = 1
            i += 1
            continue

        # Mandarin syllable triple `[I_*, F_*, T_*]`
        if (
            tk.startswith("I_")
            and (i + 2 < n)
            and toks[i + 1].startswith("F_")
            and toks[i + 2].startswith("T_")
        ):
            ini_tk = tk
            fin_tk = toks[i + 1]
            t_num = int(toks[i + 2][-1]) if toks[i + 2][-1].isdigit() else 5
            t_num = max(1, min(5, t_num))

            # Fuse diminutive neutral-tone `儿` (`I_zero F_er T_5`) as rhotacization flag `19` on preceding rhyme
            # if preceded by a Mandarin rhyme segment, or keep compact 1-segment `F_er` if standalone.
            if (
                ini_tk == "I_zero"
                and fin_tk == "F_er"
                and t_num == 5
                and len(seg_ids) > 0
                and ID2TOK.get(seg_ids[-1], "").startswith("F_")
                and fin_tk != ID2TOK.get(seg_ids[-1], "")
            ):
                # Keep a crisp light rhotic coda segment with erhua modifier 19 (avoids full Tone-2 syllable!)
                seg_ids.append(TOK2ID.get("F_er", TOK2ID["<unk>"]))
                tone_mods.append(19)
                wb_flags.append(0)
                pending_wb = 0 if has_mandarin_wb else 1
                i += 3
                continue

            # Distinguish dental apical `zi/ci/si` (9..13) & retroflex apical `zhi/chi/shi/ri` (14..18) from front `i` (1..5)
            fin_mod = t_num
            if fin_tk == "F_i":
                if ini_tk in _DENTAL_APICAL_INITS:
                    fin_mod = 8 + t_num     # 9..13
                elif ini_tk in _RETRO_APICAL_INITS:
                    fin_mod = 13 + t_num    # 14..18

            cur_wb = pending_wb if has_mandarin_wb else (pending_wb if pending_wb > 0 else 1)
            if ini_tk != "I_zero":
                seg_ids.append(TOK2ID.get(ini_tk, TOK2ID["<unk>"]))
                # Initial consonants carry 0 lexical tone so MAS cleanly separates obstruents from voiced finals!
                tone_mods.append(0)
                wb_flags.append(cur_wb)
                seg_ids.append(TOK2ID.get(fin_tk, TOK2ID["<unk>"]))
                tone_mods.append(fin_mod)
                wb_flags.append(0)
            else:
                seg_ids.append(TOK2ID.get(fin_tk, TOK2ID["<unk>"]))
                tone_mods.append(fin_mod)
                wb_flags.append(cur_wb)

            pending_wb = 0 if has_mandarin_wb else 1
            i += 3
            continue

        # English ARPAbet phoneme `E_*`
        if tk.startswith("E_"):
            st_mod = 0
            if tk[-1] in "012":
                st_mod = 6 + int(tk[-1])  # 6=stress0, 7=stress1, 8=stress2
            seg_ids.append(TOK2ID.get(tk, TOK2ID["<unk>"]))
            tone_mods.append(st_mod)
            wb_flags.append(pending_wb)
            pending_wb = 0
            i += 1
            continue

        # Specials & Pause Punctuation (`<bos>`, `<eos>`, `,`, `.`, `!`, `?`, `;`, `:`, `…`)
        if tk in ("<bos>", "<eos>"):
            seg_ids.append(TOK2ID.get(tk, TOK2ID["<unk>"]))
            tone_mods.append(0)
            wb_flags.append(0)
            if tk == "<bos>":
                pending_wb = 2
            i += 1
            continue

        if tk in _PUNCT_KEEP:
            seg_ids.append(TOK2ID.get(tk, TOK2ID[","]))
            tone_mods.append(0)
            wb_flags.append(0)
            pending_wb = 2
            i += 1
            continue

        # Fallback for any residual token (skip standalone stray `T_*` or `I_zero`)
        if tk.startswith("T_") or tk == "I_zero":
            i += 1
            continue
        seg_ids.append(TOK2ID.get(tk, TOK2ID["<unk>"]))
        tone_mods.append(0)
        wb_flags.append(pending_wb)
        pending_wb = 0
        i += 1

    return seg_ids, tone_mods, wb_flags


def text_to_segmental_phonemes(text: str) -> Tuple[List[int], List[int], List[int]]:
    """Direct text -> `(seg_ids, tone_mod_ids, wb_flags)` segmental frontend for `Rwkv7MelFlowTTS` V7."""
    return flat_tokens_to_segmental(
        text_to_phoneme_tokens(text, mandarin_word_sep=True),
        has_mandarin_wb=True,
    )


def decode_phoneme_ids(ids: Sequence[int]) -> str:
    return " ".join(ID2TOK.get(int(i), "?") for i in ids)


def g2p_backend_name() -> str:
    if _get_g2p_en() is not None:
        return "g2p_en+pypinyin"
    if _get_local_us_lexicon():
        return "builtin_cmudict+us_lexicon_175k+rules+pypinyin"
    return "builtin_cmudict+rules+pypinyin"
