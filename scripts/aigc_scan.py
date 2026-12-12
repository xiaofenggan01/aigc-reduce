#!/usr/bin/env python3
"""
AIGC 特征扫描器 — 检测学术论文中的 AI 生成痕迹

基于知网 3.0 / 万方 / PaperPass 的检测原理，扫描以下维度：
  1. 模板句式密度
  2. 被动语态比例
  3. 句子长度均匀度（突发性）
  4. 段落长度对称性
  5. 嵌套编号模式
  6. 冒号并列结构
  7. 标点符号规律性
  8. 口语化/网络用语密度（降重过度预警）
  9. 破折号密度（每段 ≤1 个）

维度 8、9 不是 AI 痕迹，而是"降重过度"预警：降重时若把学术语体改成口语、
堆砌破折号，能骗过机审但过不了人审。命中即提示改回书面学术表达。

用法: python aigc_scan.py <file.txt> [--json] [--threshold 0.5]
"""

import re
import sys
import json
import argparse
from collections import Counter
from pathlib import Path


# ─── 模板句式库 ───
TEMPLATE_PATTERNS = [
    # 段落开头模板
    r'^(综上所述[，,])',
    r'^(基于.{2,10}(分析|研究|探讨))',
    r'^(通过.{2,15}(验证|实验|研究|测定))',
    r'^(随着.{2,20}(发展|进步|深入))',
    r'^(近年来[，,])',
    r'^(在.{2,20}(背景下|条件下|过程中))',
    r'^(本研究[旨在对通过])',
    r'^(目前[，,])',
    r'^(当前[，,])',
    r'^(因此[，,])',
    r'^(由此可见[，,])',
    r'^(总而言之[，,])',
    # 过渡词冗余
    r'(此外[，,])',
    r'(另外[，,])',
    r'(与此同时[，,])',
    r'(值得注意的是[，,])',
    r'(需要指出的是[，,])',
    # 模糊表述
    r'(据统计[，,])',
    r'(相关研究表明[，,])',
    r'(一般认为[，,])',
    r'(具有重要的.{2,10}(意义|价值|作用))',
    r'(具有广阔的应用前景)',
    r'(为.{2,20}(提供了|奠定了).{2,10}(基础|依据|参考))',
    # 成对转折或否定收束
    r'(不是[^\n。！？!?.]{1,40}而是)',
    r'(但至少)',
    r'(不代表)',
    r'(不等于)',
    r'(不一定[^\n。！？!?.]{1,40}(?:但是|但|却))',
    r'(即使[^\n。！？!?.]{1,40}也)',
]

# 被动语态标记
PASSIVE_MARKERS = [
    r'被.{1,15}(测定|检测|验证|确认|证明|发现|计算)',
    r'由.{1,15}(进行|完成|测定|检测|计算)',
    r'经.{1,15}(测定|检测|计算|分析)',
    r'通过.{1,15}(测定|检测|验证|实验|计算)',
    r'采用.{1,15}(进行|测定|检测)',
]

# 嵌套编号模式
NESTED_NUM_PATTERN = re.compile(r'[（(](\d+)[）)]')

# 冒号并列模式
COLON_LIST_PATTERN = re.compile(r'[：:]\s*.+?[；;]\s*.+?[；;]')

# 全角标点
FULLWIDTH_PUNCT = set('，。！？；：、""''（）【】《》')

# ─── 口语化 / 网络用语词库（降重过度预警） ───
# 与 references/replacement-tables.md 的负面清单保持一致。
# 命中即说明降重时把学术语体改成了口语，过不了人审。
COLLOQUIAL_TERMS = [
    # 网络用语
    'yyds', '绝绝子', '破防', 'emo', '拿捏', '整活', '有梗', '无语',
    '离谱', '逆天', '炸裂', '社死', '摆烂', '搞定', '踩坑', '翻车',
    '封神', '硬核', '谁懂啊', '手感',
    # 情绪词
    '气死', '乐死', '笑死', '烦躁', '郁闷',
    # 口语化固定搭配
    '说实话', '坦白讲', '老实说', '不瞒你说', '说白了', '讲真', '反正',
    '大概齐', '差不多就是', '这事的难度', '这事儿', '不得不考虑的一环',
    '一点一点磨出来', '撑起来', '比表面看起来大得多', '说到底', '归根结底就是',
    '真的强', '真的行', '拉满', '没跑偏',
    # 书面语轻度口语（issue #8：不带网络梗色彩，但在学术语体里出戏）
    '麻烦来了', '说的就是', '改就是了', '跟着改就是了', '这下好了',
    '搞不好', '搞不定', '说不准', '十有八九', '压根', '话又说回来',
    '问题来了', '这么说吧', '怎么说呢', '多多少少', '多少有点', '答案其实很简单',
]

# 破折号（中文全角 em dash）
EM_DASH = '——'

# ─── 英文 AI 特征词库（AI_VOCAB_EN）───
# 命中 = AI 痕迹（不是降重过度，方向相反）。
# 来源：Kobak et al. 2024（1400 万 PubMed 摘要超额词表，github.com/berenslab/chatgpt-excess-words）、
# Liang et al. 2024（95 万 arXiv/bioRxiv/Nature，top 区分词 realm/intricate/showcasing/pivotal）、
# Wikipedia "Signs of AI writing"（经 humanizer skill 整理）。
# tier 说明：
#   high — 强指纹，命中 1 个即标记（Kobak：摘要含 ≥1 个超额风格词即可作为 LLM 处理的标记）
#   mid  — 中信号或含正常学术用法（harness/leverage/foster 等），按密度评估，避免误杀
# 完整词表与来源见 references/english-wordlists.md。
AI_VOCAB_EN = {
    'high': [
        'delve', 'delves', 'delving', 'delved',
        'showcase', 'showcases', 'showcased', 'showcasing',
        'underscore', 'underscores', 'underscored', 'underscoring',
        'realm', 'realms',
        'intricate', 'intricately', 'intricacy', 'intricacies',
        'tapestry',
        'pivotal',
        'meticulous', 'meticulously', 'meticulousness',
        'commendable', 'commendably',
        'multifaceted',
        'nuanced',
        'seamless', 'seamlessly',
        'unparalleled',
        'testament',
        'garner', 'garnered', 'garnering',
        'bolster', 'bolstered', 'bolstering',
        'interplay',
        'elucidate', 'elucidates', 'elucidating', 'elucidation',
        'noteworthy',
        'invaluable',
        'vibrant',
    ],
    'mid': [
        'foster', 'fostering', 'fosters',
        'harness', 'harnesses', 'harnessing',
        'leverage', 'leverages', 'leveraging', 'leveraged',
        'crucial',
        'comprehensive',
        'notable', 'notably',
        'poised',
        'myriad',
        'plethora',
        'holistic',
        'utilize', 'utilizes', 'utilized', 'utilizing', 'utilisation', 'utilising',
        'transformative',
        'groundbreaking',
        'cutting-edge',
        # 抽象/比喻义在正常文本也可能出现，仅供参考（详见 english-wordlists.md）
        'landscape', 'navigate', 'navigating', 'journey',
    ],
}

# ─── 英文口语化/网络用语词库（COLLOQUIAL_TERMS_EN，降重过度预警）───
# 命中 = 降重时把学术语体改成了口语，过不了人审。
# 来源：APSU/USF 大学写作中心 handout、Scribbr、MDPI 学术写作指南。
COLLOQUIAL_TERMS_EN = {
    # 网络用语 / 缩略语（对应中文 yyds / 破防）
    'slang': [
        'gonna', 'wanna', 'kinda', 'gotta', 'lemme', 'dunno', "y'all", 'outta', 'lotta',
        'lol', 'lmao', 'omg', 'tbh', 'imo', 'imho', 'btw', 'fyi',
        'sus', 'lit', 'no cap', 'cringe', 'vibes', 'low-key', 'lowkey',
        'level up', 'bounce ideas', 'hit the books', 'all-nighter', 'went nuts',
    ],
    # 情绪感叹（对应中文 气死 / 笑死）
    'exclamation': [
        'ugh', 'yikes', 'oof', 'sheesh', 'duh', 'ouch', 'wow', 'huh',
    ],
    # 会话式搭配（对应中文 说实话 / 说白了）
    'conversational': [
        'to be honest', 'frankly speaking', 'at the end of the day', 'the thing is',
        'when it comes to', 'long story short', 'pretty much', 'you know', 'i mean',
        "let's wrap this up", 'that checks out', 'think outside the box',
        'the bottom line is', 'hands down', 'no-brainer', 'game changer', 'game-changer',
        'comes down to', 'a whole nother', 'mind you', 'go-to',
    ],
    # 书面语轻度口语（对应中文「麻烦来了 / 说的就是」层，Scribbr 的 vague/informal 清单）
    'light': [
        'a lot of', 'lots of', 'kind of', 'sort of', 'stuff', 'things',
        'really', 'basically', 'literally', 'quite', 'huge',
        'big deal', 'super', 'totally', 'definitely', 'actually', 'figure out',
    ],
}

# 缩写（contractions）：学术写作全面禁用，英语特有、最容易机检的一层。
# 不用宽泛正则（\\w+'s 会误杀所有格），显式枚举 + 两组安全后缀模式。
CONTRACTION_PATTERNS_EN = [
    r"\b\w+n't\b",
    r"\b\w+'(?:re|ve|ll)\b",
    r"\b(?:it|that|there|here|what|let)'s\b",
    r"\bi'm\b",
]

# 英文结构 tell（正则，不是单词）
STRUCTURE_TELL_PATTERNS_EN = {
    # copula avoidance：用 elaborate 结构替代简单 is/are（Wikipedia Signs of AI writing §8）
    'copula_avoidance': r"\b(?:serves?|stands?|acts?) as (?:a|an|the)\b",
    # negative parallelism：not just X, it's Y / not only...but（§9）
    'negative_parallelism': r"\bnot (?:just|only|merely|simply)\b[^.!?\n]{0,80}\b(?:but|it'?s)\b",
}

EN_DASH = '—'


def load_text(filepath: str) -> str:
    """读取文本文件"""
    path = Path(filepath)
    if not path.exists():
        print(f"错误: 文件不存在 — {filepath}", file=sys.stderr)
        sys.exit(1)

    if path.suffix == '.txt':
        return path.read_text(encoding='utf-8')
    else:
        # 尝试读取纯文本
        return path.read_text(encoding='utf-8')


def split_paragraphs(text: str) -> list[str]:
    """按段落拆分"""
    paras = re.split(r'\n\s*\n', text.strip())
    return [p.strip() for p in paras if p.strip()]


def split_sentences(text: str) -> list[str]:
    """按句子拆分"""
    sentences = re.split(r'[。！？!?\n]|(?<!\d)\.|\.(?!\d)', text)
    return [s.strip() for s in sentences if s.strip() and len(s.strip()) > 5]


def count_template_matches(text: str) -> dict:
    """统计模板句式命中"""
    hits = []
    for pattern in TEMPLATE_PATTERNS:
        matches = re.findall(pattern, text, re.MULTILINE)
        if matches:
            hits.extend(matches if isinstance(matches[0], str) else [m[0] if isinstance(m, tuple) else m for m in matches])
    return {
        'count': len(hits),
        'density_per_1000': len(hits) / max(len(text), 1) * 1000,
        'matches': hits[:20]  # 最多展示 20 条
    }


def count_passive_markers(text: str) -> dict:
    """统计被动语态"""
    total = 0
    for pattern in PASSIVE_MARKERS:
        total += len(re.findall(pattern, text))
    sentence_count = max(len(split_sentences(text)), 1)
    return {
        'count': total,
        'per_sentence': round(total / sentence_count, 3)
    }


def analyze_burstiness(paragraphs: list[str], unit: str = 'chars') -> dict:
    """分析突发性（句子长度变化程度）

    unit: 句长单位，中文用字符，英文用词数。
    """
    def sent_len(s: str) -> int:
        return len(s.split()) if unit == 'words' else len(s)

    all_sent_lengths = []

    for para in paragraphs:
        sents = split_sentences(para)
        for s in sents:
            all_sent_lengths.append(sent_len(s))

    if len(all_sent_lengths) < 3:
        return {'score': 0, 'avg_len': 0, 'std_len': 0, 'risk': '数据不足'}

    avg_len = sum(all_sent_lengths) / len(all_sent_lengths)
    variance = sum((l - avg_len) ** 2 for l in all_sent_lengths) / len(all_sent_lengths)
    std_len = variance ** 0.5

    # 变异系数 = 标准差 / 均值。AI 文本通常 CV < 0.3
    cv = std_len / max(avg_len, 1)
    unit_label = '词' if unit == 'words' else '字'
    if cv < 0.25:
        risk = '高风险 — 句子长度过于均匀，典型 AI 特征'
    elif cv < 0.35:
        risk = '中风险 — 句子变化度偏低'
    elif cv < 0.5:
        risk = '低风险'
    else:
        risk = '正常 — 句子长度变化丰富'

    return {
        'avg_len': round(avg_len, 1),
        'std_len': round(std_len, 1),
        'cv': round(cv, 3),
        'risk': risk,
        'unit': unit_label,
    }


def analyze_para_symmetry(paragraphs: list[str]) -> dict:
    """分析段落长度对称性"""
    para_lens = [len(p) for p in paragraphs]
    if len(para_lens) < 3:
        return {
            'para_count': len(para_lens),
            'avg_para_len': round(sum(para_lens) / len(para_lens), 1) if para_lens else 0,
            'symmetrical_runs': [],
            'risk': '段落数不足',
        }

    # 检测连续 3 段以上长度相近（偏差 < 20%）
    symmetrical_runs = []
    current_run = 0
    for i in range(1, len(para_lens)):
        deviation = abs(para_lens[i] - para_lens[i-1]) / max(para_lens[i-1], 1)
        if deviation < 0.2:
            current_run += 1
        else:
            if current_run >= 2:  # 连续 3 段
                symmetrical_runs.append(current_run + 1)
            current_run = 0
    if current_run >= 2:
        symmetrical_runs.append(current_run + 1)

    return {
        'para_count': len(para_lens),
        'avg_para_len': round(sum(para_lens) / len(para_lens), 1),
        'symmetrical_runs': symmetrical_runs,
        'risk': f'发现 {len(symmetrical_runs)} 处对称段落组（3段以上长度相近）' if symmetrical_runs else '未发现明显对称'
    }


def count_nested_numbers(text: str) -> dict:
    """检测嵌套编号"""
    matches = NESTED_NUM_PATTERN.findall(text)
    return {
        'count': len(matches),
        'risk': f'检测到 {len(matches)} 处编号标记' if len(matches) > 3 else '正常'
    }


def count_colon_lists(text: str) -> dict:
    """检测冒号并列结构"""
    matches = COLON_LIST_PATTERN.findall(text)
    return {
        'count': len(matches),
        'risk': f'检测到 {len(matches)} 处冒号并列结构' if len(matches) > 1 else '正常'
    }


def analyze_punctuation(text: str) -> dict:
    """分析标点规律性"""
    fullwidth_count = sum(1 for c in text if c in FULLWIDTH_PUNCT)
    total_chars = max(len(text), 1)

    # 统计逗号密度
    comma_count = text.count('，') + text.count(',')
    sentence_count = max(len(split_sentences(text)), 1)
    commas_per_sentence = round(comma_count / sentence_count, 2)

    # AI 文本通常逗号密度较高且均匀
    return {
        'fullwidth_punct_ratio': round(fullwidth_count / total_chars * 100, 2),
        'commas_per_sentence': commas_per_sentence,
        'risk': '高密度逗号可能是 AI 特征' if commas_per_sentence > 2.5 else '正常'
    }


def count_colloquial_terms(text: str) -> dict:
    """检测口语化/网络用语（降重过度预警）

    这不是 AI 痕迹，而是降重时把学术语体改成口语的信号。
    命中任意一个即高风险：论文里不该出现这些词。
    """
    hits = []
    for term in COLLOQUIAL_TERMS:
        count = text.count(term)
        if count:
            hits.extend([term] * count)
    return {
        'count': len(hits),
        'terms': sorted(set(hits)),
        'risk': f'⚠️ 检测到 {len(hits)} 处口语化/网络用语，破坏学术语体' if hits else '正常'
    }


def detect_language(text: str) -> str:
    """按 CJK 字符占比判断中英文"""
    cjk = sum(1 for c in text if '一' <= c <= '鿿')
    alpha_num = sum(1 for c in text if c.isalnum())
    if alpha_num == 0:
        return 'zh'
    return 'zh' if cjk / alpha_num > 0.1 else 'en'


def _word_pattern(terms: list[str]) -> re.Pattern:
    """把词表编译成单个不区分大小写的词边界正则"""
    escaped = sorted({re.escape(t) for t in terms}, key=len, reverse=True)
    return re.compile(r'\b(?:' + '|'.join(escaped) + r')\b', re.IGNORECASE)


def count_ai_vocab_en(text: str) -> dict:
    """检测英文 AI 特征词（AI 痕迹，方向与口语化相反）

    high 档命中 1 个即标记；mid 档按每千词密度评估，>5.0/千词时标记。
    """
    total_words = max(len(text.split()), 1)
    result = {}
    for tier in ('high', 'mid'):
        pattern = _word_pattern(AI_VOCAB_EN[tier])
        hits = pattern.findall(text)
        result[tier] = {
            'count': len(hits),
            'terms': sorted(set(h.lower() for h in hits)),
        }
    total = result['high']['count'] + result['mid']['count']
    return {
        'high_tier': result['high'],
        'mid_tier': result['mid'],
        'count': total,
        'per_1000': round(total / total_words * 1000, 2),
        'risk': (
            f'⚠️ 强指纹词命中 {result["high"]["count"]} 处'
            if result['high']['count'] else
            f'mid 档密度 {total / total_words * 1000:.1f}/千词，偏高'
            if total / total_words > 5.0 and total else
            '正常'
        ),
    }


def count_colloquial_en(text: str) -> dict:
    """检测英文口语化/网络用语（降重过度预警）"""
    hits = []
    categories = {}
    for cat, terms in COLLOQUIAL_TERMS_EN.items():
        pattern = _word_pattern(terms)
        found = pattern.findall(text)
        if found:
            categories[cat] = sorted(set(f.lower() for f in found))
            hits.extend(found)
    return {
        'count': len(hits),
        'terms': sorted(set(h.lower() for h in hits)),
        'categories': categories,
        'risk': f'⚠️ 检测到 {len(hits)} 处口语化表达，破坏学术语体' if hits else '正常',
    }


def count_contractions_en(text: str) -> dict:
    """检测英文缩写（can't / it's 等，学术写作禁用）"""
    total = 0
    found = []
    for pattern in CONTRACTION_PATTERNS_EN:
        matches = re.findall(pattern, text, re.IGNORECASE)
        total += len(matches)
        found.extend(m[0] if isinstance(m, tuple) else m for m in matches)
    return {
        'count': total,
        'terms': sorted(set(t.lower() for t in found)),
        'risk': f'⚠️ 缩写 {total} 处，学术写作应展开为完整形式' if total else '正常',
    }


def count_structure_tells_en(text: str) -> dict:
    """检测英文结构 tell（copula avoidance / negative parallelism / em dash）"""
    counts = {}
    for name, pattern in STRUCTURE_TELL_PATTERNS_EN.items():
        counts[name] = len(re.findall(pattern, text, re.IGNORECASE))
    counts['em_dash'] = text.count(EN_DASH) + len(re.findall(r'\s--\s', text))
    return counts


def analyze_dash_density(paragraphs: list[str]) -> dict:
    """检测破折号密度（每段最多 1 个 —— ）

    破折号是 DeepSeek 等模型的强口癖，也是降重时常见的过度用法。
    任何一段出现 2 个及以上即标记。
    """
    over_limit_paras = 0
    total_dashes = 0
    for para in paragraphs:
        n = para.count(EM_DASH)
        total_dashes += n
        if n >= 2:
            over_limit_paras += 1
    return {
        'total_dashes': total_dashes,
        'over_limit_paras': over_limit_paras,
        'risk': f'⚠️ {over_limit_paras} 段破折号超过 1 个' if over_limit_paras else '正常'
    }


def scan(text: str) -> dict:
    """完整扫描"""
    paragraphs = split_paragraphs(text)
    sentences = split_sentences(text)
    language = detect_language(text)

    result = {
        'summary': {
            'total_chars': len(text),
            'total_paragraphs': len(paragraphs),
            'total_sentences': len(sentences),
            'language': language,
        },
        'template_phrases': count_template_matches(text),
        'passive_voice': count_passive_markers(text),
        'burstiness': analyze_burstiness(paragraphs, unit='words' if language == 'en' else 'chars'),
        'para_symmetry': analyze_para_symmetry(paragraphs),
        'nested_numbers': count_nested_numbers(text),
        'colon_lists': count_colon_lists(text),
        'punctuation': analyze_punctuation(text),
        'colloquial': count_colloquial_terms(text),
        'dash_density': analyze_dash_density(paragraphs),
    }
    if language == 'en':
        result['ai_vocab_en'] = count_ai_vocab_en(text)
        result['colloquial_en'] = count_colloquial_en(text)
        result['contractions_en'] = count_contractions_en(text)
        result['structure_tells_en'] = count_structure_tells_en(text)
    return result


def print_report(result: dict):
    """打印人类可读报告"""
    s = result['summary']
    tp = result['template_phrases']
    pv = result['passive_voice']
    b = result['burstiness']
    ps = result['para_symmetry']
    nn = result['nested_numbers']
    cl = result['colon_lists']
    pu = result['punctuation']
    co = result['colloquial']
    dd = result['dash_density']
    is_en = s.get('language') == 'en'

    print("=" * 60)
    print("  AIGC 特征扫描报告")
    print("=" * 60)
    print(f"\n文本概况: {s['total_chars']} 字符, {s['total_paragraphs']} 段, {s['total_sentences']} 句"
          f" (语言: {'英文' if is_en else '中文'})")
    if is_en:
        print("\n⚠️ 语言闸门：这是英文文本。[1]-[9] 维是中文维度，对英文文本不适用，")
        print("   读数不能作为结论。英文论文请走 SKILL.md 的 English track，")
        print("   运行 scripts/aigc_scan_en.py。")
    print(f"\n{'─' * 40}")
    print("  [1] 模板句式")
    print(f"      命中: {tp['count']} 处 (密度: {tp['density_per_1000']:.2f}/千字)")
    if tp['matches']:
        print(f"      示例: {tp['matches'][:5]}")
    print(f"      风险: {'⚠️  偏高' if tp['count'] > 3 else '✅ 正常'}")

    print(f"\n{'─' * 40}")
    print("  [2] 被动语态")
    print(f"      被动标记: {pv['count']} 处 ({pv['per_sentence']}/句)")
    print(f"      风险: {'⚠️  偏高，建议改主动' if pv['per_sentence'] > 0.3 else '✅ 正常'}")

    print(f"\n{'─' * 40}")
    print("  [3] 句子长度变化（突发性）")
    print(f"      平均句长: {b['avg_len']} {b.get('unit', '字')}, 标准差: {b['std_len']}")
    print(f"      变异系数 CV: {b.get('cv', 'n/a')}")
    print(f"      风险: {b['risk']}")

    print(f"\n{'─' * 40}")
    print("  [4] 段落对称性")
    print(f"      平均段长: {ps['avg_para_len']} 字")
    print(f"      风险: {ps['risk']}")

    print(f"\n{'─' * 40}")
    print("  [5] 嵌套编号")
    print(f"      编号标记: {nn['count']} 处")
    print(f"      风险: {nn['risk']}")

    print(f"\n{'─' * 40}")
    print("  [6] 冒号并列结构")
    print(f"      并列结构: {cl['count']} 处")
    print(f"      风险: {cl['risk']}")

    print(f"\n{'─' * 40}")
    print("  [7] 标点规律")
    print(f"      全角标点占比: {pu['fullwidth_punct_ratio']}%")
    print(f"      每句逗号数: {pu['commas_per_sentence']}")
    print(f"      风险: {pu['risk']}")

    print(f"\n{'─' * 40}")
    print("  [8] 口语化/网络用语（降重过度预警）")
    print(f"      命中: {co['count']} 处")
    if co['terms']:
        print(f"      词汇: {co['terms']}")
    print(f"      风险: {co['risk']}")

    print(f"\n{'─' * 40}")
    print("  [9] 破折号密度（每段 ≤1 个）")
    print(f"      破折号总数: {dd['total_dashes']}, 超标段落: {dd['over_limit_paras']}")
    print(f"      风险: {dd['risk']}")

    if is_en:
        av = result['ai_vocab_en']
        ce = result['colloquial_en']
        ct = result['contractions_en']
        st = result['structure_tells_en']
        print(f"\n{'─' * 40}")
        print("  [10] 英文 AI 特征词（AI 痕迹）")
        print(f"      命中: {av['count']} 处 (密度: {av['per_1000']}/千词)")
        if av['high_tier']['terms']:
            print(f"      强指纹: {av['high_tier']['terms']}")
        if av['mid_tier']['terms']:
            print(f"      中信号: {av['mid_tier']['terms']}")
        print(f"      风险: {av['risk']}")

        print(f"\n{'─' * 40}")
        print("  [11] 英文口语化表达（降重过度预警）")
        print(f"      命中: {ce['count']} 处")
        if ce['terms']:
            print(f"      词汇: {ce['terms']}")
        print(f"      风险: {ce['risk']}")

        print(f"\n{'─' * 40}")
        print("  [12] 英文缩写（contractions，应展开）")
        print(f"      命中: {ct['count']} 处")
        if ct['terms']:
            print(f"      词汇: {ct['terms']}")
        print(f"      风险: {ct['risk']}")

        print(f"\n{'─' * 40}")
        print("  [13] 英文结构 tell")
        print(f"      copula avoidance: {st['copula_avoidance']} 处, "
              f"negative parallelism: {st['negative_parallelism']} 处, "
              f"em dash: {st['em_dash']} 处")

    # 综合评分
    risk_count = 0
    if tp['count'] > 3: risk_count += 1
    if pv['per_sentence'] > 0.3: risk_count += 1
    if b.get('cv', 1) < 0.35: risk_count += 1
    if ps.get('symmetrical_runs', []): risk_count += 1
    if nn['count'] > 3: risk_count += 1
    if pu['commas_per_sentence'] > 2.5: risk_count += 1
    if co['count'] > 0: risk_count += 1
    if dd['over_limit_paras'] > 0: risk_count += 1

    total_dimensions = 8
    if is_en:
        av = result['ai_vocab_en']
        ce = result['colloquial_en']
        ct = result['contractions_en']
        st = result['structure_tells_en']
        # 强指纹词在真人论文中几乎不出现（Kobak：delves 超额 25 倍），
        # 命中越多越不可能是巧合：1-2 处 +1，3-4 处 +2，≥5 处 +3
        hi = av['high_tier']['count']
        if hi >= 5: risk_count += 3
        elif hi >= 3: risk_count += 2
        elif hi > 0 or av['per_1000'] > 5.0: risk_count += 1
        if ce['count'] >= 5:
            risk_count += 2
        elif ce['count'] > 0:
            risk_count += 1
        if ct['count'] > 3: risk_count += 1
        total_dimensions += 3
        structure_tell_total = sum(st.values())

    print(f"\n{'=' * 60}")
    print(f"  综合风险: {'🔴 高' if risk_count >= 4 else '🟡 中' if risk_count >= 2 else '🟢 低'}")
    print(f"  触发维度: {risk_count}/{total_dimensions}")
    if co['count'] > 0 or dd['over_limit_paras'] > 0 or (is_en and result['colloquial_en']['count'] > 0):
        print("  ⚠️ 语体预警: 检测到口语化或破折号过密，属'降重过度'，")
        print("     请对照 references/positive-style-academic.md 改回书面学术表达。")
    if is_en:
        print("  建议: 英文文本请改用 scripts/aigc_scan_en.py（English track）")
    else:
        print(f"  建议: {'需要多轮深度改写' if risk_count >= 4 else '局部调整即可' if risk_count >= 2 else '风险较低，微调即可'}")
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(description='AIGC 特征扫描器')
    parser.add_argument('file', help='待扫描的文本文件 (.txt)')
    parser.add_argument('--json', action='store_true', help='输出 JSON 格式')
    parser.add_argument('--threshold', type=float, default=0.5, help='风险阈值（保留）')
    args = parser.parse_args()

    text = load_text(args.file)
    result = scan(text)

    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print_report(result)


if __name__ == '__main__':
    main()
