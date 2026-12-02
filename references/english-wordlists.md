# 英文词库（AI 特征词 + 口语化负面清单）

> 对应 `scripts/aigc_scan.py` 中的 `AI_VOCAB_EN`、`COLLOQUIAL_TERMS_EN`、`CONTRACTION_PATTERNS_EN`、`STRUCTURE_TELL_PATTERNS_EN`。
> 回应 issue #9（英文版需求）。中英词库用途不同：**英文 AI 特征词命中的是 AI 痕迹（方向与口语化相反）**，英文口语化词库命中的才是降重过度。

## 为什么英文多一个 AI 特征词库

中文 AI 痕迹主要在句式模板（维度 1 的 regex 已覆盖），词本身很少是指纹；英文的 AI 痕迹词法特征研究成熟，词本身就是强指纹——两类词库缺一不可。

## 一、AI 特征词库（AI_VOCAB_EN）

### 数据来源（按权威度排序）

1. **Kobak et al. 2024**，*Delving into ChatGPT usage in academic writing through excess vocabulary*（arXiv:2406.07016，1400 万篇 PubMed 摘要 2010–2024）。
   完整超额词表（407 个 style words，含词性标注）：[berenslab/chatgpt-excess-words](https://github.com/berenslab/chatgpt-excess-words) 的 `results/excess_words.csv`。
   关键数字：delves 超额 25.2 倍、showcasing 9.2 倍、underscores 9.1 倍；2024 年 280 个超额风格词中 66% 是动词、18% 是形容词。
2. **Liang et al. 2024**，*Mapping the Increasing Use of LLMs in Scientific Papers*（arXiv:2404.01268，95 万篇 arXiv/bioRxiv/Nature）。
   log odds ratio 最高的四个词：**realm、intricate、showcasing、pivotal**。
3. **Wikipedia "Signs of AI writing"**（经 humanizer skill 整理）：结构 tell 与部分词汇。

### 收录原则

- **high 档（强指纹，命中 1 个即标记）**：在真人学术文本中几乎不出现的超额词（如 delve 系、tapestry、testament、elucidate 系）。
- **mid 档（中信号，密度 >5.0/千词才标记）**：两类词——
  1. 正常学术词但 LLM 显著偏好（crucial、comprehensive、foster、leverage、harness 等）；
  2. 需要语义判断的抽象/比喻用法（landscape、navigate、journey）——正则无法区分字面义和比喻义，**已知误杀风险**，仅供提示不作定罪。
- **未收录**：Kobak 表中的高频虚词（were、this、their、like、hold、need、using 等）和正常术语（novel、state-of-the-art、robust）——误报率不可接受。
- **未做 rule of three 检测**（三连并列）：逗号并列在英文里太常见，误报难以控制，后续有更可靠的实现再加。

### high 档词表（当前实现）

delve / delves / delving / delved、showcase / showcases / showcased / showcasing、underscore / underscores / underscored / underscoring、realm / realms、intricate / intricately / intricacy / intricacies、tapestry、pivotal、meticulous / meticulously / meticulousness、commendable / commendably、multifaceted、nuanced、seamless / seamlessly、unparalleled、testament、garner / garnered / garnering、bolster / bolstered / bolstering、interplay、elucidate / elucidates / elucidating / elucidation、noteworthy、invaluable、vibrant

### mid 档词表（当前实现）

foster / fostering / fosters、harness / harnesses / harnessing、leverage / leverages / leveraging / leveraged、crucial、comprehensive、notable / notably、poised、myriad、plethora、holistic、utilize / utilizes / utilized / utilizing / utilisation / utilising、transformative、groundbreaking、cutting-edge、landscape、navigate / navigating、journey

### 评分口径

- 密度按**每千词**（`hits per 1000 words`），对齐 Kobak 的摘要级口径和主流英文检测器的展示习惯；中文按每千字。
- 强指纹命中 ≥3 处时综合评分计 2 分（高频命中几乎不可能是巧合）。

## 二、口语化/网络用语词库（COLLOQUIAL_TERMS_EN）

与中文负面清单同构，命中 = 降重过度（把学术语体改成了口语）。来源：APSU 与 USF 大学写作中心 handout、Scribbr 学术写作指南、MDPI 论文写作博客。

| 层 | 对应中文层 | 词表（当前实现） |
|---|---|---|
| slang（网络用语/缩略语） | yyds / 破防 | gonna、wanna、kinda、gotta、lemme、dunno、y'all、outta、lotta、lol、lmao、omg、tbh、imo、imho、btw、fyi、sus、lit、no cap、cringe、vibes、low-key、lowkey、level up、bounce ideas、hit the books、all-nighter、went nuts |
| exclamation（情绪感叹） | 气死 / 笑死 | ugh、yikes、oof、sheesh、duh、ouch、wow、huh |
| conversational（会话式搭配） | 说实话 / 说白了 | to be honest、frankly speaking、at the end of the day、the thing is、when it comes to、long story short、pretty much、you know、i mean、let's wrap this up、that checks out、think outside the box、the bottom line is、hands down、no-brainer、game changer / game-changer、comes down to、a whole nother、mind you、go-to |
| light（书面语轻度口语） | 麻烦来了 / 说的就是（issue #8 中文新增层的对应） | a lot of、lots of、kind of、sort of、stuff、things、really、basically、literally、quite、huge、big deal、super、totally、definitely、actually、figure out |

收录时明确排除的多义词（正则无法消歧，误杀风险高）：based（基于/goat 山羊/GOAT、cap（上限）、lit（照明）、mid（中点）、just（刚刚）、present、object。

## 三、缩写检测（CONTRACTION_PATTERNS_EN）

学术写作（APA/MLA/CMS）全面禁用缩写，是英文最容易机检的一层：

- `\b\w+n't\b`：can't、don't、isn't、won't、couldn't …
- `\b\w+'(?:re|ve|ll)\b`：they're、we've、I'll …
- `\b(?:it|that|there|here|what|let)'s\b`：it's、that's、let's …（显式枚举，`\w+'s` 会误杀所有格 the model's）
- `\bi'm\b`

综合评分阈值：缩写 >3 处计 1 分。

## 四、结构 tell（STRUCTURE_TELL_PATTERNS_EN）

来自 Wikipedia "Signs of AI writing"：

| tell | 模式 | 说明 |
|---|---|---|
| copula avoidance | `\b(?:serves?\|stands?\|acts?) as (?:a\|an\|the)\b` | 用 elaborate 结构替代简单 is/are。注意 serves as 在学术里有正常用法，此计数只作提示、不参与综合评分 |
| negative parallelism | `\bnot (?:just\|only\|merely\|simply)\b[^.!?\n]{0,80}\b(?:but\|it'?\s)\b` | not just X, it's Y / not only…but 的 AI 高频句式 |

em dash（— 与 ` -- `）密度并入该段展示，与中文维度 9 同理念。

## 五、已知局限（勿当作已完成的能力）

1. **英文被动语态未检测**：维度 2 的被动标记是中文 regex，对英文恒为 0。英文被动（be + 过去分词）误报控制需要分词，暂未做。
2. **rule of three 未做**（见上）。
3. **burstiness 按词数**：英文句长单位是词，中文是字符，两者 CV 阈值暂共用同一组区间，尚未对英文语料校准。
4. **词表会过时**：超额词表反映的是 2024 年以前的 LLM 口癖；新一代模型可能换词。建议每半年对照 Kobak 仓库更新一次 CSV。

## 更新流程

1. 下载 [excess_words.csv](https://github.com/berenslab/chatgpt-excess-words/blob/main/results/excess_words.csv)；
2. 按 `type == "style"` 过滤，剔除高频虚词与正常术语；
3. 对照本文件把新词分入 high/mid 档，同步更新 `scripts/aigc_scan.py` 的 `AI_VOCAB_EN` 与本文件；
4. 跑 `python3 tests/test_aigc_scan.py`。
