# English word lists, phrase lists and thresholds

> This file documents every list and threshold in `scripts/aigc_scan_en.py`. The Chinese track's older `../english-wordlists.md` describes the four English dimensions inside `aigc_scan.py` and is kept for that script only.
>
> Three directions, never mixed:
>
> - **AI trace**: the text still looks machine-made. Keep reducing.
> - **Register violation**: an editor pushed the text too far. Fix it back to formal prose.
> - **Advisory**: worth knowing, no threshold, no flag.

## 1. Style words with a threshold

### 1.1 High tier

delve, delves, delved, delving, tapestry, testament, underscore, underscores, underscored, underscoring, showcase, showcases, showcased, showcasing, intricate, intricacies, intricacy, intricately, meticulous, meticulously, meticulousness, commendable, commendably, multifaceted, nuanced, nuances, seamless, seamlessly, unparalleled, garner, garnered, garnering, bolster, bolstered, bolstering, interplay, elucidate, elucidates, elucidating, elucidation, noteworthy, invaluable, vibrant, pivotal, realm, realms, myriad, plethora, holistic, transformative, groundbreaking, poised, burgeoning.

Flag: any hit, in abstracts and in full papers. Human full papers have a 90th percentile of 0.00.

Evidence status, stated plainly: this list comes from the 2024 preprint of Kobak and colleagues and from Wikipedia's guide. The published version, Science Advances 2025, revised the headline numbers: delves 28.0, underscores 13.8, showcasing 10.7, with 379 excess style words in 2024, 66 percent verbs and 14 percent adjectives. The delve signal has since decayed from 39.5 times the expected rate at its 2024 peak to 8.0 times by mid-2025. Nine words in this list are not in Kobak's list at all: tapestry, testament, vibrant, showcase, intricacy, meticulousness, commendably, garner, elucidation. On RAID abstracts the list fired in 3 percent of human texts and 4 percent of machine texts. In the 12-abstract pilot described in `detection-principles.md` it fired 0.58 times per AI abstract and 0.42 times per matched human abstract.

Read the flag as a style signal, not a detection signal.

### 1.2 Mid tier

foster, fosters, fostering, harness, harnesses, harnessing, leverage, leverages, leveraging, leveraged, crucial, comprehensive, notable, notably, utilize, utilizes, utilized, utilizing, utilization, cutting-edge, enhance, enhances, enhanced, enhancing, facilitate, facilitates, facilitating, streamline, streamlined, streamlining, robust, vital, paramount, synergy, empower, empowers, elevate, elevates, unlock, unlocks, unlocking, landscape, navigate, navigating, journey, endeavor, endeavors, endeavour, endeavours.

Flag: above 6.6 per 1,000 words in an abstract, above 4.5 in a full paper.

These are ordinary academic words that models prefer. The edit is to use the plainer, more precise word, not to avoid the concept. "Landscape", "navigate" and "journey" are figurative uses that a regex cannot tell apart from literal ones.

## 2. Kobak tiers, recomputed, advisory only

These tiers are a recomputation from the authors' raw count matrix, following the formula in the paper. It was done for this documentation, so treat the exact membership of each tier as approximate. The tiers are reported as densities with no threshold.

Method, for each word and year: p is the count plus one over the number of abstracts plus one; q is p for 2022 plus twice the rise from 2021 to 2022, when that rise is positive; r is p for 2024 divided by q; delta is p for 2024 minus q. R1 is r of 5 or more, R2 is r from 3 to under 5, D2 is delta of 0.010 or more.

**Ratio tier R1, r at least 5, rare and decaying.** delves, underscores, delved, showcasing, meticulously, delve, intricacies, underscoring, intricate, surpassing, delving, commendable, underscore, excels, garnered, underscored, intricately, realm.

**Ratio tier R2, r from 3 to 5.** encompassed, renowned, grappling, groundbreaking, emphasizing, encompassing, necessitating, offering, revolutionizing, aligning, revolutionize, formidable, showcases, consolidates, emphasising, showcased, surpasses, bolstering, comprehending, endeavors, advancements, heightened, expediting, overlooking, escalating, notable, unveiled, stands, aiding, holds, pioneers, scrutinizing, emerges, pinpointed, fostering, meticulous, advocating, adept, discernible, leveraging, seamlessly, encompass, pivotal.

**Delta tier D1, the authors' ten-word common set.** across, additionally, comprehensive, crucial, enhancing, exhibited, insights, notably, particularly, within.

**Delta tier D2, delta at least 0.010 and replaceable without loss.** additionally, crucial, exhibited, insights, particularly, across, comprehensive, enhance, challenges, notably, enhancing, employed, valuable, strategies, remains, highlights, diverse, offering, highlighting, despite, offers, promising, address, utilizing, thereby, aims, distinct, pivotal, primarily, substantial, effectively, specifically, potentially, techniques, innovative, elevated, precise, employing, enhances, subsequently, contributes, prevalent, facilitating, poses, enabling, elucidate, incorporating, limitations, encompassing, assessments, integrating, capabilities, ultimately, conversely, predominantly, consequently, advancing, leveraging, emphasizes.

**Do not tier as markers.** these, this, while, through, into, including, their, both, using, like, need, research, impact, approach, demonstrated, revealed, outcomes, conditions, conducted, observed, identified, resulting, role, primary, individuals.

## 3. Other-source style words, advisory only

tapestry, testament, vibrant, showcase, intricacy, meticulousness, commendably, garner, elucidation, foster, fosters, leverage, leverages, leveraged, myriad, plethora, holistic, utilize, utilizes, utilization, cutting-edge, navigate, navigating, journey, bolster, bolstered, bolstering, interplay, multifaceted, nuanced, nuance, noteworthy, invaluable, unparalleled, poised, transformative, harness, harnesses, harnessing, seamless, burgeoning, paramount, synergy, empower, elevate, unlock, streamline, endeavor, endeavours, vital, robust.

From Wikipedia's guide and Liang and colleagues 2024. Not in Kobak's excess-vocabulary list. No measured detection signal.

## 4. Phrase templates

Flag: above 3.9 per 1,000 words in an abstract, above 0.76 in a full paper.

it is important to note, it is worth noting, it is worth mentioning, it should be noted, it is crucial to, it is essential to, it is clear that, it is evident that, it is obvious that, in today's fast-paced world, in today's digital age, in the ever-evolving, in the ever-changing, when it comes to, navigating the landscape, navigate the complexities, a testament to, plays a pivotal role, plays a crucial role, plays a key role, plays an important role, underscore the importance, underscores the importance, the transformative power of, seamless integration, rich tapestry, treasure trove, embark on a journey, setting the stage for, left an indelible mark, stands as a, serves as a, acts as a, functions as a, a wide range of, a broad range of, a variety of, in conclusion, in summary, in essence, to summarize, in the realm of, in the landscape of, the landscape of, at the forefront of, a double-edged sword, paradigm shift, shed light on, sheds light on, pave the way for, paves the way for, paving the way for, open up new avenues, new avenues for, hold great promise, holds great promise, has garnered significant attention, garnered significant attention, has attracted considerable attention, of paramount importance, is of great significance, has profound implications, a comprehensive understanding, a holistic approach, an integral part of, an indispensable part of, in light of these findings, taken together, these, collectively, these findings, these findings suggest that, further research is needed, future research should, more research is needed, warrants further investigation, remains an open question, remains poorly understood, little is known about, has been widely used, has been extensively studied, has attracted much attention, as a result, as a consequence, in addition to, on the other hand, by contrast, in contrast to.

Two entries contain a comma of their own: `taken together, these` and `collectively, these findings`. The list mixes strong templates with ordinary connectives such as "as a result" and "on the other hand". Its measured discrimination is weak, AUC 0.548 on abstracts. The threshold is the human 90th percentile, so expect about one flag in ten on human text.

## 5. Meta-discourse frames

Flag: any hit in an abstract or block, above 1.0 per 1,000 words in a full paper.

it is important to note, it is worth noting, it should be noted, it is worth mentioning, it is interesting to note, it must be emphasized, it is necessary to, it is essential to, it is crucial to, it is critical to, it is useful to, it is helpful to, it is appropriate to, it is reasonable to, in conclusion, in summary, to summarize, to conclude, in essence, overall, ultimately, all in all, in short, taken together, collectively, in light of these findings, these findings suggest, these results suggest, these results indicate, our findings suggest.

## 6. Sentence-initial connectives

**Flagged as LLM habits**, above 5.9 per 1,000 words in an abstract, above 2.0 in a full paper: moreover, furthermore, additionally, notably, importantly, crucially, interestingly, ultimately, consequently, overall, in addition, in conclusion, in summary, in essence, significantly, remarkably, surprisingly, in fact, indeed.

**Ordinary connectives**, soft flag below 1.0 per 1,000 in an abstract, below 0.4 in a full paper: therefore, thus, hence, however, nevertheless, nonetheless, meanwhile, subsequently, specifically, particularly, firstly, secondly, thirdly, finally, lastly, similarly, likewise, correspondingly, conversely, instead, further, also, in contrast, by contrast, as a result, as a consequence, on the other hand, that is, for example, for instance, in other words, in general, in practice, in turn, in particular, in short.

A single connective is never a finding.

## 7. Hedging devices

Flag below 2.0 per 1,000 words. Machine text hedges less than human text, which is the opposite of the usual assumption.

may, might, could, would, possibly, perhaps, likely, unlikely, probably, appear, appears, appeared, seem, seems, seemed, suggest, suggests, suggested, indicate, indicates, indicated, tend, tends, tended, assume, assumes, assumed, estimate, estimates, estimated, generally, typically, usually, relatively, somewhat, slightly, approximately, roughly, almost, nearly, arguably, presumably, plausibly, conceivably, potentially, possible, probable, presumable, in general, in most cases, to some extent, in part, partly, it seems, it appears, to a certain extent, broadly, largely, mostly, often, sometimes, occasionally, rarely, seldom.

Known false positives: "may" as a month or a surname, "likely" as an adjective.

## 8. Unsourced appeals to authority, advisory

studies show, studies have shown, research shows, research suggests, research indicates, experts say, experts agree, experts believe, it is widely believed, it is generally believed, it is commonly believed, it is widely accepted, it is generally accepted, some argue, some researchers argue, many believe, many researchers believe, it has been suggested that, it has been argued that, it is well known that, it is known that, there is evidence that, a growing body of, considerable attention has been.

Pair each hit with the sentence's citation. If there is none, give a source that already exists in the paper or delete the appeal.

## 9. Register lists

These are violations, not AI traces.

**Contractions.** Every form: can't, don't, isn't, won't, they're, we've, I'll, it's, that's, there's, let's, I'm. Possessives such as "the model's" are not matched.

**Slang.** gonna, wanna, kinda, gotta, lemme, dunno, y'all, outta, lotta, lol, lmao, omg, tbh, imo, imho, btw, fyi, sus, lit, no cap, cringe, vibes, low-key, lowkey, level up, bounce ideas, hit the books, all-nighter, went nuts.

**Exclamation.** ugh, yikes, oof, sheesh, duh, ouch, wow, huh.

**Conversational.** to be honest, frankly speaking, at the end of the day, the thing is, when it comes to, long story short, pretty much, you know, i mean, let's wrap this up, that checks out, think outside the box, the bottom line is, hands down, no-brainer, game changer, game-changer, comes down to, a whole nother, mind you, go-to.

**Light informal, soft flag.** a lot of, lots of, kind of, sort of, stuff, things, really, basically, literally, quite, huge, big deal, super, totally, definitely, actually, figure out. Check each in context; "actually" and "quite" may be the author's voice.

The four tiers are identical to `COLLOQUIAL_TERMS_EN` in `aigc_scan.py`, and a test pins them together.

## 10. Artifacts, flag on any hit

**Vendor citation markers.** oaicite, turn0search0 and similar, contentReference, attributableIndex, [cite: 3], [span_4], grok_card, bracketed footnote markers in the 【3†L1】 form, [attached_file:2], [web:5].

**Chatbot tracking parameters.** utm_source=openai, utm_source=chatgpt.com, utm_source=copilot.com, referrer=grok.com.

**Chatbot leakage phrases.** I hope this helps, Certainly!, Let me know if, as of my last update, As an AI, I'm sorry, but, I don't have access to, Sure, here's, Here is a comprehensive, Here's a comprehensive, Great question.

**Placeholders.** [insert citation], [citation needed], [Source], [Year], [reference], [TODO], [PLACEHOLDER], [Name], [Author], [Title], [date], [X], 2026-xx-xx, example.com/source1, lorem ipsum.

## 11. Thresholds

Densities are per 1,000 words. A threshold is a measured human percentile, so each flag carries about a 10 percent false-positive rate on human text of the same genre. In a block, only the structural-density, artifact and register rows are scored; the sentence, paragraph and lexical rows are reported as context.

| Dimension | Direction | Abstract or block | Full paper | Human reference |
|---|---|---|---|---|
| Sentence-length CV | AI lower | below 0.21 | below 0.40 | p10 |
| 10th-percentile sentence length | AI higher | above 18 words | above 13 words | p90 |
| Sentence-length spread p90/p10 | AI narrower | below 1.61 | below 2.80 | p10 |
| Adjacent-sentence length change | AI lower | below 0.233 | below 0.441 | p10 |
| Paragraph-length CV | AI lower | not scored | below 0.47 | p10 |
| Runs of 3+ similar paragraphs | AI more | not scored | at 5 or more | p50 2, p90 4 |
| Meta-discourse frames | AI higher | any hit | above 1.0 | 5% of human abstracts |
| Sentence-initial LLM connectives | AI higher | above 5.9 | above 2.0 | p90 |
| Sentence-initial ordinary connectives | AI lower | below 1.0, soft | below 0.4, soft | p10 |
| Sentence-final participial tails | AI higher | above 0.03 of sentences | above 0.031 | 7% of human abstracts |
| Colons | AI higher | above 6.4 | above 9.8 | p90 |
| A, B, and C triples | AI higher | above 16.1 | above 14.8 | p90 |
| Balanced triples | AI higher | above 5.5 | above 8.3 | p90 |
| Copula avoidance | AI higher | above 0.7 | above 0.68 | p90 |
| Negative parallelism | AI higher | above 0.5 | above 0.26 | p90 |
| False ranges | AI higher | above 1.0 | above 0.85 | p90 |
| It is ADJ to/that frames | AI higher | any hit, soft | any hit, soft | near zero |
| Commas per sentence | genre dependent | below 0.43 | above 2.13 | p10 abstracts, p90 full |
| Parentheses | AI lower | below 1.0, soft | not scored | p10 |
| Passive constructions | AI lower | below 4.2 | below 3.4 | p25 abstracts, p10 full |
| Hedging devices | AI lower | below 2.0 | below 2.0 | p10 |
| Nominalizations | outside band | not scored | below 38.6 or above 87.0 | p10 and p90 |
| Phrase templates | AI higher | above 3.9 | above 0.76 | p90 |
| High-tier style words | AI higher in 2023 to 2024 | any hit | any hit | p90 0.00 |
| Mid-tier words | AI higher | above 6.6 | above 4.5 | p90 |
| Moving-average type-token ratio | length dependent | not scored | below 0.70 | p10 |
| Em dashes | style | above 2.0, soft | above 2.1, soft | p90 |
| Chatbot or citation-tool artifacts | no human types these | any hit | any hit | zero in human text |
| Placeholder markup | no human ships these | any hit | any hit | zero in human text |
| Contractions | register violation | any hit | any hit | p90 0.00 |
| Slang, exclamation words and conversational phrases | register violation | any hit | any hit | zero in human academic text |
| Light informal wording | register drift | any hit, soft | any hit, soft | some are ordinary in humanities prose |
| Exclamation marks | register violation | any hit | any hit | zero in human academic text |
| Headings | surface | not scored | above 11, soft | p50 6.7, p90 10.9 |
| List items | surface | not scored | above 21, soft | p50 11.4, p90 21.2 |

Floors: 150 words for an abstract or a block, 300 for a full paper. Below the floor the scanner reports measurements and no flags. Sentence-distribution dimensions need at least 12 sentences, so a short abstract is scored on structure and vocabulary only. Paragraph dimensions need at least 5 paragraphs. Auto mode picks the full-paper set from 400 words and the abstract set from 150.

## 12. Calibration and its limits

- Abstract thresholds: 1,636 human RAID abstracts, with 15,518 machine abstracts for comparison. Human sentence-length CV median 0.335; machine 0.279. Human passive 7.74 per 1,000 words; machine 4.93.
- Full-paper thresholds: 25 arXiv cs.CL papers from December 2026. Human sentence-length CV median 0.474. Em dashes median 0.00, p90 2.09 per 1,000 words.
- RAID's generators are 2023-era. The full-paper sample is one field and may itself contain LLM-assisted writing. No 2025 or 2026 academic corpus with matched human and machine text was available.
- The passive heuristic is a regex with a large stative-participle exclusion list. It counts "is often the case" and "is even" as passive. The thresholds were calibrated with this exact heuristic, so do not tighten it without recalibrating.
- A composite of 21 dimensions reached AUC 0.751 on a fitting half, 0.745 held out and 0.713 length-matched. That is a locator, not a detector. The scanner prints no composite for that reason.

## 13. Not included

The Academic Word List. Karr and colleagues report a correlation of 0.346 with Pangram scores for Academic Word List density, close to the long-token ratio's 0.336, which the scanner already reports as context. Shipping Coxhead's 570 word families raises a licensing question, so the list is left out. If it is added later, report it as context only.

## 14. Update procedure

1. Download `excess_words.csv` from the Kobak repository. It is the published excess list, whose thresholds are a delta above 0.01 or a log ratio above four times the log probability. It is not a p-value-filtered subset, so do not filter it by p.
2. Keep the rows whose type contains "style".
3. Recompute the ratio and delta tiers as in section 2.
4. Update the lists in `scripts/aigc_scan_en.py` and this file together.
5. Recalibrate any threshold whose list changed, using a human control set of the same genre.
6. Run `python3 tests/test_aigc_scan_en.py`.
