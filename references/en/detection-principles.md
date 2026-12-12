# Detection principles: English-language detectors

> Scope: AI-text detectors used by universities, journals and conferences on English prose. Last verified 2026-12-12.
>
> Vendor numbers are vendor claims unless a source is named. Where a claim is load-bearing for this skill, the evidence status is given.

## 1. What each detector scores

| Detector | Unit scored | Threshold | Document score | Minimum length | Excluded from scoring | Anti-rewrite layer |
|---|---|---|---|---|---|---|
| Turnitin, English | Sentence, scored in context with the surrounding text | Undisclosed per-sentence threshold; document scores of 1 to 19 percent are withheld as an asterisk | Share of evaluated sentences above threshold | 300 words of prose, 30,000 maximum | Lists, headers, references and bibliographies, data tables, formulas, code, bullet points | AI paraphraser and bypasser detection, English only, merged into the single AI figure since 2025-08-27 |
| Pangram 4 | Window of 250 to 350 words | Window probability above 0.75 is flagged | Share of windows flagged | Short text degrades | None documented | Humanizer head: document-level four-way classification into human, AI-generated, humanized-AI, mixed |
| GPTZero | Document, then paragraph, then sentence, accuracy falling in that order | Confidence bands | Human-only, mixed, AI-only, plus class probabilities | More text is more accurate | None documented | Paraphraser Shield against paraphrasing and homoglyph attacks |
| Copyleaks | Phrase level and document | Sensitivity modes | Probability | Recommends 350 words or more | None documented | States that it catches spinners and deliberate typos |

The unit matters. A character-level modification rate has no defined meaning against any of these. Changing 40 percent of the characters inside one sentence can leave every sentence and every window exactly where it was.

## 2. Turnitin

From Turnitin's own documentation:

- The model is a transformer trained on word-probability sequences. It "is not explicitly programmed to evaluate specific signals such as 'burstiness,' 'perplexity,' or other individual metrics."
- The score "should not be used as the sole basis for action or a definitive grading measure."
- The claimed false-positive rate of less than 1 percent applies to documents scoring above 20 percent. Scores from 1 to 19 percent are withheld.
- Since 2023-12-06 the model detects AI text run through word spinners. Since 2025-08-27 it detects AI bypasser tools, and those hits are folded into the AI figure. This layer is English only. Turnitin will not name the tools it detects.
- Grammarly's spelling, grammar and punctuation corrections are not targeted. Grammarly's generative features are.
- The English model was updated on 2025-10-14, 2026-02-12 and 2026-10-14. Updates do not retroactively change earlier reports.

Turnitin's named false-positive modes, verbatim:

1. "content without a lot of structural variation"
2. "text that literally repeats itself"
3. "text that has been paraphrased without developing new ideas"
4. generic first and last sentences: "higher incidence of false positive detection in the first few or last few sentences of a document"
5. short documents, where "the prediction will be mostly 'all or nothing'"

These are the only vendor-documented list of what to fix. All five are structural. None is about vocabulary.

## 3. Pangram

- Windows of 250 to 350 words. A window above 0.75 is flagged.
- The humanizer head targets, verbatim: "deliberate typo injection, casing changes, synonym substitution, homoglyph attacks, and transformations produced by services that advertise humanization or AI-detector evasion."
- Measured: humanized text is classified as AI 97.67 percent of the time. Text rewritten by an agent skill built to remove AI writing signs was missed at a rate of 0.430 percent across 10,223 documents.
- Explicitly not humanization: "PDF-extraction errors, copy-and-paste corruption, OCR errors, and encoding or Unicode-normalization problems."

The practical consequence: a document labelled humanized can score worse than an untouched AI document.

## 4. What the evidence says moves a score

**Provenance is the discriminator.** NeurIPS 2026 calibrated Pangram against 12 AI-use scenarios on known-human text, 10 samples each. Proofreading and light copyediting of human text were not flagged "despite a substantial change in the text." Minor human edits to an AI-authored passage were flagged as clearly impermissible. AI completions of 20 percent or less of a document were never flagged. The discriminator is who wrote the underlying prose, not how much it was edited.

**Unguided paraphrase can raise detection, and the direction depends on the detector.** In RAID, synonym substitution raised the detection rate of two of six detectors, a GPT-2-trained RoBERTa from 56.7 to 79.4 percent and Originality from 85.0 to 96.5 percent, and lowered it on the other four, by 3 to 36 points. In Adversarial Paraphrasing, NeurIPS 2025, simple paraphrasing increased the true-positive rate at 1 percent false positives by 8.57 percent on RADAR and 15.03 percent on Fast-DetectGPT.

**Detector-guided paraphrase works, and an agent skill cannot run it.** The same paper reports an average reduction of 87.88 percent when the detector is in the loop. That method is a decoding-time beam search that needs access to token probabilities. An agent rewriting text has no such access.

**Word-level substitution helps zero-shot detectors and barely touches trained ones.** Under two-sided evaluation, Shill and Nandi 2026 found synonym substitution effective on Binoculars, whose true-positive rate at 1 percent false positives fell from 0.74 to 0.30, while trained classifiers were nearly unaffected. Turnitin, GPTZero and Pangram are trained classifiers.

**Light AI polishing of human text is the most penalised behaviour.** Wang and colleagues 2025 took human research letters classified 97 to 100 percent human, ran one ChatGPT-4o pass for "readability and flow", and 75 to 85 percent were reclassified as AI. Karr and colleagues 2026 reproduce the effect at 73.7 to 92.4 percent on published abstracts.

**A full rewrite is the only arm that moved a trained detector in a small pilot run for this project, and it is expensive.** On 12 abstract pairs scored with a RAID-trained DeBERTa-v3-large:

| Arm | Mean score | Still flagged | Cost |
|---|---|---|---|
| No edit | 0.9985 | 12 of 12 | none |
| Deterministic lexical table | 0.9929 | 12 of 12 | none |
| Deterministic structural rules | 0.9979 | 12 of 12 | none |
| Both | 0.9871 | 12 of 12 | none |
| Conservative model rewrite | 0.4212 | 4 of 12 | fails in the humanities |
| Full model rewrite | 0.0512 | 0 of 12 | 0.62 times the length, 67 percent proper-noun retention, 16.3 words per sentence against 25.8 |

The pilot is small: 12 abstracts of 100 to 200 words, one open detector, one model writing both the AI text and the rewrites, not pre-registered. It is not evidence about Turnitin. It is evidence that the Chinese skill's deterministic mechanism, ported to English, moves a trained detector by about 0.01. Its scripts and corpus are not published with this repository.

**The arithmetic of a Turnitin target.** Turnitin's score is a share of sentences. On that definition, taking a document from 70 percent to below 20 percent means flipping about 51 percent of all sentences, or about 73 percent of the flagged ones, at any document length. This is arithmetic on the definition, not a measurement. It assumes every edited sentence leaves the flagged set and that no unflagged sentence is pushed over the threshold, and the second assumption is optimistic. Either way it is a rewrite, not an edit pass.

**Noise.** A rough estimate, not a measurement: on a 5,000-word document of about 250 sentences, ordinary sampling noise alone is around 6 percentage points at a 70 percent score, and around 13 points on 1,000 words. Treat a change of that size as no change. Sentence scores depend on context, so the true band is wider.

## 5. What does not move a score

- **Burstiness engineering.** Turnitin states that burstiness is not evaluated. The measured human-AI gap in sentence-length variation collapses under shortcut control. Forcing long-short alternation is its own regularity.
- **Em dash removal.** Em dashes are near zero in both human and machine abstracts, and the median in human full papers is 0.00 per 1,000 words.
- **Passive to active.** Human academic English uses more agentless passive than GPT-4o, which Reinhart and colleagues 2025 measured at about half the human rate; Llama base models are closer to human rates. Methods passive is a convention.
- **AI vocabulary lists.** In the pilot described in section 4 the existing list fired 0.58 times per AI abstract and 0.42 times per matched human abstract. On RAID abstracts the high tier fired in 3 percent of human and 4 percent of machine texts.
- **Homoglyphs, zero-width characters, whitespace padding, deliberate typos.** Defeated by current detectors, named as humanization signatures, and treated as evidence of intent in an academic-integrity process.

## 6. Discipline baseline

Karr and colleagues 2026 scored 642 published abstracts. Pangram flagged 2.1 percent of chemistry abstracts, 26.6 percent of theology abstracts and 24.1 percent of political science abstracts. The correlate is lexical abstraction, not authorship:

| Feature | Correlation with Pangram score | Correlation with GPTZero score |
|---|---|---|
| Academic Word List token ratio | 0.346 | 0.320 |
| Long-token ratio, 10 characters or more | 0.336 | 0.304 |
| Numeric token ratio | −0.146 | −0.171 |
| Non-alphabetic token ratio | −0.149 | −0.197 |

All p below 0.001. A humanities paper scoring in the twenties is unremarkable for its field. Never tell a humanities author to reduce their academic vocabulary.

## 7. Safe harbours and unsafe practices

| Practice | Detector | Evidence |
|---|---|---|
| Proofreading human text: spelling, punctuation, grammar, citation format | Pangram | Not flagged, 10 samples |
| Light copyediting of human text: clarity, concision, sentence-level polish | Pangram | Not flagged, 10 samples |
| AI completion of 20 percent or less of a document | Pangram | Never flagged, 10 samples |
| Grammarly grammar, spelling and punctuation correction | Turnitin, Copyleaks | Vendor statements |
| Grammarly generative features: drafting, paraphrasing, summarising | Turnitin, Copyleaks | Likely flagged, vendor statements |
| LLM translation of a human draft | Copyleaks | Vendor statement that it can be flagged |
| Minor human edits to an AI-authored passage | Pangram | Flagged, 10 samples |

## 8. What protects a flagged author

Institutions that have moved away from detector scores accept process evidence:

- Version history with a pre-AI checkpoint, a post-AI checkpoint and the final submission. This is what NeurIPS accepted on appeal.
- Drafts, revision history, document metadata.
- Outlines, research notes, source verification.
- In-class writing samples and an oral conference.
- Contrary detector reports. A New York court annulled a finding in January 2026 because the university did not consider two of them.

Observed outcomes: 18 of 60 NeurIPS appellants were overturned. A state university's AI hearings found 33 percent of cases not responsible for lack of corroborating evidence.

## 9. How to report a detector number

- Name the detector, its model-update date and the submission date.
- Say whether the number is a vendor claim, an independent measurement or your own test.
- Give the operating point: true-positive rate at which false-positive rate, where the threshold was fitted, one-sided or two-sided.
- Never convert a number from one detector into a number for another. The same human manuscript scored between 0 and 81 percent across five detectors on the same day.
- Re-baseline the original under the current model before claiming any change.

## Sources

- Turnitin AI writing detection FAQ, AI writing report and model release notes on guides.turnitin.com, fetched 2026-12-10.
- Pangram 4, arXiv:2607.27183.
- NeurIPS 2026 Position Paper Track, blog posts of 2026-06-02 and 2026-12-04.
- Karr and colleagues 2026, arXiv:2608.11256.
- Wang and colleagues 2025, JAAD International 22:23-25.
- Van Vlasselaer and colleagues 2026, International Journal for Educational Integrity 22:16.
- Kobak and colleagues 2025, Science Advances 11(27) eadt3813.
- Reinhart and colleagues 2025, PNAS 122(8) e2422455122.
- Dutta Chowdhury and colleagues, Findings of EMNLP 2026, aclanthology.org/2026.findings-emnlp.1051.
- Shill and Nandi 2026, arXiv:2610.18151.
- RAID, ACL 2024, aclanthology.org/2024.acl-long.674.
- Adversarial Paraphrasing, NeurIPS 2025, arXiv:2506.07001.
- Humanized but Still True, arXiv:2611.00359.
- Liang and colleagues 2023, Patterns 4(7) 100779.
