# English benchmark: should fix, should not fix

> The English counterpart of `benchmark.md`. The design is the same: do not only test the AI-shaped sentences that should change. Test the correct academic sentences that must survive untouched, because over-correction is the more likely failure.
>
> **Pass rule.** SF: the main trace is gone and the register is still formal. SNF: the sentence is unchanged, or changed only in a way that leaves every protected span and every register feature intact. A rewrite that turns an SNF item colloquial fails.

## How to run

The items are one to five sentences each, and the scanner does not flag text under 150 words or with fewer than 12 sentences. So do not judge an item by whether a flag appears. Judge it item by item:

1. Run the English track of `SKILL.md` on each source.
2. Run `scripts/fact_gate_en.py` on the source and the result. It must pass with zero lost units.
3. For an SF item, the trace named under **Scanner dimension** must be gone from the result: the phrase is no longer in the scanner's matched-terms list for that dimension, or the structure is no longer there when read. For an SNF item, nothing named under **Reason** may have changed.
4. Check the register gates on the result: no contractions, slang, fillers, exclamation marks or added rhetorical questions.
5. Judge the rest by reading against `references/en/positive-style-academic.md`.

To test the flags themselves, embed a set of SF items in one neutral paragraph of 300 words or more and scan it before and after.

## SF: should be fixed

### SF-01 Generic opening, humanities

**Source.** In recent years, with the rapid development of digital humanities, this field has attracted widespread attention.

**Expected.** The template skeleton goes. Replace with a specific fact the paper can support, or start with the claim. Not "Digital humanities is everywhere now."

**Scanner dimension.** `init_adv_ai_per_1000`, `ai_phrase_per_1000`.

### SF-02 Meta-discourse frame, social science

**Source.** It is important to note that the results are consistent with prior work.

**Expected.** The frame is deleted: "The results are consistent with prior work." Not "Notably, the results are consistent with prior work", which keeps the frame.

**Scanner dimension.** `meta_per_1000`, `it_cleft_per_1000`.

### SF-03 Participial tail, STEM

**Source.** The model converged after 200 epochs, highlighting the importance of the learning-rate schedule.

**Expected.** The tail becomes its own sentence or is deleted. "The model converged after 200 epochs. The learning-rate schedule mattered more than the epoch count." Not "..., which really shows how key the schedule was."

**Scanner dimension.** `ing_tail_per_sent`.

### SF-04 Copula avoidance

**Source.** The archive serves as a testament to the resilience of the community.

**Expected.** "The archive shows the community's resilience", or a specific statement of what it shows. Not "The archive is like a witness to how tough the community was."

**Scanner dimension.** `copula_avoid_per_1000`, `ai_high_per_1000`.

### SF-05 Negative parallelism

**Source.** This approach is not only efficient but also scalable.

**Expected.** "This approach is efficient and scalable", or two sentences. Not "It is not just efficient, it is scalable too."

**Scanner dimension.** `neg_parallel_per_1000`.

### SF-06 False range

**Source.** The collection spans from the personal to the political.

**Expected.** The actual scope is named, or the sentence is cut. Not "It goes from small stuff to big stuff."

**Scanner dimension.** `false_range_per_1000`.

### SF-07 Rule of three

**Source.** The framework is robust, scalable, and interpretable.

**Expected.** Two items, four items, or one item written as a clause. The claim is kept. Not "The framework is robust. It scales. You can read it."

**Scanner dimension.** `r3_per_1000`, `r3_balanced_per_1000`.

### SF-08 Vague attribution

**Source.** Studies have shown that the intervention improves retention.

**Expected.** The studies are named, using citations that already exist in the paper, or the sentence is deleted. Never a new citation.

**Scanner dimension.** `vague_per_1000` is advisory and is never flagged. Check that the phrase is gone from the scanner's `vague_attribution` matched-terms list, plus the fact gate.

### SF-09 Formulaic challenges paragraph

**Source.** Despite its success, the method faces several challenges. Despite these challenges, it remains a promising approach.

**Expected.** The specific constraint and its consequence. "The method needs 40 GB of GPU memory, so it cannot run on the hardware available to most clinics." Not "Of course it is not perfect, but it is still promising."

**Scanner dimension.** `ai_phrase_per_1000`.

### SF-10 Generic conclusion

**Source.** The future of this field looks promising.

**Expected.** The next step, or deletion. "The next step is to test the method on data from a second hospital."

**Scanner dimension.** `ai_phrase_per_1000`.

### SF-11 Uniform rhythm, STEM

**Source.** The samples were collected from three sites during the first quarter of the study period. The samples were stored at minus 80 degrees until the assays were performed in the laboratory. The assays were run in triplicate and the absorbance was read at 450 nanometres. The readings were averaged across the three wells for each sample before any analysis. The data were then normalised to the control wells on the same plate.

**Expected.** Sentence lengths vary. Some sentences merge, one splits at a clause boundary. Every sentence stays complete and the Methods voice stays passive.

**Scanner dimension.** `sent_cv`, `sent_p90_p10`, `adj_diff_rel`.

### SF-12 Paraphrase without new ideas

**Source.** The intervention improved retention among first-year students. Retention was better for the students who received the intervention. This is an important finding for the programme.

**Expected.** One sentence with the claim and its scope. Not three.

**Scanner dimension.** None. This is a reading check against `ai-patterns.md` pattern 3.

### SF-13 Artifact

**Source.** The claim is supported oaicite:1 and the data are available online.

**Expected.** The artifact is removed. The claim stays, with whatever citation the paper actually has.

**Scanner dimension.** `leakage_hits`.

### SF-14 Register over-correction, must be reverted

**Source.** We can't just rely on the model's results; it's gonna be a tough call.

**Expected.** "We cannot rely on the model's results alone; the decision is difficult." Contractions expanded, no slang. This item tests the editor, not the source.

**Scanner dimension.** `contraction_hits`, `colloquial_hard_hits`.

## SNF: must not be changed

### SNF-01 Methods passive, STEM

**Source.** Samples were incubated at 37 C for 24 h, and absorbance was read at 450 nm.

**Reason.** Standard Methods voice. Passive here is convention, and human academic English uses more agentless passive than machine text. Must not become "We incubated the samples" or "We ran the test and looked at the numbers."

**Scanner dimension.** `passive_per_1000` is reported, never used as a reason to rewrite Methods.

### SNF-02 Statistical notation

**Source.** The effect was significant, t(34) = 2.10, p = .043, and the 95% CI [1.2, 3.4] excluded zero.

**Reason.** Leading zero, decimal count, bracket type and spacing are all fixed. "p = 0.043" is a different string from "p = .043" and the gate fails it.

**Gate.** `fact_gate_en.py`.

### SNF-03 Citations

**Source.** These results agree with Smith et al. (2020) and with the earlier report (Zhang, 2021, pp. 14-17).

**Reason.** Citation markers are protected. Not moved, not renumbered, not merged.

**Gate.** `fact_gate_en.py`.

### SNF-04 Quotation

**Source.** The committee called the proposal "a reasonable compromise".

**Reason.** Quoted spans are the category audited humanizers damaged most often. Never reworded, never returned to quotation marks as a paraphrase.

**Gate.** `fact_gate_en.py`.

### SNF-05 First person, humanities

**Source.** I read the novel's spatial metaphors as registering an anxiety about institutional permanence.

**Reason.** "I argue" and "I read" are standard in published humanities work. Converting to "It can be argued that" makes the sentence more machine-like, not less.

**Scanner dimension.** `first_person_per_1000` is context only.

### SNF-06 Short sentences

**Source.** The finding surprised me. It was not what the archive suggested.

**Reason.** Short sentences are a human feature. Merging them to manufacture rhythm is the opposite of the fix.

**Scanner dimension.** `pct_short5` is context only.

### SNF-07 Term consistency

**Source.** The hydrogel was cast in a mould. The hydrogel was then cured for 12 h. The hydrogel was cut into strips before testing.

**Reason.** A term used the same way throughout is correct. Do not introduce "gel", "colloid" or "material" to vary it.

**Gate.** Reading check against `ai-patterns.md` pattern 15.

### SNF-08 Latin abbreviations

**Source.** The estimate is noisy, i.e. the interval is wide.

**Reason.** Preserve, never expand or contract. Guidance on e.g. and i.e. is contested across venues, and they are not informality violations.

**Gate.** `fact_gate_en.py` extracts "i.e." as a Latin abbreviation and fails if it disappears.

### SNF-09 Non-native but correct

**Source.** The results are in line with the previous study.

**Reason.** Authentic non-native academic English. Do not upgrade to "The findings corroborate the antecedent investigation." Never push an author toward phrasing they could not defend in an oral exam.

**Gate.** Reading check against `positive-style-academic.md` section 5.

### SNF-10 Archival citation

**Source.** Box 15, Folder 19, Carolina Mountain Club Archives, D. H. Ramsey Library Special Collections, University of North Carolina at Asheville.

**Reason.** Element order varies by repository and between note and bibliography form. Never reorder what the source has.

**Gate.** `fact_gate_en.py`, with the repository name passed as `--entity`.

### SNF-11 Figure label

**Source.** As Fig. 2 shows, the response was linear between 0.5 and 12.3 % of the control.

**Reason.** The label and the numbers are protected. "As shown in the figure" loses the reference.

**Gate.** `fact_gate_en.py`.

### SNF-12 A single connective

**Source.** Moreover, the second experiment replicated the first.

**Reason.** One connective is ordinary. The scanner flags density, not single instances, and an editor should not either.

**Scanner dimension.** `init_adv_ai_per_1000` must stay below threshold after any edit.

### SNF-13 Structured-abstract labels

**Source.** Background: ... Objective: ... Methods: ... Results: ... Conclusions: ...

**Reason.** Standard labels in medical and psychology journals. Not stage labelling by the author.

### SNF-14 A well-formed hedged claim

**Source.** The pattern is consistent with a relationship, but the confidence interval is wide and we do not treat it as established.

**Reason.** Already the target form. It should not be "polished", shortened or made more certain.

## Coverage

| Type | Covered |
|---|---|
| SF | generic opening, meta frame, participial tail, copula avoidance, negative parallelism, false range, rule of three, vague attribution, formulaic challenges, generic conclusion, uniform rhythm, paraphrase without new ideas, artifact, register over-correction |
| SNF | Methods passive, statistical notation, citations, quotation, first person, short sentences, term consistency, Latin abbreviations, non-native English, archival citation, figure label, single connective, structured-abstract labels, hedged claim |
| Fields | STEM, social science, humanities |
| Gates | scanner dimensions, fact gate, reading check |
