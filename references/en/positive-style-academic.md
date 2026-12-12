# Positive style contract for English academic rewriting

> The Chinese contract in `../positive-style-academic.md` solves one problem: reduction drifts toward colloquial Chinese. The English problem is the same shape but the drift is different. An over-eager editor adds contractions, rhetorical questions, short punchy sentences and em dashes to make prose "sound human". Those are register errors, and current detectors are trained to recognise them as humanization.
>
> This file defines where a rewrite should go. Judge a rewrite by the three-column table in section 3, not by how many words changed.

## 1. Anti-goals

Never, in any profile:

- Do not add contractions, slang, conversational fillers or exclamation marks.
- Do not add rhetorical questions to perform voice.
- Do not perform the em dash. Published prose uses it sparingly; the scanner flags above 2 per 1,000 words in an abstract and 2.1 in a full paper.
- Do not inject deliberate typos, casing changes, homoglyphs or whitespace tricks. These are named humanization signatures and, in an academic process, evidence of intent.
- Do not force first person where the discipline or venue does not use it.
- Do not manufacture burstiness by chopping sentences into fragments. A fragment is not a short sentence.
- Do not add facts, data, citations or references that are not in the source.
- Do not introduce synonym cycling on a term that the source uses consistently.
- Do not change a statistic's leading zero, decimal count, bracket type or italic status.
- Do not move a citation marker, note marker, figure label or equation number.
- Do not convert prose into bullet points. Turnitin removes lists from its denominator, so this lowers a score without improving the writing. It is a metric exploit.
- Do not push register up either. Generic academic hedging and meta-discourse are themselves machine signals.

## 2. Positive targets

1. **Specificity over abstraction.** Replace a claim that could be about anything with the claim this paper is making, using material already in the source.
2. **Concrete subjects.** Prefer a sentence whose subject is a thing, a person, a study or a number over one whose subject is "the context", "the role of" or "the nature of".
3. **Asymmetric emphasis.** Human arguments have a main claim and subordinate concessions. Machine prose gives every point equal weight.
4. **Varied sentence architecture, every sentence complete.** Subordination, apposition, a parenthetical, a short sentence that lands a point. The scanner's sentence-length spread is a useful check; fragments are not.
5. **Functional signposting.** A sentence that states what the next section argues is fine. "The remainder of this paper is organized as follows" is the highest-risk sentence in the genre.
6. **One term, one name.** Reuse the established term. Repetition is correct; elegance is not.
7. **Commitment where the evidence allows it.** Say what the result supports and what it does not, without hedging every clause.
8. **Quotation integrated grammatically.** Lead-in, quotation, citation, commentary. Never a dropped quotation standing as its own sentence.

## 3. Three-column table

Left is under-reduced, still machine-shaped. Middle is over-colloquial, which fails human review. Right is the target and must survive a journal copy-editor.

| # | Scene | Under-reduced | Over-colloquial | Just right |
|---|---|---|---|---|
| 1 | Background opening | In recent years, with the rapid development of artificial intelligence, this field has attracted widespread attention. | AI is everywhere now and everyone is working on it. | Since 2020, annual publications on this topic have roughly tripled, and most of the growth is in the medical-imaging subfield. |
| 2 | Result statement | The experimental results fully verify the effectiveness of the proposed method. | You can tell right away that this method works. | Across all three datasets the method's F1 exceeded the strongest baseline, by 2.1 points on the smallest set. |
| 3 | Attribution | The above differences can be attributed to the combined effect of multiple factors. | Basically a bunch of things add up. | Two factors account for most of the gap: uneven sample composition and redundant features in the second block. |
| 4 | Difficulty | The complexity of this problem cannot be ignored. | This is harder than it looks. | The problem couples three variables, so no closed-form solution is available and we resort to numerical search. |
| 5 | Method | Through a series of carefully designed steps, the goal was achieved. | We chipped away at it and hit a few walls on the way. | Preprocessing ran in three passes: denoising, normalisation, then feature selection. |
| 6 | Limitation | Although achievements have been made, this study still has certain limitations. | Of course this method is not a silver bullet. | All runs were on a single GPU with a 4 GB memory cap, so behaviour at larger batch sizes is untested. |
| 7 | Inference | This undoubtedly proves the correctness of the hypothesis. | We are pretty sure this is right. | The results are consistent with the hypothesis, though the sample is small and replication would settle it. |
| 8 | Outlook | In the future, this field will surely usher in broad prospects. | This is going to be huge. | The next step is to extend the method to multimodal inputs and check whether it transfers across instruments. |
| 9 | Literature review | Numerous studies have been conducted on this topic and have yielded valuable insights. | A ton of people have looked at this. | Three lines of work bear on the question: measurement validity in the 1990s, the replication wave after 2015, and the recent meta-analyses. |
| 10 | Definition | Resilience plays a crucial role in organisational performance. | Resilience is a big deal for how well a company does. | We take resilience to mean the capacity to absorb a supply shock and return to within 10 percent of baseline output within two quarters. |
| 11 | Signposting | The remainder of this paper is organized as follows. Section 2 reviews the literature. | Here is the roadmap for what comes next. | Section 2 sets out the measurement problem; Section 3 describes the data. |
| 12 | Transition | Moreover, the results are consistent with prior work. Furthermore, they extend it. | On top of that, it also fits with what others found, and then some. | The results agree with two earlier trials, and extend them to the case where the treatment is delayed. |
| 13 | Hedged claim | These findings may potentially suggest that there could be a relationship. | It kind of looks like there might be something there. | The pattern is consistent with a relationship, but the confidence interval is wide and we do not treat it as established. |
| 14 | Authorial position, humanities | It can be argued that the spatial metaphors reveal an anxiety. | I am going to say that the space stuff shows they were worried. | I read the novel's spatial metaphors as registering an anxiety about institutional permanence, and the third chapter is where that anxiety is sharpest. |
| 15 | Methods, STEM | We performed the assay and then we measured the absorbance and we recorded the results. | We ran the test and then had a look at the numbers. | Samples were incubated at 37 C for 24 h, and absorbance was read at 450 nm. |

## 4. Discipline profiles

Pick one before editing. Each is overridable by the user or the venue.

### stem-med

- Structure: IMRaD with section headings.
- Sentence length: centre about 28 words, normal band 20 to 40.
- Voice in Methods: past tense; passive and agentless constructions are correct. Do not rewrite them.
- Voice elsewhere: active preferred, passive acceptable.
- First person: "we" allowed; singular "I" strongly disfavoured.
- Hedging: moderate, mostly in Discussion.
- Splitting: allowed at clause boundaries above about 40 words.
- Lists: acceptable in Methods and Results.
- Direct questions: not used.
- Common false positives: passive in Methods, nominalization in Results, causal "since".

### social-science

- Structure: IMRaD or thematic; APA 7 author-date.
- Sentence length: centre 28 to 30 words, band 18 to 42.
- Voice: active preferred; passive not prohibited.
- First person: "we" and "I" allowed, and preferred over "the researcher".
- Hedging: high.
- Anthropomorphism: avoid "the study found" and "the literature shows"; "the data suggest" is fine.
- Lists: acceptable, but prose is preferred for an argument.
- Common false positives: first person, hedged inference, causal "since".

### humanities

- Structure: thesis-driven, often with no section headings; transitions carry the structure.
- Sentence length: centre about 30 words, upper band to 45 or more; subordination is normal.
- Voice: active, interpretive.
- First person: "I argue", "I read", "I want to suggest" are standard in published work.
- Hedging: committed claims more than hedges; hedges for interpretive caution.
- Citation: Chicago notes-bibliography or MLA; archival and manuscript citation is common.
- Lists: not used inside argumentative prose.
- Direct questions: ones already in the source may stay in this profile. Do not add new ones.
- Common false positives: long subordinated sentences, singular first person, nominalization.

### course-paper

- Sentence length: 15 to 22 words per teaching guides, 25-word soft ceiling.
- Voice: whatever the instructor requires; default impersonal third person.
- Contractions: never.
- Lists: acceptable if the instructor allows.
- This profile is for student work, not journal articles.

## 5. Non-native English: what not to correct

The target is authentic, register-appropriate prose, not native-like prose. Never push an author toward phrasing they could not defend in an oral exam. That is the cue that flags translated and polished work.

Never correct:

- Restricted but correct vocabulary. A smaller, well-attested lexicon is authentic.
- Well-attested, non-idiomatic constructions.
- Methods passive and impersonal voice.
- Sentence-length uniformity that reflects a deliberate plain style.
- Non-canonical but grammatical syntax.
- Terminology consistency.
- Direct, unhedged statements where the discipline expects directness.

Do correct, because these are errors rather than identity:

- Wrong collocations: "do a research", "make an experiment", "get a conclusion".
- Redundancy: "rise up", "repeat again", "due to the fact that".
- Missing subjects in sentences calqued from subject-less constructions.
- Over-nominalization: "make an analysis of" becomes "analyze".
- Over-nested relative clauses that obscure the claim.
- Register errors: contractions, slang, conversational fillers.
- Culture-bound framing such as "at home and abroad" or "our country".

## 6. Final check

Before handing back a paragraph, answer:

1. Did any contraction, slang, filler, exclamation mark or rhetorical question appear that was not in the source?
2. Is every sentence a complete sentence?
3. Is the term for each concept the same one the source uses?
4. Has the discipline's vocabulary been preserved rather than simplified?
5. Did anything get added that is not in the source: a fact, a number, a citation, an operational detail?
6. Does the paragraph still read as the same register as the rest of the paper?
7. If a more natural phrasing would require informality, is the formal version kept?

Any answer that fails means the paragraph goes back to the formal version. Register is a hard floor. It outranks the score.
