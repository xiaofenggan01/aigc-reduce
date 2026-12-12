# Deep AI patterns in English academic prose

> These patterns go beyond what the scanner's thresholds catch. They are the things a trained classifier and a human reviewer both notice. Each entry gives what to look for and what to do.
>
> The patterns are ordered by how much evidence stands behind them. The last two sections are as important as the first: over-correction and artifacts.

## 1. Low structural variation

**What it is.** Section architecture, paragraph lengths and sentence rhythm that are too regular.

**Detect.** Three or more consecutive paragraphs within 15 percent of each other in length. Sentence-length spread p90/p10 below 2.8 in a full paper. The same opener on consecutive sentences.

**Fix.** P1, P5, S5 and S8 in `replacement-tables.md`. Expand the paragraph with the most to say, compress the one with the least, merge a run of short sentences, vary openers.

**Evidence.** Turnitin names "content without a lot of structural variation" as its first false-positive mode. Document structure alone reaches 0.932 AUROC on RAID, above every detector evaluated in the EMNLP 2026 formatting study.

## 2. Literal self-repetition

**What it is.** The same phrase, clause or claim appearing more than once with different words around it.

**Detect.** A sentence that restates the paragraph's opening claim as its closing sentence. The same three-item list twice in one section.

**Fix.** Delete the restatement. Keep one instance of the list.

**Evidence.** Turnitin names "text that literally repeats itself" as its second false-positive mode.

## 3. Paraphrase without new ideas

**What it is.** A sentence that rewords the previous one without adding a fact, a qualification or a step in the argument.

**Detect.** Two adjacent sentences with high lexical overlap and no new content word.

**Fix.** Merge them, or delete the second. If the second sentence carries a real qualification, make that qualification the point of the sentence.

**Evidence.** Turnitin names "text that has been paraphrased without developing new ideas" as its third false-positive mode. This is also exactly what a synonym-swap pass produces.

## 4. Generic opening and closing sentences

**What it is.** An introduction or conclusion sentence that could open or close any paper in the field.

**Detect.** The first two and last two sentences of the document and of each section. "In recent years, with the rapid development of..." "In conclusion, this paper has..." "The future of this field looks promising."

**Fix.** Replace with the specific claim, or delete. See the concluding frames in section 2.3 of the replacement tables, from "In conclusion," to "In the realm of", and the outlook row "The future of X looks promising" in section 2.6.

**Evidence.** Turnitin's 2023-05-24 release note names generic first and last sentences as a false-positive hot spot.

## 5. Meta-discourse frames and stage labelling

**What it is.** The text narrating its own structure instead of making its argument.

**Detect.** "It is important to note that", "It is worth noting that", "This paper aims to", "The remainder of this paper is organized as follows", "In conclusion", "Overall", "Taken together".

**Fix.** Delete the frame and keep the claim. Keep signposting only where it tells the reader what is coming and the venue expects it.

**Evidence.** Fires in 5 percent of human abstracts against 24 percent of machine abstracts on RAID. Human academic writing has more metadiscourse than ChatGPT overall, so this is about frames that add nothing, not about signposting as such.

## 6. Participial -ing tails

**What it is.** A sentence that ends with a comma and an -ing clause that comments on the main clause instead of advancing it.

**Detect.** ", highlighting the importance of...", ", underscoring the...", ", ensuring that...", ", contributing to...", ", reflecting...", ", showcasing...".

**Fix.** Make it a separate sentence, or delete it. If it states a real consequence, say the consequence.

**Evidence.** Instruction-tuned models use present participial clauses at 2 to 5 times the human rate; GPT-4o at 5.3 times, d = 1.38.

## 7. Noun and preposition stacks

**What it is.** Abstract nouns chained by "of" and "the": "the role of the nature of the context within which".

**Detect.** the + noun + of + the + noun + of. ChatGPT prefers noun + preposition bundles such as "the role of" and "the advantage of" over clause-based bundles.

**Fix.** S1 and S2 in the replacement tables. Name the actor and the action.

## 8. Nominalization

**What it is.** Verbs turned into -tion, -ment, -ity, -ance, -ence nouns.

**Detect.** Density outside the human band of 38.6 to 87.0 per 1,000 words in a full paper.

**Fix.** S10, except in Results sections where nominalization is standard.

**Evidence.** Instruction-tuned models use nominalizations at 1.5 to 2 times the human rate, and GPT-4o at 2.1 times.

## 9. "That" clause as subject

**What it is.** A sentence that starts with "That" as a subject: "That the sample was small is unsurprising."

**Detect.** Sentence-initial "That" followed by a lowercase word.

**Fix.** Start with the real subject.

**Evidence.** 2.6 times the human rate, d = 0.77.

## 10. Copula avoidance

**What it is.** Elaborate constructions where "is" would do: "serves as a", "stands as a", "acts as a", "functions as a", "boasts", "features", "offers".

**Fix.** Use "is", "are", "has".

## 11. Negative parallelism

**What it is.** "Not only X but also Y", "It is not just about X, it is Y", "no A, no B, just C".

**Fix.** State the positive claim. Two sentences, or "X and Y".

## 12. False ranges

**What it is.** "From X to Y" where X and Y are not on a meaningful scale.

**Detect.** "from theory to practice", "from macro to micro", "from the individual to the institution".

**Fix.** List the actual scope.

## 13. Rule of three

**What it is.** Arguments forced into groups of three, with items of similar shape.

**Detect.** "A, B, and C" where the three items have the same length and grammatical form, repeated in a paragraph.

**Fix.** Two items, four items, or one item as a clause and the others as phrases.

**Evidence.** Phrasal coordination at 1.9 times the human rate. Triples are also ordinary academic prose, so the scanner flags only above the human 90th percentile.

## 14. Significance inflation

**What it is.** Ordinary facts wrapped in "crucial", "pivotal", "paramount", "a testament to", "has garnered significant attention".

**Detect.** Delete the modifier. If the meaning is unchanged, the modifier was inflation.

**Fix.** Replace with the specific consequence, or delete.

## 15. Synonym cycling

**What it is.** The same object or measure called by three different names across a paper.

**Detect.** "gel", "colloid", "hydrogel" for one material; "hardness", "firmness", "resistance to deformation" for one measure.

**Fix.** One term, used throughout. Do not create cycling in the other direction either.

## 16. Vague attribution

**What it is.** "Studies have shown", "It is widely recognized", "Many experts believe", "Observers have cited", with no citation.

**Fix.** Name the studies, or delete. Never invent a citation. If the source has no citation for the claim, the claim goes.

## 17. Formulaic challenges and conclusions

**What it is.** "Despite its X, Y faces several challenges. Despite these challenges..." and "The future of X looks promising."

**Fix.** P5 and the outlook rows in the replacement tables. Name the specific constraint and the specific consequence.

## 18. Over-correction: the humanizer signature

**What it is.** An edit that makes the text look human by making it worse.

**Detect.** Contractions, slang, fillers, rhetorical questions, exclamation marks, em dashes stacked for rhythm, fragments, deliberate typos, casing changes, homoglyphs, zero-width characters, whitespace padding.

**Fix.** Revert. These are register errors, and Pangram's humanizer head names typo injection, casing changes, synonym substitution and homoglyph attacks as the transformations it is trained to catch.

**Evidence.** In the Karr study, a commercial humanizer moved the text in the opposite direction of the register floor: academic vocabulary down, long words down, word count up. Pangram 4 classifies humanized text as AI 97.67 percent of the time.

## 19. Artifacts

**What it is.** Leftovers from a chatbot or a citation tool.

**Detect.** `oaicite`, `turn0search0`, `contentReference`, `[cite: 3]`, `utm_source=chatgpt.com`, "I hope this helps", "Certainly!", "[insert citation]", "2026-xx-xx", "example.com/source1".

**Fix.** Remove. No human types these, so they are unambiguous evidence of machine processing. The scanner reports them as a flag, not as a score.

## Do not flag

These are features of human academic writing. A scanner or an editor that treats them as AI traces produces the false positives users complain about.

- **Passive voice in Methods and Results.** Convention, and human text uses more agentless passive than machine text.
- **Nominalization in Results and Discussion.** Standard.
- **First person in the humanities and social sciences.** "I argue" is standard in published work.
- **Short sentences.** Human text has more of them than machine text. Never edit them away.
- **A single connective.** "Moreover" once in a paper is ordinary.
- **Latin abbreviations.** e.g., i.e., cf., et al., viz., sic, vs., ca., ibid., op. cit. Preserve them; never expand or contract. Guidance on e.g. and i.e. is contested across venues.
- **Plain or restricted vocabulary.** A smaller, well-attested lexicon is authentic, especially for non-native writers.
- **Perfect grammar.** Wikipedia's guide lists it as an ineffective indicator.
- **Bland prose on its own.** Ineffective as an indicator.
- **A repeated term.** Consistency, not a defect.
- **"It is important to note" on its own.** Corpus work found students using clause-based bundles like this more than ChatGPT. Soft-flag it; the real tell is the noun and preposition stack behind it.
- **Structured-abstract labels** and standard IMRaD headings.
- **A paper map in a venue that expects one.**

## Sources

- Turnitin AI writing report and FAQ, for the named false-positive modes.
- Dutta Chowdhury and colleagues, Findings of EMNLP 2026, for the surface-form evidence.
- Reinhart and colleagues 2025, PNAS 122(8) e2422455122, for participial clauses, nominalization, that-clauses, phrasal coordination and agentless passive.
- Kobak and colleagues 2025, Science Advances 11(27) eadt3813, for excess vocabulary.
- Pangram 4, arXiv:2607.27183, for the humanization signature list.
- Karr and colleagues 2026, arXiv:2608.11256, for the humanizer shift and the discipline baseline.
- Wikipedia, "Signs of AI writing", for the ineffective-indicator list.
