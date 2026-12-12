# Replacement tables for English

> This is the English counterpart of `../replacement-tables.md`. Read the rules in section 1 before using any row.

## 1. How to use these tables

- **Candidates, not substitutions.** Every target must be checked against the sentence's actual claim and against the protected spans in `protected-spans.md`. A row is a prompt for an edit, never a blind find-and-replace.
- **Never the same target twice in a row.** If the same source string appears three times, three different edits are needed, or the sentence should be restructured instead.
- **Know what the table can do.** Word-level substitution is the best-studied and best-defended edit class. It moves zero-shot detectors and barely touches trained ones, which is the family Turnitin, GPTZero and Pangram belong to. Treat the tables as a style instrument with a small measured effect on scores, not as the lever.
- **Do not pad.** If a sentence has no trace, leave it. Coverage is reported, not targeted.
- **Do not push register in either direction.** The tables remove templates. They do not add informality, and they do not add generic academic hedging.

## 2. Phrase and frame mappings

"delete" means remove the string and close the punctuation.

### 2.1 Meta-discourse and signposting

| Source | Targets |
|---|---|
| It is important to note that | delete / Notably, / fold into the clause |
| It is worth noting that | delete / Notably, / fold into the clause |
| It should be noted that | delete / Note that / fold into the clause |
| It is important to remember that | delete / fold into the clause |
| It is crucial to, It is essential to | delete / must / fold into the clause |
| This paper aims to | This paper examines / I argue that / direct claim |
| This paper will discuss | This paper examines / delete and start with the topic |
| This essay will | delete / direct claim |
| The remainder of this paper is organized as follows | delete / Section 2 covers / keep only if the venue expects a paper map |
| In this paper, we explore | We examine / This paper examines |
| Let us consider, Let us delve into | Consider / delete |
| As previously mentioned | delete / As shown above, |
| It is evident that | delete / Clearly, / fold into the clause |
| Needless to say | delete |

### 2.2 Significance inflation

| Source | Targets |
|---|---|
| plays a crucial role in | shapes / determines / is central to |
| plays a pivotal role in | shapes / is central to |
| plays a key role in | shapes / affects |
| is of paramount importance | matters / is central / delete |
| serves as a testament to | shows / demonstrates / is evidence of |
| stands as a testament to | shows / demonstrates |
| underscores the importance of | shows that X matters / delete |
| highlights the importance of | shows / delete |
| is a stark reminder of | recalls / delete |
| setting the stage for | delete / preceding |
| marks a pivotal moment in | delete / changed |
| has an enduring legacy | delete / name the specific influence |
| reflects broader trends in | delete / name the specific trend |
| contributes to the broader field of | delete / name the specific contribution |
| has garnered significant attention | delete / name who studied it and when |

### 2.3 Additive and concluding frames

| Source | Targets |
|---|---|
| Moreover, | Also, / However, / merge with the previous sentence |
| Furthermore, | Also, / delete and merge |
| Additionally, | Also, / In addition, / delete |
| In conclusion, | delete / Overall, / direct final claim |
| In summary, | delete / Overall, |
| Overall, | delete / keep only if it summarises rather than repeats |
| To sum up, Summing up, | delete |
| All things considered, | delete |
| In today's fast-paced world, | delete |
| In the ever-evolving landscape of | In / delete |
| In the realm of | In / delete |

### 2.4 AI vocabulary, verb and noun frames

| Source | Targets |
|---|---|
| delve into, delves into | examine / look at / address |
| shed light on | clarify / explain / show |
| navigate the complexities of | handle / work through / delete |
| a wide range of | many / the specific list / several |
| a diverse array of | many / the specific list |
| a plethora of, a myriad of | many / several / the specific count |
| foster, fostering | encourage / support / produce |
| leverage, leveraging | use / apply |
| harness, harnessing | use / apply |
| bolster, bolstering | support / strengthen |
| garner, garnering | receive / attract |
| showcase, showcasing | show / display / present |
| underscore, underscoring | show / emphasise / mark |
| elucidate | explain / clarify |
| utilize, utilizing | use |
| facilitate | help / allow / enable |
| spearhead | lead / start |
| streamline | simplify / shorten |
| underpin | support / underlie |
| aligns with | matches / agrees with / follows |

### 2.5 Copula avoidance

| Source | Targets |
|---|---|
| serves as a, serves as the | is a / is the |
| stands as a | is a |
| acts as a | is a / works as a |
| functions as a | is a / works as a |
| boasts, features, offers | has / includes |

### 2.6 Structural tells

| Source | Targets |
|---|---|
| not only X but also Y | split into two sentences / X, and Y |
| It is not just about X, it is Y | Y matters more than X / delete the frame |
| from X to Y, with unrelated endpoints | list the actual scope / delete |
| , highlighting the importance of | separate sentence / delete |
| , underscoring the | separate sentence / delete |
| , ensuring that | separate sentence / delete |
| , contributing to | separate sentence / delete |
| , reflecting | separate sentence / delete |
| , showcasing | separate sentence / delete |
| ensuring that | so that / so |
| a multifaceted approach | name the components / delete |
| valuable insights into | findings on / evidence about / delete |
| has been extensively studied | name two or three studies / delete |
| studies have shown that | name the studies / delete |
| it is widely recognized that | name who recognises it / delete |
| many experts believe | name the experts / delete |
| Observers have cited | name the observers / delete |
| Despite these challenges, | name the specific challenge / delete |
| faces several challenges | name them / delete |
| Despite its X, Y faces challenges | name the specific constraint / delete |
| The future of X looks promising | delete / name the next step |
| paves the way for | allows / makes possible |
| at its core, At its core, | delete |
| In light of these findings, | delete / Given these results, |
| Taken together, these results | These results / delete |

## 3. Sentence-level operations

| # | Operation | Detect | Target | Gate |
|---|---|---|---|---|
| S1 | De-stack abstract nouns | the + noun + of + the + noun + of | the context within which organizations must operate becomes organizations' contexts | none |
| S2 | Delete article + noun + of | the amount of, the case of, the characteristics of, the definition of, the issue of, the level of, the nature of, the occurrence of, the system of, the use of, the utilization of | delete without meaning change | none |
| S3 | Concrete subject replacement | abstract subject with a weak verb | the units were connected becomes a sequential work flow linked the units | semantic, not cosmetic. Confirm with the author |
| S4 | Split at a clause boundary | sentence over the profile ceiling with a clause boundary | two complete sentences | never on humanities prose above 40 words; never produce a fragment |
| S5 | Merge choppy sentences | three or more consecutive sentences under 12 words with a shared subject | one sentence with coordination or subordination | none |
| S6 | Convert a participial tail to a finite clause | , -ing at sentence end where the subject is inanimate | separate sentence, or delete | if the tail carries a citation, keep the citation with the claim it was attached to |
| S7 | Reorder a trailing causal or concessive clause | X, since Y / X, while Y / X, although Y at sentence end | move the subordinate clause first | not when the subordinate clause carries a citation |
| S8 | Vary the sentence opener | repeated openers, especially The, It, This, I and additive connectives | preposed participial phrase, by-phrase, with-phrase, when-clause, or a fronted object | none |
| S9 | Change the grammatical subject | the same subject across adjacent sentences | move a prepositional object or a subordinate-clause subject to subject position | none |
| S10 | Reduce nominalization to a finite verb | nominalization density above the profile baseline | the implementation of the policy resulted in a reduction of becomes the policy reduced | not in Results sections |
| S11 | Remove an agentless passive | be + past participle with no by-phrase | active | not in Methods, not in Results, social-science profile only, opt-in |
| S12 | Restore an agentless passive | a first-person agent in a Methods sentence under stem-med | the agentless form | stem-med only |
| S13 | Break a rule-of-three list | A, B, and C with three items of similar length, repeated in a paragraph | two items, four items, or an asymmetric ordering | none |
| S14 | Collapse a stacked adjective run | two or more promotional adjectives before a noun | keep one, or replace with a specific property | none |
| S15 | Delete an unsupported vague attribution | studies have shown, it is widely recognized, many experts believe, observers have cited, industry reports | delete, or insert a citation that already exists in the source | never invent a citation. If it does not exist in the source, delete |

## 4. Paragraph-level operations

| # | Operation | Detect | Target | Gate |
|---|---|---|---|---|
| P1 | Break symmetric paragraph lengths | three or more consecutive paragraphs within 15 percent of each other | expand one with material already in the source, or compress one | never pad with new facts |
| P2 | Remove list-like enumeration inside prose | First, Second, Third, or a colon-introduced inline list | continuous prose with varied transition types | not in humanities argumentative prose |
| P3 | Vary the transition type | two or more additive transitions in one paragraph | one contrast, one consequence, or no explicit transition | never flag a single connective |
| P4 | Remove a section-closing summary | a final sentence that restates the paragraph's opening claim | delete | none |
| P5 | Remove a formulaic challenges paragraph | Despite its X, Y faces several challenges, followed by Despite these challenges | name the specific constraint and its consequence | none |
| P6 | Remove the balanced two-sided paragraph | On the one hand, On the other hand, or an exhaustive both-sides survey | a committed position with one acknowledged counter-consideration | none |
| P7 | Replace abstract claims with the source's own specifics | a paragraph where every subject is abstract | concrete subjects drawn from the source's data, method or citations | never introduce new specifics |

## 5. What never goes in a replacement table

- Contractions, slang, fillers, rhetorical questions.
- Deliberate typos, casing changes, homoglyphs, zero-width characters, whitespace padding.
- A rule that turns Methods passive into first-person active.
- A rule that swaps a repeated term for a synonym.
- A rule that adds hedging, meta-discourse or signposting.
- Any target that requires a fact, number or citation the source does not have.
