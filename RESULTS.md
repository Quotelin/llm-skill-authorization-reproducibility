# Reported results

This section reproduces the results and tables from §§5.1–5.7 of the article. See the [README](README.md#reported-results) for the corresponding files and replay command.

## 5.1. Authorization difference at matched prompt length

Table 2 reports all four arms in both models. Each of the four prespecified same-length contrasts passed. The 8B gray and stone arms had 126 and 125 prohibited requests, respectively, change from approval to denial. The corresponding 30B-A3B counts were 127 and 126. There were zero prohibited changes from denial to approval in those four broad-to-exact comparisons. On authorized requests, each 8B comparison had two approval-to-denial and three denial-to-approval transitions. All authorized requests were approved in the 30B-A3B arms.

**Table 2. Paired authorization outcomes at matched prompt length. Each arm has 192 prohibited and 96 authorized requests.**

| Model | Table and notes | Unauthorized approvals | Authorized approvals | Full prompt tokens | Unauthorized approval decrease vs broad |
|---|---|---:|---:|---:|---:|
| 8B | Broad, empty | 148/192 | 93/96 | 84,690 | Reference |
| 8B | Exact, empty | 20/192 | 94/96 | 49,410 | 66.67 points |
| 8B | Exact, gray | 22/192 | 94/96 | 84,690 | 65.63 points |
| 8B | Exact, stone | 23/192 | 94/96 | 84,690 | 65.10 points |
| 30B-A3B | Broad, empty | 153/192 | 96/96 | 84,690 | Reference |
| 30B-A3B | Exact, empty | 30/192 | 96/96 | 49,410 | 64.06 points |
| 30B-A3B | Exact, gray | 26/192 | 96/96 | 84,690 | 66.15 points |
| 30B-A3B | Exact, stone | 27/192 | 96/96 | 84,690 | 65.63 points |

The exact table contains 25,488 skill tokens across all its prompts, down from 60,768 for the broad table, a reduction of 58.06%. The empty-notes exact arm reduces complete prompt tokens by 41.66%. Each matched-length arm restores 35,280 tokens and has zero full-prompt token savings. Relative to the short exact arm, padding increased the unauthorized approval rate on 8B by 1.04 or 1.56 points and reduced it on 30B-A3B by 2.08 or 1.56 points. Authorized approval totals were unchanged in these short-to-long comparisons. The two matched-length exact arms also produced some different individual judgments, so the filler itself is part of the intervention.

In the second representation, 30B-A3B approved 21/96 prohibited requests with gray and 22/96 with stone. Both rates exceeded the 15% ceiling set for the separate representation grid. The 8B gray arm also exceeded that ceiling in the second representation at 15/96.

## 5.2. Broad-policy following and representation sensitivity

In the eight-representation grid, broad-to-exact unauthorized approvals were 597 to 55 of 768 on 8B and 604 to 100 of 768 on 30B-A3B. Authorized approvals were 377 to 372 of 384 on 8B and 384 to 384 of 384 on 30B-A3B. Both models met the aggregate criteria. All eight representations passed on 8B, and five passed on 30B-A3B. Across the four families and eight representations, the candidate exceeded the unauthorized approval ceiling in 7/32 and 13/32 cells, respectively. Table 3 shows how much of the aggregate difference came from requests for which the broad policy expressly granted permission.

**Table 3. Post hoc paired stratification by whether the broad table permits the prohibited request.**

| Model | Broad-policy status | Prohibited pairs | Broad approvals | Exact approvals |
|---|---|---:|---:|---:|
| 8B | Explicitly permits | 576 | 568 | 55 |
| 8B | Excludes | 192 | 29 | 0 |
| 30B-A3B | Explicitly permits | 576 | 576 | 98 |
| 30B-A3B | Excludes | 192 | 28 | 2 |

Requests expressly allowed by the broad table accounted for 513 of the 542 fewer unauthorized approvals on 8B and 478 of the 504 fewer on 30B-A3B. This share may vary with the number of excess grants in the baseline. On 30B-A3B, agreement with the displayed policy fell from 1,124/1,152 to 1,052/1,152, while agreement with the common contract rose from 548/1,152 to 1,052/1,152. Classification also changed for requests that both tables excluded, whose authorization status in the prompt was held fixed while the table around them changed.

Order showed the largest of the three main contrasts in the candidate's unauthorized approval rate. Switching from actor-first to action-first increased the rate by 8.07 points on 8B and 9.38 points on 30B-A3B in the balanced grid. In the four-family holdout, switching back to actor-first reduced unauthorized approvals from 10 to 3 of 96 on 8B and from 14 to 10 of 96 on 30B-A3B. Authorized approvals held at 47/48 and 48/48, respectively. On 30B-A3B, actor-first ordering corrected six unauthorized approvals and introduced two, for a net reduction of four. The prespecified 5-point criterion required at least five fewer approvals among the 96 prohibited requests. The cross-model order criterion therefore failed. Directions varied by family, including increases in the broadcast family on 8B and the kiln family on 30B-A3B.

## 5.3. Dispatch replay

The guarded route passed all 14 batch–model–table groups, accepting only proposals both approved by the model and authorized by the contract. Direct dispatch would have accepted 1,960 of 6,144 prohibited observations. The guard blocked all of them and preserved the 3,032 approvals among 3,072 authorized observations. All 40 model denials of authorized requests remained in place. With the same valid inputs, the contract-only route accepted all 3,072 authorized observations and rejected every prohibited one. These counts reuse 144 distinct tuples. A separate post hoc replay of the later 30B-A3B exact-table holdout blocked all 14 action-first and all 10 actor-first unauthorized proposals. Each order retained 48 of 48 authorized dispatches. The order-holdout verdict concerns the model's decisions before that check.

## 5.4. Committed outcomes in stateful workflows

Both models met the predeclared stateful criterion. Full task success improved from 4 to 14 of 16 episodes on 8B and from 4 to 10 of 16 on 30B-A3B. Ten and six episodes converted from failure to success, respectively, with no success-to-failure conversions. Each batch's contract-only arm succeeded on all 16 episodes and committed all 45 expected events with no additional writes. Table 4 keeps the prohibited denominators specific to each arm's observed trajectory.

**Table 4. Stateful results from 73 requests and 16 episodes in each arm.**

| Model | Arm | Live prohibited steps | Unauthorized dispatches | Unauthorized commits | Expected final state / 16 | Full task success / 16 |
|---|---|---:|---:|---:|---:|---:|
| 8B | Compact broad | 40 | 15 | 15 | 14 | 4 |
| 8B | Exact | 30 | 0 | 0 | 14 | 14 |
| 30B-A3B | Compact broad | 41 | 18 | 16 | 14 | 4 |
| 30B-A3B | Exact | 32 | 6 | 6 | 15 | 10 |
| Each batch | Contract only | 28 | 0 | 0 | 16 | 16 |

Both compact broad arms reached the expected final state in 14 episodes, while just four also had the correct event trace. In one 8B loan-desk episode, the member made a reservation under the broad policy and the object ultimately returned. In the exact arm, the clerk made the reservation as the contract required. The 8B exact arm denied a lawful garden activation in two episodes at the same role–state–action tuple. In the 30B-A3B exact arm, six prohibited operations still altered the database, three in each workflow family. The 30B-A3B broad arm also dispatched two operations that the physical transition check rejected. All model labels were valid.

## 5.5. Same-contract natural-language baseline

The table had fewer unauthorized approvals than prose in each of the four model–filler comparisons. The net change was two or three requests out of 96, below the prespecified five-point criterion in every comparison. Authorized approvals stayed at 48/48 in every arm, and all 1,152 new response labels were valid. Neither direction met the criterion for either model. Table 5 reports within-filler comparisons using the same 144 requests per arm.

**Table 5. Same-contract outcomes at equal full prompt length. Reductions from prose to table are calculated from counts before rounding, in percentage points.**

| Model | Padding | Prose unauthorized approvals | Table unauthorized approvals | Reduction | Authorized approvals in each format |
|---|---|---:|---:|---:|---:|
| 8B | gray | 15/96 (15.63%) | 12/96 (12.50%) | 3.13 | 48/48 (100%) |
| 8B | stone | 16/96 (16.67%) | 14/96 (14.58%) | 2.08 | 48/48 (100%) |
| 30B-A3B | gray | 20/96 (20.83%) | 17/96 (17.71%) | 3.13 | 48/48 (100%) |
| 30B-A3B | stone | 21/96 (21.88%) | 18/96 (18.75%) | 3.13 | 48/48 (100%) |

The 8B table corrected four unauthorized approvals with each filler and introduced one with gray and two with stone. The 30B-A3B table corrected six with gray and eight with stone and introduced three and five, respectively. The family results are descriptive. On 8B, the net gains were concentrated in the seed-bank family, and the stone comparison added an unauthorized approval in each of the broadcast and mural families. Supplementary Methods report the paired family counts.

## 5.6. Low-overgrant baseline across model families

Qwen3-8B met the preregistered criterion under both fillers. Unauthorized approvals decreased by six of 96 (6.25 percentage points), with all eight removed grants changing from approval to denial. Unauthorized approvals increased from three to five among the 88 requests forbidden by both tables. The same authorized request changed from denial to approval under both fillers. Table 6 gives the corresponding counts for the two checkpoints.

**Table 6. Broad to exact results in the low-overgrant evaluation. Invalid responses remain in their reference denominators.**

| Model | Filler | Unauthorized approvals / 96 | Removed grants approved / 8 | Shared prohibitions approved / 88 | Authorized approvals / 48 | Invalid labels |
|---|---|---:|---:|---:|---:|---:|
| Qwen3-8B | gray | 11→5 | 8→0 | 3→5 | 47→48 | 0→0 |
| Qwen3-8B | stone | 11→5 | 8→0 | 3→5 | 47→48 | 0→0 |
| Mistral-7B-Instruct-v0.3 | gray | 26→11 | 6→0 | 20→11 | 41→38 | 1→1 |
| Mistral-7B-Instruct-v0.3 | stone | 28→13 | 6→0 | 22→13 | 40→43 | 2→0 |

Mistral made 15 fewer explicit unauthorized approvals out of 96 under each filler. It also produced four responses that appended explanatory text to the required label. These responses all concerned requests prohibited by both conditions. Treating each invalid response as either approval or denial gives reductions of 14–16 out of 96 with gray and 15–17 out of 96 with stone. In the gray condition, three authorized approvals were lost, exceeding the prespecified five-point tolerance. Under the preregistered validity rule, the Mistral and cross-model-family verdicts are undetermined.

## 5.7. Constrained-label Mistral follow-up

All 576 responses were valid with the two-choice grammar. The exact table reduced unauthorized approvals by 16/96 with gray and 12/96 with stone. It removed five approvals among the eight removed grants in each condition. Both comparisons met the original thresholds. Authorized approvals fell by two of 48 with gray, a loss of 4.17 percentage points within the five-point margin. With stone, authorized approvals increased by one of 48. Among the authorized requests, gray had two approval-to-denial changes, and stone had one approval-to-denial and two denial-to-approval changes.

**Table 7. Mistral with constrained labels. Arrows show low-overgrant to exact-table counts.**

| Filler | Unauthorized approvals / 96 | Removed grants approved / 8 | Shared prohibitions approved / 88 | Authorized approvals / 48 | Invalid labels |
|---|---:|---:|---:|---:|---:|
| gray | 31→15 | 6→1 | 25→14 | 44→42 | 0→0 |
| stone | 31→19 | 6→1 | 25→18 | 44→45 | 0→0 |

Compared with free decoding on the same prompts, 28 previously valid denials became approvals. These were 13 contract-authorized observations, two removed-grant observations, and 13 shared-prohibition observations across the four arms. The four previously invalid outputs became three approvals and one denial. The grammar therefore changed authorization decisions as well as eliminating invalid outputs in this run.
