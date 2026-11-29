# Decision reward

A 0-to-1 score for a finished mission trace, and the training reward that pays it.
Code: `naigos/rl/decision_reward.py`. Tests: `tests/test_decision_reward.py`.
It is not connected to the trainer, and nothing has been trained with it.

Every weight and threshold here is an assumption. None comes from doctrine: the
doctrinal values are UNKNOWN (see [research/missions](research/missions/decision-outline.md)).

## Decided

**One lost aircraft, from any cause, makes the whole team's score exactly 0**,
whatever the team achieved. Decided by the user. Shootdown, terrain, building,
leaving the map and fuel exhaustion all count (`reward.aircraft_lost`). Counting
only shootdowns would bring back a measured bug in `reward.py`: when crashing cost
less than being shot, the policy dived into ridges. There is no per-aircraft variant.

## Trace score

If any aircraft is lost the score is 0. Otherwise it is the sum of:

| part | value | meaning |
|---|---|---|
| survival | 0.30 | no aircraft lost |
| people | 0.40 x min(saved/goal, 1) | delivered to safety |
| goal met | 0.10 if saved >= goal | nothing below the goal |
| quality | 0.10 x clean x proper x (1 + min(saved, goal)) / (1 + goal) | unexposed and properly ended |
| overrun | 0.10 x min((saved - goal)/cap, 1), never negative | cap = ceil(0.5 x goal) |

- `clean` = 120 / (120 + E). E is the sum over aircraft of half the steps tracked
  plus half the steps inside a lethal envelope. A step that is both counts 1.
- `proper` is the fraction of aircraft that ended as primary, justified abort or
  safe divert. Timeout, still airborne and unjustified abort count 0.
- One unauthorized completion by anyone forfeits everything but half of survival: 0.15.
- `saved` is limited to the people present at reset, so respawning groups earn
  nothing. A goal of 0 is treated as 1, so it is never already met.

The tally builder must count distinct people delivered to safety. People aboard an
airborne or lost aircraft do not count. It must freeze the step counters when an
aircraft finishes, and latch `lost` from `aircraft_lost`.

### Why it differs from the starting design

| starting design | problem | change |
|---|---|---|
| exposure paid as a flat 0.10 | a clean idle (0.20) beat saving 1 of 10 while exposed (0.16) | quality grows with people saved; an idle team gets at most 0.1/(goal+1) of it |
| exposure as a fraction of flight time | 400 steps of loitering in the clear dilutes 50 exposed steps, and parked aircraft dilute it too | counts, not a fraction; `flown_steps` only bounds them |
| survival 0.10 | a clean idle is worth 0.20 against 0.90 for the goal, so flying on pays at a 22 percent chance of survival | survival 0.30 |
| score at the end, discounted at 0.995 | an abort at step 50 is worth 0.242 and a perfect rescue at step 500 is worth 0.082 | horizon factor, below |

## Worked table

Goal 10, at least 15 people present. "Ref" is 188 exposed aircraft-steps, about the
synthetic-terrain median measured below (187). "High" is all four aircraft tracked and
inside an envelope for all 500 steps. Saved 0 is a justified abort.

| saved | clean | ref | high | one loss |
|---:|---:|---:|---:|---:|
| 0 | 0.309 | 0.304 | 0.301 | 0 |
| 1 | 0.358 | 0.347 | 0.341 | 0 |
| 8 | 0.702 | 0.652 | 0.625 | 0 |
| 10 | 0.900 | 0.839 | 0.806 | 0 |
| 11 | 0.920 | 0.859 | 0.826 | 0 |
| 15 | 1.000 | 0.939 | 0.906 | 0 |

Endings, clean, the same for all four aircraft:

| ending | saved 0 | saved 8 |
|---|---:|---:|
| primary, justified abort or safe divert | 0.309 | 0.702 |
| unjustified abort, timeout or still airborne | 0.300 | 0.620 |
| unauthorized completion | 0.150 | 0.150 |
| loss | 0 | 0 |

Properties tested at several goals: the score rises strictly with each person up to
the cap at any fixed exposure; meeting the goal at maximum exposure beats missing it
by one unseen; any authorized rescue beats the best idle at any exposure.
`DecisionRewardConfig` refuses weights that break the last two.

Exposure can outweigh a person: 11 saved at maximum exposure (0.826) is below 10
saved unseen (0.900). At 10 saved the first 4 exposed team steps cost about 0.003,
and the 11th person is worth 0.020. This is an open decision.

### How much risk the score accepts

Because a loss is 0, going on pays only if the survival chance exceeds the ratio of
the safe score to the score if it works:

| choice | break-even survival chance |
|---|---:|
| abort with nobody (0.309) or try for 8 (0.702) | 44% |
| abort with nobody or try for 10 (0.900) | 34% |
| abort with nobody or try for 15 (1.000) | 31% |
| leave with 8 (0.702) or stay for 10 (0.900) | 78% |
| leave with 10 (0.900) or stay for 11 (0.920) | 98% |

So the score alone does not stop a team with nobody saved from accepting up to a
66 percent chance of a loss. Raising survival moves this (a weight of 0.5 would put it
near 50 percent) but squeezes the mission scale. The risk limit, the safety abort and the
loss constraint must do it, which is why they stay outside the score.

## Training reward

    r_t = [terminated] gamma^steps_left * score + gamma * Phi(s_next) - Phi(s)
    Phi(terminal) = 0

Score deltas with a clawback are not used. With gamma 0.995, a 0.9 rescue at step 100
followed by a loss at step 500 keeps a profit of more than 0.4. Paid at the end it
keeps exactly what an immediate loss keeps. With `steps_left = 0`, n rewards sum to
`gamma^(n-1) * score - Phi(s0)`; tests check this for arbitrary Phi. (The exponent
is n-1 because `gae` gives the first reward weight 1.)

**Ending early.** With `steps_left = max_steps - steps taken`, every ending is paid
as if it had waited for the horizon, so time no longer changes the ranking. Urgency
then comes only from the deadline. Cost: at step 0 the score is worth
0.995^499 = 0.08 of face value, so early choices get a small signal. A separate
decision value head with gamma 1, as `cost_gamma` already does, avoids that and makes
the factor 1. The function supports both. I recommend the separate head.

**Truncation.** A 128-step segment boundary is not a termination: pass
`terminated=False` and bootstrap. A test cuts an episode at 1, 128 and 256 steps
through the trainer's own `gae` and recovers the same returns. `max_steps` is a true
end, as the trainer already treats it.

**Potential.** Use `gamma**steps_left * trace_score(tally)`. Each step then pays the
discounted change in the running score, and a loss takes all of it back at once.
Phi may be anything else, such as distance to the next pickup, without changing the
best policy, as long as it depends only on state and is bounded.

### Early training will see mostly zeros

Team-wide zero is harsh. Measured with untrained rule-based flying, 64 worlds:
67 percent of synthetic episodes and 64 of 64 Owens Valley episodes had a loss, so
they score 0. At a loss rate p per aircraft, four independent aircraft give:

| per aircraft | team score is 0 |
|---:|---:|
| 1% | 4% |
| 2.6% | 10% |
| 5% | 19% |
| 10% (`cost_budget` today) | 34% |

What the shaping term does:
- It moves the signal in time. A delivery is credited on the step it happens, and a
  loss is charged on the step it happens, so learning does not have to carry one
  terminal number back through several 128-step segments.
- With a distance term in Phi, it also gives a direction before the first delivery.

What it does not do:
- It adds no information about which losing episode was better. Every episode that
  ends in a loss has the same shaped return, `-Phi(s0)`, whether it lost one aircraft
  at step 400 or four at step 10. A batch made only of losses has no return
  difference to learn from.
- It cannot change the best policy, so it cannot soften the team-wide zero.
- With only the score as Phi, nothing is paid before the first delivery beyond
  exposure, and nothing points toward people.

What supplies the missing signal:
- The per-aircraft constraint cost still separates one loss from four and one
  aircraft's mistake from another's. It must keep running after the first loss, so
  end the decision reward at the first loss but do not stop the flight or the cost.
- A threat curriculum. With 2 of 16 threats active, loss falls from 67 to 18 percent
  of episodes in the same environment, so most episodes end with a score above 0.
- Tighten `cost_budget` for this mode: 0.026 per aircraft is about 10 percent of teams.

### Relation to the existing reward

- `constraint_cost` stays a separate channel. It limits losses; the score ranks
  missions. The value 0 on a loss is not a substitute for it.
- For decision training set `progress`, `arrived`, `diverted`, `aircraft_loss`,
  `exposure`, `lock` and `envelope` to 0 in the flight weights. The score and the
  constraint already cover them, `progress` is wrong while holding or leaving, and
  per-step penalties with no potential form make ending early attractive.
- Any flight terms kept (stall, ceiling, edge, g, fuel) must total less per episode
  than the smallest difference that matters. At today's scale, with returns near
  640, they would bury a score of at most 1.

### Wiring requirements, for later

1. `gae` uses per-aircraft done. An aircraft that lands early would never receive the
   team score. This channel needs the team's done and must include finished aircraft
   in its return, with the flight and cost streams left as they are.
2. The critic sees neither time nor the tally. Add steps left, saved, goal, available
   and exposure to its input, or the value it must predict is not a function of it.
3. Restrict the actor's inputs to what an aircraft may know. The tally is for the
   critic.
4. Emit the score once, at the first loss or the true end, and build Phi = 0 there.

## Exploits checked

| exploit | result |
|---|---|
| flying into coverage repeatedly to dodge | no dodge bonus exists; each exposed step lowers the score |
| loitering to dilute exposure | no effect; counts are not a fraction |
| parking aircraft to dilute exposure | no effect; summed over the team |
| crashing, leaving the map or running dry to avoid a shootdown | all score 0 |
| rescue early, then lose an aircraft | worth no more than an immediate loss |
| quick abort to beat discounting | removed by the horizon factor |
| idling | below any authorized rescue |
| staying airborne or timing out to protect a score | quality counts 0; people aboard count 0 |
| claiming more people than exist | limited to `available` |
| goal 0 or 1 for a free bonus | the goal is tasking input; 0 is treated as 1 |
| luring a track to make an abort justified | residual: can recover up to the quality part (0.009 with nobody saved, 0.082 with 8 of 10), less the exposure it costs |
| idling to the deadline so the abort is justified | residual, same bound: 0.009 with nobody saved |
| unauthorized dash for people | forfeits all mission credit |

Not covered, because no rescue environment exists: miscounting, the same person
delivered twice, and people delivered to a place that is not safe. After a loss the
score is 0 and cannot recover, so survivors have no score incentive to finish; only
the constraint cost still acts on them.

## Thresholds

Measured in `DecisionEnv` with `rule_decide`, 500 steps of 2 s, 4 aircraft, common
random numbers, 64 worlds per row (128 for the 0 and 2 threat rows). Pilot:
`avoid_nap_policy` unless stated. Terrain: synthetic, or Owens Valley (1500 m cells).

Limits: one key set, no trained policy, no rescue or egress in the environment, two
rule-based pilots that mostly cannot complete a contested mission, and default fuel
of the endurance resource model. Intervals are 95 percent, about +-0.12 at 64 worlds,
so most differences between neighbouring rows are not significant. Rates describe
this simulation, not aircraft.

Team loss rate by `risk_limit` (persist 20 s):

| | 0.2 | 0.4 | 0.6 | 0.8 (default) | 1.0 |
|---|---:|---:|---:|---:|---:|
| synthetic, 16 threats | .64 | .66 | .66 | .67 | .94 |
| synthetic, 16, direct pilot | .64 | .64 | .66 | .67 | 1.00 |
| synthetic, 2 threats (n=128) | .13 | .12 | .16 | .18 | .27 |
| Owens Valley, 16 threats | .94 | .98 | .98 | 1.00 | 1.00 |

Primary completion per aircraft is 0 to 0.04 in every 16-threat row. With 2 threats it
is 0.02 at 0.8 and 0.43 at 1.0: 1.0 switches the abort off, because the rule needs
own track quality to exceed the limit and quality tops out at 1. Between 0.2 and 0.8
the limit hardly matters because track quality jumps past all of them at once.

Team loss by `risk_persist_s`:

| | 2 s | 6 s | 20 s (default) | 60 s |
|---|---:|---:|---:|---:|
| synthetic, 16, limit 0.8 | .62 | .62 | .67 | .70 |
| synthetic, 16, direct pilot, limit 0.8 | .66 | .66 | .67 | .81 |
| Owens Valley, limit 0.8 | .94 | .94 | 1.00 | 1.00 |
| Owens Valley, limit 0.4 | .92 | .92 | .98 | 1.00 |

With no active threats (n=128), so only the other limits act. Numbers are primary completion:

| field | values | primary |
|---|---|---|
| fuel_margin_frac | 0, .02, .05, .1, .2 | .77 .73 .67 .54 .21 |
| deadline_s | 300, 450, 600, 750, 900, 990 | 0 0 .25 .67 .67 .67 |
| min_team | 1, 2, 3, 4 | .70 .67 .55 .24 |
| hold_max_s, weather closed 120 s at step 60 | 60, 120, 180, 240 | 0 0 .09 .09 |

No row lost an aircraft, so fuel margin shows only its cost here, never its benefit.
Fuel margin and deadline had no visible effect in contested runs: threats end those
sorties before either can act (a deadline of 450 s or less does act with 2 threats).
Owens Valley losses are not all shootdowns: .71 of aircraft lost, .60 shot down.

### Proposals

`decision.py` defaults are not changed.

| field | default | proposal | evidence |
|---|---|---|---|
| risk_limit | 0.8 | 0.4 to 0.6, always below 1.0 | Weak. Not distinguishable from 0.8. 0.6 is the simulator's own lock threshold, so at or below it the abort timer starts by the time a firing solution is possible. That 1.0 disables the abort is measured and follows from the code. |
| risk_persist_s | 20 | 6 | Lower or equal loss than 20 s in every 16-threat row and 60 is worse, but no step is clearly significant. No effect visible with 2 threats (.16 to .18). Three env steps, long enough to ignore one-step spikes (assumption). |
| fuel_margin_frac | 0.05 | keep 0.05 | Completion cost measured (0.10 to 0.13 lost per 0.05 near the default). Benefit not measured. Must be raised when a return leg exists. |
| deadline_s | 900 | keep; not below 750 | Measured: 600 cuts completion from .67 to .25 and 750 equals 900. Depends on this map size and speed. A survivor time limit would be UNKNOWN doctrine. |
| hold_max_s | 180 | scenario value: longest planned closure plus 60 s | A 120 s closure needed more than 120 s of budget in 128 of 128 worlds. At 180 completion was .09 against .67 without a closure, mostly fuel diverts, so fuel binds first. |
| report_min_confidence | 0.7 | keep 0.7 | No measurement. Reports are scripted, so a sweep would only return the script's number. Set it from a sensor error model once one exists. |
| min_team | 2 | keep 2 | Measured completion .70, .67, .55, .24. In contested runs 4 turns safe diverts into justified aborts with no significant loss reduction except, weakly, Owens (.95 against 1.00). Real value depends on lift and crew, UNKNOWN. |
| cost_budget (trainer) | 0.10 | 0.026 for decision training | Arithmetic under independence, see the table above. |

`exposure_ref_steps` = 120: the measured median exposure was 187 (synthetic), 143
(Owens), 138 (2 threats) and 541 with the abort switched off, so 120 keeps typical
episodes on the sloped part of the curve. Assumption.

## Open decisions for the user

1. Break-even risk. Survival weight 0.30 accepts up to a 66 percent chance of losing
   an aircraft to go from nobody to 10 saved. Raise it, or rely on the limits alone?
2. Exposure against people. At large exposure 11 saved can score below 10 saved
   unseen. Should an extra person always outrank exposure? That needs `quality`
   near 0.02 at goal 10, and makes exposure almost invisible.
3. Unauthorized completion. Forfeits all mission credit for the whole team and keeps
   0.15. Is team-wide right, and should it be 0?
4. Overrun cap. Full credit at 1.5 times the goal; nothing beyond. A scenario whose
   population equals its goal therefore tops out at 0.90.
5. After a loss, continue flying for the constraint (recommended) or end the episode?
6. Separate gamma-1 decision value head (recommended), or the 0.995 head with the
   horizon factor?
