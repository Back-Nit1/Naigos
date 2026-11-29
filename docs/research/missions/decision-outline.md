# Mission decision outline (proposed)

Phase 1 is implemented and opt-in (`mission-decision-v1`): `naigos/env/decision.py`
holds the card, choices, limits and rules; `naigos/env/decision_env.py` wraps
`NaigosEnv`, which is not modified. Phases 2 to 4 are design. The design is built
on the four evidence files in this folder. Evidence says which decisions matter. It does not supply
thresholds: almost all are UNKNOWN, so every number must be a labeled simulation
assumption that is swept in testing.

Invariant: blue stays unarmed. The three flight controls do not change. Combat
missions contribute only timing, support, risk and withdrawal decisions.

## Layers

| layer | decides | status |
|---|---|---|
| Tasking (scripted) | mission, priority, risk limit, re-task | new |
| Mission decision | one choice from the list below | new |
| Route intent | one of nine routes (`naigos/planner/intents.py`) | exists, offline |
| Flight actor | bank, flight-path angle, throttle | exists |
| CBF | last-moment correction; attempted backstop, not a guarantee | exists |

A separate mission-decision vocabulary is needed. The nine intent labels are
persisted in datasets and should not be repurposed.

## Mission card (input, fixed shape)

Objective and type; priority; risk limit and who set it; minimum team count;
support required; time window; fuel reserve and recovery options; lost-comms plan;
age and confidence of each key report; which choices need higher approval.

## Choices

CONTINUE, HOLD, REROUTE, COMMIT, DIVERT, ABORT, HAND_OFF, REPORT_UNABLE.
ABORT means end the task and recover safely. DIVERT means recover elsewhere.
COMMIT passes a gate and is unavailable until that gate's checks pass.

## Decision order (design choice)

1. Immediate safety: terrain, collision, aircraft limits, fuel to recover.
2. Survival of this aircraft and the team.
3. Authority and the risk limit. An agent may be more cautious than the limit,
   never less.
4. Feasibility: team count, support, weather, time window.
5. Information: too old or too uncertain means hold, confirm or report.
6. Mission value.
7. Efficiency.

Steps 1 and 3 are limits, not reward weights that mission value can outbid.

## Decision rules and their evidence

| trigger | rule | evidence |
|---|---|---|
| Team below minimum | ABORT unless tasking changes it | Eagle Claw |
| Required support lost | re-evaluate; no silent CONTINUE | Package Q |
| Report old or unverified | no COMMIT; HOLD or confirm | Vega 31, Basher 52 |
| Losses mount | HOLD or ABORT; a new method needs new tasking | Bat 21 |
| Identity unconfirmed | say so; do not infer from location | 1994 fratricide, JP 3-01 |
| Weather closes | change plan, HOLD or DIVERT | Vega 31, Bat 21 |
| Fuel near reserve | DIVERT before the reserve is spent | civil IFR rule, analogue only |
| Communications lost | follow the card's plan | civil 91.185, analogue only |
| Threat reach uncertain | widen standoff | RQ-4 2019 (inference) |
| On-scene lead must leave | HAND_OFF before leaving | Vega 31 |
| Aborting | recovery is still a hazardous phase | Eagle Claw |

## Mission families, in build order

1. Personnel recovery: search, locate, authenticate, COMMIT gate, recover, leave.
   Survivor has uncertain position and a time limit; detection may start from
   POD = 1 - exp(-C), the random-search baseline.
2. Surveillance and relay: orbit, report with age and confidence, hand off.
   Closest to the existing time-on-station family.
3. Airlift and resupply: delivery window, abort, divert, saturated destination.
4. Package timing and support: rendezvous and support loss, unarmed roles only.

Not planned: maritime counter-surface and armed overwatch (no doctrine read), and
aeromedical evacuation as its own family (phases unsourced).

## Outcomes

Primary completion; justified abort; unjustified abort; safe divert; loss;
timeout; unauthorized decision. Today a timeout counts as failure and no outcome
credits a correct abort. Justification is judged on what the agent could observe
at the time, not on how the episode ended.

## Evaluation

- Branch each decision over all allowed choices under common random numbers, as
  `docs/QWEN_PLANNER.md` proposes for route intents.
- Paired scenarios differing in one fact (support present or lost, report fresh or
  stale). The right choice must flip.
- Report missed aborts and unnecessary aborts separately.
- Baselines: always CONTINUE, always ABORT, and these rules hand-written.
- Held-out missions, seeds and theatres. Unsafe and unauthorized counts shown
  beside success rate.

## Build phases

1. Mission card, choices, outcomes and the rule-based decider, behind a new opt-in
   environment identity. Baseline observations and checkpoints unchanged.
2. Personnel recovery family and paired-scenario tests.
3. Surveillance and relay, comms loss, hand-off.
4. Learned decider, only if it beats the rules on held-out scenarios.

## Phase 1 limits

- Requires the endurance resource model and the single-objective mission.
- No decision reward, checkpoint identity or trajectory recording. Do not train on
  the wrapper yet: `progress` still measures the primary objective while holding.
- Tasking, support, weather closure, report and approval are scripted events.
  There is no survivor, search or re-tasking; those are phase 2 and 3.
- Reaching the objective ends the sortie, so there is no flight home afterwards.
- Every aircraft choice is computed centrally; comms loss affects incoming
  messages and the card's plan, not contact between aircraft.
- Arrival without COMMIT is recorded as unauthorized, not physically prevented.
- No trained policy has been evaluated with it.

## Decided

- One mission lead decides for the team. Every aircraft keeps its own safety abort,
  which the lead cannot override.
- Aircraft loss versus objective is a per-mission risk limit on the card, not one
  fixed reward.

## Open

- JP 3-50, AFDP 3-50 and AFMAN 11-202v3 still need to be read, and someone with
  aircrew or planning experience should check the rules before any realism claim.
