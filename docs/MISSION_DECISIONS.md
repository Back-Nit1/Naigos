# Mission decisions

An opt-in layer (`mission-decision-v1`) that decides whether a team should continue,
wait, commit, divert or abort. It sits above the flight policy. Blue stays unarmed,
the three flight controls do not change, and `NaigosEnv` is not modified.

Evidence and design reasoning are in
[research/missions](research/missions/decision-outline.md). Every threshold is a
simulation assumption. Military thresholds could not be sourced, and most Air Force
and joint doctrine could not be read, so this is not a claim of real-world fidelity.

## How it works

1. `DecisionEnv` builds `Facts` from what an aircraft may observe, plus scripted
   tasking events.
2. A decider returns one choice per aircraft. `rule_decide` is the default; any
   `decider(card, facts)` function can replace it.
3. `enforce` applies limits no decider can override: COMMIT is refused unless its
   checks pass, and an aircraft's own safety abort beats every choice.
4. The choice becomes the objective shown to the flight actor: the real objective, a
   holding circle, a displaced waypoint, or the nearest recovery gate.

| choice | meaning |
|---|---|
| CONTINUE | fly toward the objective |
| HOLD | circle outside the commit radius |
| REROUTE | displace away from the strongest displayed track |
| COMMIT | cleared to complete; all required checks pass |
| DIVERT | recover because of this aircraft's own safety abort |
| ABORT | end the task and recover |
| HAND_OFF | one step in which a departing lead passes the lead role |
| REPORT_UNABLE | at tasking time, too few aircraft have fuel for the objective |

The lead is the lowest-numbered aircraft still on task after a handover. All choices
are computed centrally in this phase.

The mission card holds the risk limit, minimum team, required support, report and
approval, fuel margin, deadline, hold budget and lost-comms plan. `card_problems`
refuses an invalid card.

| outcome | when |
|---|---|
| primary | objective reached with COMMIT |
| unauthorized | objective reached without COMMIT |
| justified_abort / unjustified_abort | recovered after leaving the task, judged on facts observable when it left |
| safe_divert | recovered after this aircraft's safety abort |
| loss, timeout | aircraft lost, or episode ended in flight |

## Use

```python
import jax
from naigos.env.config import EnvConfig, RESOURCE_WORLD_L1, ResourceWorldConfig
from naigos.env.decision import MissionCard, Scenario
from naigos.env.decision_env import DecisionEnv
from naigos.env.flight_env import NaigosEnv

cfg = EnvConfig(resource=ResourceWorldConfig(model=RESOURCE_WORLD_L1))
env = DecisionEnv(NaigosEnv(cfg), MissionCard(support_required=True),
                  Scenario(support_lost_step=40))
state = env.reset(jax.random.PRNGKey(0))
# each step: action = policy(state.obs, key)
#            state, obs, terms, done, info = env.step(state, action)
```

## Limits

- Do not train on it. `progress` still measures the primary objective while an
  aircraft is holding or leaving, and there is no decision reward, checkpoint
  identity or trajectory recording.
- Support, weather closure, reports, approval and comms loss are scripted.
- Requires the endurance resource model and the single-objective mission.
- Reaching the objective ends the sortie; there is no flight home.
- No trained policy has been evaluated with it. Most closed-loop tests use the
  direct-route pilot with no active threats; one uses the full threat field.
- It is not connected to the `--mission csar` viewer mode. That controller has its
  own phase machine and does not use these rules, limits or outcomes.

## Verification

```bash
uv run pytest -q tests/test_mission_decision.py tests/test_mission_decision_env.py
```

48 tests. Ten deliberate code breakages were each made and caught; two of them
slipped through at first and led to added tests.
