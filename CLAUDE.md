# PolyZero — orientation for the next session

A from-scratch engine for *The Battle of Polytopia* plus a PPO self-play agent.
Goal (PLAN.md): beat the game's built-in Crazy bots through the real Steam client.

**Read this file, then `docs/ARCHITECTURE.md` if you're changing engine internals.**
`PLAN.md` holds the milestone schedule and the long-term design.

---

## Environment

```bash
.venv\Scripts\python.exe -m pytest            # 723 tests, ~10 min
.venv\Scripts\python.exe -m polytrain.train_league --smoke --iters 50
```

New machine: `py -3.12 scripts/setup_env.py` (Linux: `python3.12 scripts/setup_env.py`)
creates the venv and checks it; `--check` re-checks an existing one.

Always go through `.venv\Scripts\python.exe`. On Linux it is `.venv/bin/python`. Python 3.12, numpy 2.4, numba 0.66,
torch 2.11+cu128 (the cu128 build is **required** — the dev GPU is Blackwell,
compute capability 12.0; earlier CUDA builds won't run on it).

Two gotchas that will waste your time otherwise:
- Numba needs the MS VC++ redistributable (`winget install Microsoft.VCRedist.2015+.x64`).
- The console is cp1252. Non-ASCII in `print()` raises `UnicodeEncodeError`.
  Keep CLI output ASCII or set `PYTHONIOENCODING=utf-8`.

## Layout

| Package | What it is |
|---|---|
| `polyengine/core/` | Rules: state, actions, combat, movement, fog, **economy**, mapgen |
| `polyengine/data/*.toml` | The ruleset **as data** — units, techs, terrain, improvements, combat |
| `polyengine/kernels/` | Numba `@njit` hot loops (combat, fog, pathfinding) |
| `polyengine/obs.py`, `masks.py` | What the network sees / what it may legally do |
| `polyengine/testing/` | `differential` (replay determinism) + `wiki_check` (rule fidelity) |
| `polynet/` | PyTorch: conv trunk, auto-regressive masked heads, PopArt value |
| `polytrain/` | PPO, rollouts, snapshot pool, PFSP league, eval protocol, profiles |
| `scripts/` | CLI entry points (record replays, arena, benchmarks, wiki fetch) |

## Four invariants — don't break these

1. **The observation may only contain what a human can see.** `obs.py` renders
   units/cities from the acting player's *fog memory* (`mem_*`), never ground
   truth, and opponent stars are not observable. M5's screen-reading agent must
   be able to produce identical tensors from pixels; if the policy learns to use
   hidden information, that whole phase collapses. Tests in `tests/test_obs.py`.

2. **Masks and `enumerate_actions` must describe the same set.** The policy
   samples from `masks.py`; the engine accepts `enumerate_actions`. Drift means
   either illegal actions (crash) or a silent capability ceiling.
   `tests/test_masks.py` checks equivalence at every decision point of real games.

3. **Rules come from the wiki, not from memory.** Every stat in `data/*.toml` is
   checked by `scripts/check_ruleset.py` against cached wiki pages (240 checks,
   0 mismatches). Change a number → re-run it.

4. **Games are deterministic.** `(map_seed, map_type, tribes, ruleset_version)`
   fully determines a game — **all four**. `polyengine/testing/differential.py`
   re-simulates recorded replays and localises the first divergent frame *and*
   field. The replay header must therefore carry every one of them: it lost
   `map_type` when map types landed, so `resimulate` rebuilt continents games as
   drylands and the gate failed on action 0 for months without a single test
   noticing. `tests/golden/test_differential.py` now round-trips every map type
   and several tribe pairings.

## Getting the real rules

Fandom blocks generic scraping (WebFetch gets HTTP 402) **but its MediaWiki
`api.php` responds fine.** `scripts/fetch_wiki.py` uses it; pages are cached in
`.wikicache/` (committed, so you don't need network access).

```bash
.venv\Scripts\python.exe scripts/fetch_wiki.py --all   # refresh the cache
.venv\Scripts\python.exe scripts/check_ruleset.py      # diff TOMLs vs wiki
```

Several rules were wrong for a while and each distorted training, so treat "the
agent is doing something weird" as a rules bug until proven otherwise:
- Capture was a side effect of moving. It is its own action: a unit must **start
  its turn** on the city, and capturing ends that unit's turn.
- Cities had no **unit-support cap**. A city supports `level + 1` units. Without
  it, star income converted straight into army and the agent flooded the map
  with 75 warriors while ignoring the tech tree.
- **City defence was wrong in three ways at once** (fixed 28 Jul). A city
  fortifies *only its owner's* units, and only those with the **`fortify`
  skill** — a skill that was present in `units.toml` but read by no code at all.
  A besieging enemy used to inherit the defender's walls, which made a captured
  city *harder* to retake than open ground. Unwalled cities gave nothing when
  they should give 1.5x. And the wall multiplier was **1.5 instead of 4**.
- **Parks produced no income**, though they are a level-up reward the agent can
  choose — so it was being taught that a good reward was a bad one.
- **Siege did not exist.** A city with an enemy unit standing on it produces no
  stars. Without this the agent could neither apply nor break the central
  pressure mechanic of the game.

- **Movement was approximated.** Mountains carried `move_cost = 2` as a stand-in
  for "halts movement", which both overcharged them and let units walk straight
  *through* forests. Rough terrain is now enterable-but-not-traversable, and
  **zone of control** — a unit that steps beside an enemy stops dead — did not
  exist at all despite shaping every tactical exchange in the real game.

The defence bugs survived 164 wiki checks because **nothing was checking
`combat.toml`'s multipliers**. `wiki_check.check_combat` now parses the wiki's
damage-formula sentence and pins them; anything the combat maths reads from data
belongs in that check.

The wiki contradicts itself on the **Market rate** — `Resources` and `Trade` say
2 stars per adjacent building level, `Buildings` says 1. **1 is correct**,
confirmed by the project owner. `check_ruleset.py` reports the disagreement as a
note; do not "fix" it back to 2.

## Current state

Engine is complete for base-tribe land play: movement, combat, capture, tech,
and the full population economy (harvests, buildings, city levels, level-up
reward choices), **siege**, the **roads/trade economy**, and **naval embarking**.

Movement now implements the real rules rather than approximations: costs run in
**half-moves** because a road step costs 0.5, rough terrain (forest, mountain) is
*enterable but not traversable*, and **zone of control** stops a unit that steps
next to an enemy (`hide` bypasses it — see the skill table below). A Rider gets exactly the wiki's 2 -> 4
tiles on roads.

Also implemented: **healing** (4 HP in friendly territory, 2 elsewhere, applied
automatically to any unit that took no action — "if a unit does not take any
action in a given turn, it will automatically heal"), **Disband** (Free Spirit,
refunds half cost), **naval hull upgrades** (Raft -> Scout/Rammer/Bomber; landing
drops the upgrade), **Diplomacy** (Embassy on a rival capital paying both tribes,
plus Capital Vision), and the **Cloak** — see below.

Terrain defence is tech-gated as the wiki describes: forest needs Archery,
mountain Climbing, and shallow water / ocean Aquatism.

## Tribe relations: war, neutral, peace

`polyengine/core/diplomacy.py`, from `.wikicache/Strategy.wiki` and
`.wikicache/Tribe Relations.wiki`. Worth having even in a two-player Domination
game, and load-bearing on a crowded map.

**War is not a state you enter, it is a memory.** There is no declaration —
attacking *is* one, and it lapses by itself: "to be at war, either side must
have attacked the other side at most a turn ago. After that, the relation goes
back to neutral." `attacked_now` / `attacked_prev` are the two generations that
implement "at most a turn ago", rolled over at the start of each player's turn.

**A treaty needs both sides.** `A_PEACE_OFFER` proposes, and offering to someone
who has already offered you *concludes* it — which is why one action type covers
propose and accept. "The Strategy technology is required to send, but not respond
to, a peace treaty", so `can_offer_peace` waives the tech when answering.

While a treaty holds:
- no hostile actions at all — attacking, capturing their cities, infiltrating
- units "freely move past each other": no zone of control, and an ally's unit is
  traversable (though never a tile you may stop on)
- "use each other's roads" — `road_like_mask` includes an ally's territory
- Embassy income doubles, 2 -> 4 each way
- an ally's Cloak is visible and raises no eye symbol

**Breaking it is unilateral and expensive.** `A_PEACE_BREAK` immediately freezes
every one of the aggressor's units for the rest of the turn — so you cannot
betray and strike in the same turn — and *disbands, with no refund*, every unit
of theirs standing inside the victim's borders. The army you marched through
their open border is simply gone.

The relation appears in the global vector as two scalars (share of live opponents
at peace / at war). That is legitimate where the map type was not: your own
treaties are always on your own screen.

**Embassies** were wrong in five ways until 31 Jul, none of them caught by the
177 checks because the Embassy is absent from the Population table the improvement
check reads. Cost 4 -> **5**, income 1 -> **2** (doubled under a treaty), plus
three rules that did not exist: only in a capital still held by **its original
owner**, only **one per tribe**, and never **while at war**. Building one reveals
the 3x3 around the host capital, and *attacking a tribe razes the embassies in
both directions* — which the Mind Bender triggers too, since "converting a unit
is considered an attack".

## Terrain does four things, not one

Easy to forget, because only the first is obvious:

1. **Movement cost / rough terrain**, and mountains need Climbing to enter.
2. **Defence bonus**, tech-gated as above.
3. **Sight.** "Mountain: all units on this terrain have a sight radius of two
   tiles." Taking the high ground is worth a turn, and `rules.terrain_sight`
   feeds the fog kernel alongside `unit_sight` (a unit takes the better of the
   two, so a Scout on a mountain still sees 5x5, not 7x7).
4. **The whole board is remembered, not observed** (audited 3 Aug — four
   separate leaks, all in the oldest code). Cities and units have rendered from
   `mem_*` since the beginning. **Territory, terrain, resources and buildings
   did not** — all four read ground truth for every tile, so on turn 0 a player
   knew the entire map without moving:

   | plane block | what leaked, 18×18 archipelago, 315 unexplored tiles |
   |---|---|
   | terrain | **all 315** — every ocean, every mountain, the shape of the map |
   | resource | 101 tiles |
   | improvement | 13 tiles, **9 of them ruins** |
   | territory | the enemy capital's 9-tile region, lit as "enemy" in otherwise uniform "neutral" fog |

   Terrain was the worst of them, and it quietly falsified this file's own
   claim that the policy infers the map type "water tile by tile, **through
   fog**" — it was seeing all the water at once, and the full terrain grid *is*
   the map type. Measured after the fix: on waterworld, 6 of 105 water tiles
   are visible at turn 0 instead of 105.

   `mem_owner` / `mem_terrain` / `mem_resource` / `mem_improvement` close it,
   written by `fog_kernel` beside the other snapshots. Terrain looks static but
   is not — Clear, Grow and Burn Forest all rewrite it — so gating on
   `explored` alone would still have announced an enemy clearing forest behind
   the fog. An unexplored tile now sets **no** plane in any of the four blocks,
   which reads as "unknown" and is exactly correlated with the explored plane,
   so it reveals nothing; falling through to "neutral" or "field" would be a
   lie the network would learn from.

   **Three tests were passing because of these leaks** and now assert the real
   property: `test_perspective_is_relative_to_the_acting_player` compared the
   two players' territory planes across the whole board (only possible if both
   see everything) and is now scoped to commonly explored ground; the two
   one-hot tests asserted one-hot over every tile and now require one-hot on
   explored ground and **all-zero elsewhere**. When a leak is closed, look for
   the test that was relying on it.

5. **Hidden resources.** "Crop is hidden until Organization or Farming has been
   researched"; Climbing "reveals metal". This is an **invariant 1** rule, not
   decoration — the encoder was showing crop and metal the acting player could
   not see, so the policy could learn to expand toward resources that are not on
   its screen and M5's screen reader could never reproduce the tensor. `obs.py`
   scrubs the plane *and* sets the `R_NONE` plane, because an all-zero column
   would itself mark the tile as interesting. Ground truth is untouched;
   `C.HIDDEN_RESOURCE_TECHS` is the table.

Two movement rules from the Movement page that are equally easy to miss:

- **Costs round up.** "Even if you have 0.5 movement points remaining, you can
  still move onto a tile costing 1 or even 3." So any movement left is enough to
  enter one more tile; the unit simply arrives spent.
- **Roads do not work in enemy territory.** "This only applies to Roads in
  friendly territory or in neutral territory." An invader gets no use of the
  defender's network — which is what stops a Rider crossing an empire in a turn,
  and why roads at home are an asset rather than a liability. `road_like_mask`
  takes the moving player for this reason; cities are road nodes and obey the
  same rule.

## Unit skills are the rules, and they were nearly all missing

**`.wikicache/Unit Skills.wiki` is the reference. Read it before touching
combat.** Eleven skills sat in `units.toml` and were read by *no code at all*
(31 Jul) — a failure with no symptom, because the game still runs and the agent
still trains; the Catapult is simply a better unit than the real one.

| skill | who | what it does |
|---|---|---|
| `dash` | warrior, archer, rider, swordsman, knight, cloak, dagger, scout, rammer, pirate | may attack *after moving* |
| `escape` | rider | may move *after attacking* — but not attack again if it also has dash |
| `persist` | knight | attacks again immediately after a kill, no limit |
| `stiff` | catapult, mind bender, cloak, raft, bomber, juggernaut | does not retaliate when attacked |
| `surprise` | dagger, pirate | its attacks draw no retaliation |
| `splash` | bomber | damages enemies adjacent to the target |
| `stomp` | juggernaut | damages every adjacent enemy when it moves |
| `convert` | mind bender | attacking takes the unit instead of hurting it |
| `heal` | mind bender | Heal Others: +4 HP to every adjacent friendly |
| `scout` | cloak, scout | sees 5x5 instead of 3x3 |
| `independent` | dagger, pirate | costs no city support slot |
| `static` | giant, cloak, dagger, all hulls | can never become a veteran |
| `fortify` | warrior, archer, rider, defender, knight | gets the city defence bonus |
| `creep` | cloak | ignores rough terrain **except mountains** |
| `hide` | cloak | invisible after moving; ignores ZoC and walks *through* enemies |
| `carry` / `water` | hulls | derived into `unit_naval` / `unit_hull_hp_varies` |

Two of those needed the wiki to settle a contradiction:

- **`dash` was inverted.** Every unit could attack after moving, which is the
  skill's *absence* being the special case. A Catapult must now choose between
  repositioning and firing.
- **`creep` was wrong twice over.** The Movement page says creep bypasses zone
  of control; the Unit Skills page says it ignores terrain "except mountains"
  and that ZoC "cannot be negated". The skill's own history decides it: Sneak
  originally did terrain, was removed, Creep replaced it, and Sneak returned as
  the ZoC skill. The Cloak's ZoC immunity comes from **`hide`**, which also lets
  it move *through* enemy units.

`carry` and `water` used to be duplicated as separate `naval` / `hull_hp_varies`
TOML flags; they are now derived from the skill list, because two sources of
truth for one rule is exactly how a skill ends up read by nobody.
`tests/test_unit_skills.py` ends with a guard that fails if any skill in the data
is not mentioned anywhere in `polyengine/`, and `wiki_check.check_unit_skills`
diffs the whole skill-to-unit assignment against the wiki's table.

## Veterans: a promotion is a free heal you can bank

"A unit can be promoted to a veteran after it kills three enemy units (through
attacks or retaliation). Promoting a unit increases its maximum health by five
and then heals the unit completely."

It is **an action, not an automatic consequence**, and it **costs the unit
nothing** — it does not spend the move or the attack. That is what makes the
standard play work, confirmed by the project owner: leave a unit unpromoted,
let it take damage, then promote to get a full heal *and still fight this turn*.
Promoting at full health throws the heal away. `A_PROMOTE`, `can_promote`, and a
`promote_ready` observation plane so the policy can see a banked promotion the
way the client's star icon shows it.

Before this, `unit_kills` was counted and read by nothing, nothing ever
promoted, and `effective_max_hp` never added the +5 — so the veteran flag was
inert, including on the veteran Swordsman a ruin hands out.

## Tile abilities and the four temples

`A_TILE_ABILITY` carries four sub-types, each behind its own technology, all
acting on land you already own:

| ability | tech | effect |
|---|---|---|
| Clear Forest | Forestry | forest -> field, **+1 star** |
| Grow Forest | Spiritualism | field -> forest, 5 stars |
| Burn Forest | Construction | *empty* forest -> field with crop, 5 stars |
| Destroy | Chivalry | removes a building **and the population it paid**, free |

There are **four temples**, not one: Temple (field, Free Spirit, 20),
**Mountain** (Meditation, 20), **Forest** (Spiritualism, **15**), **Water**
(Aquatism, 20). Until these landed, Spiritualism unlocked *nothing whatsoever*
and Meditation only the Pacifist task. A temple is worth 100 points when built
and gains 50 every three turns to a maximum of 300 — the page's prose says "every
two turns" but its own table gives three-turn bands, reconciled by "including
the turn of their construction". `state.improvement_turn` records when each
building went down; `economy.temple_score` reads it.

The **Explorer** (level-2 reward, and a ruin reward) is now the walking figure
the game has: it takes 15 steps towards the nearest fog, revealing as it goes,
and cannot cross mountain, water or ocean without Climbing, Sailing or
Navigation. It used to be an instant radius-4 blob, which is a different shape —
a real Explorer strings out along the frontier.

**Tasks and monuments** are in: all seven non-tribe tasks (Pacifist, Wealth,
Explorer, Killer, Network, Metropolis, Genius) are checked once a turn and
*latched* — a monument once earned is not taken back when the condition lapses.
Each monument is free to place, yields 3 population and 400 points, and only one
may be built per task. **Pirates** too: a Dagger on a Port becomes one and
reverts to a Dagger on landing.

**Map generation follows the real algorithm** (wiki: Map Generation). Read that
page and `polyengine/core/mapgen.py`'s module docstring together; the second is a
transcription of the first. A second source is worth knowing about:
**QuasiStellar/Polytopia-Map-Generator** (`app.py`) is a community port of the
pre-Moonrise generator, and where it overlaps the wiki it agrees, so it settles
the things the wiki only describes in prose — the exact 1/3 outer-city falloff,
the randomised flood fill that hands each tribe its land, the guaranteed
resources beside certain capitals.

**The game has two pipelines and so do we**, which is the single most important
thing to know before touching this file:

    drylands / lakes / archipelago / waterworld
        capitals (quadrants) -> suburbs -> pre-terrain villages -> terrain and
        water -> post-terrain villages -> resources -> ruins, starfish

    continents / pangea
        land -> villages -> *convert* villages to capitals -> terrain ->
        island villages -> resources -> ruins, starfish

"Villages are added after all the land is made, that's why Continents and Pangea
don't use quadrants for capital placement." On those two the capitals are chosen
out of the villages already on the ground: furthest apart, preferring the coast,
one per landmass. Measured, that gives coastal capitals ~90% of the time and
capitals on different continents 100% of the time.

- **All six sizes**: tiny 11, small 14, normal 16, large 18, huge 20, massive 30.
  `size=None` picks what Domination would for the opponent count (1 -> 11,
  2 -> 14, 3 -> 16, 4+ -> 18).
- **Landmasses are grown, not thresholded.** `_grow_blobs` seeds N points and
  accretes tiles one at a time, never letting two blobs touch, so "continents
  ... must be at least one tile apart" holds by construction. Each map type is
  then a choice of how many blobs and how big: one large mass per player on
  continents (30–200 tiles each), a single centre-seeded mass on pangea, many
  small ones on archipelago, islets on waterworld — and for drylands and lakes
  it is *water* that is grown, as lakes inside the land, with the border ring
  forced to land ("a border of land bridges will always generate on the edges").

  The generator used to threshold smoothed noise instead, and the result was
  *speckle*: a "continents" map came out as a lace of one-tile isthmuses you
  could walk across, so on the one map type built around ocean, Ports, Bridges
  and boats had nothing to do. `tests/test_mapgen.py` now asserts you genuinely
  cannot walk from one capital to the other on continents.
- **Water depth is an edge rule.** "Ocean ... does not share any *edges* with
  land tiles" — corners do not count, so a tile diagonally off a headland is
  still deep ocean. Getting this wrong shrinks the ocean and quietly changes
  what Aquatism and hull movement are worth.
- **Terrain is per tribe, in exact proportions.** The land is partitioned by a
  randomised flood fill from the capitals (each tribe taking turns, which is
  self-balancing and gives ragged natural borders), and each region is then
  dealt its terrain by *count*, not by per-tile sampling: "since update 2.0.58,
  terrain will always be generated in accordance with the percentage rates".
  Base (Luxidoor) is 48% field / 38% forest / 14% mountain, and tribe
  multipliers apply in the documented order: mountain first (rescaling forest
  and field), then forest (rescaling field), then field is the remainder.
  The result is stored per tile as **`state.tile_tribe`** — the biome is real
  map state, fixed at generation, and quite separate from `owner`, which changes
  hands all game. The viewer tints it and names it in the tile inspector.
- **Resources only spawn within two tiles of a city**, and a tile *adjacent* to
  one is ~3x richer than one two away (18% fruit vs 6%). Expansion is how you
  reach resources at all. **Starfish are the documented exception** — they
  "spawn on any water tiles, and are scattered across the map", which is what
  makes sailing out for one worth the turn.
- **Some tribes are promised a start.** Kickoo gets two water tiles with a fish
  in each *even on drylands*; Imperius two fruit, Bardur two game, Zebasi one
  crop, all adjacent to the capital. Without this a Bardur start on an unlucky
  map has nothing to hunt, which is its entire early economy.
- **Tribe water multipliers are deliberately NOT applied.** Kickoo's "2.0x
  water" and Aquarion's "1.5x" are documented as bugged in the real game — "this
  effect is bugged and does not currently apply to map generation" — and
  Oumaji's 0.5x is "found in the source code but ... not translated into the
  world generation". `tribes.toml` keeps the numbers; `mapgen.py` does not read
  them. Do not "fix" this.
- **Capitals go one per quadrant** on the four types the wiki says use quadrants,
  never within two tiles of the border, and on land if the quadrant has any.
  Quadrants alone were not enough, since two capitals either side of a shared
  border landed 2 tiles apart, so each is placed furthest from those already
  down. Villages keep 2 tiles from the edge (1 for the pre-terrain pass) and 2
  from each other.
- **A map only seats so many players.** "Tiny maps support a maximum of nine
  players, while other maps support up to 16" — `max_players_for_size`, enforced
  by `new_game`, which refuses rather than dealing a map it cannot fill. Below
  tiny (sizes the game never uses but our smoke runs do) the cap scales by area
  at the official rate of ~13 tiles per player, so a 6x6 seats two.
  `_ensure_capitals` is the backstop underneath that: both placement routes can
  still come up short on a cramped map, and a player without a capital has no
  city and no unit — dead before the first move, game terminal at turn 0. That
  is not hypothetical; it showed up as a training smoke run whose rollouts
  collapsed from 1024 steps to 64.
- **Capitals share a continent when the map is crowded.** "Capitals are placed on
  different land masses, *space permitting*" — with two players on a normal map
  they always get their own, but four cannot each have a 30-tile continent, and
  8 of 10 seeds put at least two of them on the same one. The "you must sail to
  reach the enemy" assertion in `tests/test_mapgen.py` is therefore scoped to
  two players on purpose. Do not generalise it.
- **Which village passes run depends on the map type**, per the wiki's feature
  table, transcribed as `SUBURB_TYPES` / `PRE_TERRAIN_COEFFICIENT` /
  `ISLAND_VILLAGE_TYPES` / `QUADRANT_TYPES` and pinned by a test: suburbs (up to
  two beside each capital) on Lakes and Archipelago, pre-terrain villages on
  those plus Water World at the documented density coefficient, post-terrain
  villages everywhere, and **tiny island villages** — villages with no land
  neighbour at all — on Continents, Pangea *and Water World*.
- **Ruins** (4/5/7/9/11/23 by size) spawn on any terrain but shallow water, never
  beside a capital or another ruin, with at most a third of them on deep ocean;
  **starfish** at one per 25 water tiles, never beside a city, lighthouse or
  another starfish. Both are examined by the same action — see below.

All **12 regular tribes** are in, with their real starting tech, unit and stars
(Luxidoor has no starting tech and a level-3 capital instead). The spawn
multipliers are load-bearing, not decoration: Bardur land grows **zero** crop,
Vengir is metal-rich and fruit-barren, Xin-xi's 1.5x mountain and 1.5x metal
compound.

Still simplified, and deliberately: a ruin never shares a tile with a resource
(the wiki allows it, but the resource is meant to be *invisible* until the ruin
is cleared, and we have no way to hide it from the observation), and the exact
"weighted randomness" the wiki mentions for quadrant capitals is a uniform draw
among the furthest tiles.

## EXAMINE: ruins and starfish are one action

`A_EXAMINE` covers both, because the game gives them one mechanic: "Examining a
ruin requires a unit to **start the turn** on the ruin and consumes the unit's
actions for that turn (like capturing a village)", and a starfish is harvested
"much like if it were examining a ruin". Starfish need **Navigation** and pay 8
stars. Ruin rewards are drawn uniformly from those whose condition holds:

| reward | effect | condition |
|---|---|---|
| Resources | 10 stars | always |
| Scrolls of Wisdom | a free tech | something is researchable |
| Population | 3 population to the best capital | you own a capital |
| Explorer | reveals the map around the ruin | a tile in the 5x5 box is dark |
| New Friends / Rammer | veteran Swordsman on land, veteran Rammer carrying a Warrior on water | by terrain |

Two of those were silently unreachable when first written, which is the kind of
bug that shows up as "the agent ignores ruins" rather than as a crash:

- **Explorer was never in the pool at all.** It is listed in `RUIN_REWARDS` and
  was simply never appended.
- **The unit reward could never once be paid.** A unit must be standing on the
  ruin to examine it, so the spawn tile was always occupied and the code fell
  back to stars — every single time. The wiki's own trivia has the answer: "If
  the ruin provides a unit as a reward, the examining unit is **pushed** in a
  forced unit spawn." `push_unit` in `actions.py` does that.

## Forced unit spawns, the un-siege, and the Houdini

Read `.wikicache/Forced Unit Spawns.wiki` before touching this; it specifies the
whole mechanic and every clause below is load-bearing.

Two things must appear on a tile that is usually already occupied: a ruin's unit
reward (the examiner is standing on it by definition) and a city's **super-unit**
reward. Both go through `push_unit`, and `state.unit_facing` — the compass index
of each unit's last move, by net displacement since the engine keeps no path —
decides where the occupant goes:

| the occupant | pushed |
|---|---|
| friendly, has moved | the way it was going |
| **enemy, has moved** | **the opposite way — back where it came from** |
| ranged, has attacked | the direction it last shot |
| never moved | towards the centre of the map |
| standing on the exact centre | south |

then, if that tile is blocked, "counterclockwise and then clockwise one tile at
a time" — so facing, −1, +1, −2, +2, … with the reverse direction tried last.

**The enemy reversal is the un-siege.** "The forced spawn of super units are
commonly used in besieged cities to push out the invader": the besieger walked
*onto* your city, so its recorded direction sends it straight back out and the
siege breaks without a shot. Taking the super-unit reward on a besieged city is
a standard play, and the engine has to offer it.

**If there is nowhere to go, the unit is destroyed** — "it will be removed from
the game entirely". The community calls this a **Houdini**: ring your besieged
city with eight units, level up, take the Giant, and the enemy Giant standing on
the city simply vanishes. It is the cheapest way in the game to delete a super
unit.

Crucially it is *not* scored as combat: "this does not count as a kill for the
Gate of Power, nor does it count as an attack for the Altar of Peace." So a
Houdini moves neither `kills` nor `losses` and a Pacifist streak survives it. Get
that wrong and the agent learns to farm monuments with a mechanic the real game
does not credit.

The Giant used to be **silently dropped** if the city tile was taken, which made
the strongest reward in the game a trap: you picked it and got nothing, with
nothing in the log to say why.

**Not simulated yet:** special tribes only (excluded by choice). The viewer lists
this so an empty log never reads as "nothing happened".

**There is no trained agent right now, by design.** Every checkpoint predating
28 Jul is architecturally dead: the observation went 64 -> **83** planes and the
action head 8 -> **16** (Disband, Upgrade, Examine, Promote, Heal Others, Tile
Ability, and the two diplomacy actions), so nothing will load. They
were deleted rather than left in the repo to tempt someone. Training starts from
scratch, and the previous numbers (55% vs ScriptedBot at 11x11) are not
comparable to anything measured against the current rules.

## Rollout speed: where it went, and where it still goes

`scripts/bench_throughput.py` is the M1 gate. PLAN.md wants **≥5,000 micro-steps
per second per core**; measured 3 Aug it is **3,659**, up from 1,340.

The 2.7x came from one place. `enumerate_actions` and `masks.legal_sources`
each brute-forced the whole tile x improvement cross product — 121 x 27, every
decision — which profiled at **9.5M `can_build` calls per 3,200 decisions**, 44%
of rollout time. `economy.build_candidates` now narrows that first and both
callers share it. It is a **conservative pre-filter only**: everything it drops
is something `can_build` refuses anyway, and `can_build` is still the only
authority on a pair, so it cannot change what is legal.

What it drops, and why each is safe:

| dropped | why |
|---|---|
| improvements costing more than your stars | checked on *both* branches of `can_build` |
| improvements whose tech you lack | likewise |
| map features (ruin, lighthouse) | mapgen places them; not on the Embassy branch |
| monuments whose task is unearned or already built | same |
| tiles that already carry a building | refused on both branches |
| city tiles (unless the Embassy survived) | everything but the Embassy is refused there |
| neutral ground (unless roads/bridges survived) | nothing else may go there |
| rival capitals (unless the Embassy survived) | nothing else may go there |

`can_build` calls fell 9.5M -> 568k. The profile is now **flat** — no single
hotspot — so the next gain needs structure, not another filter: vectorising the
enumeration or moving it into a kernel.

The one obligation this creates is pinned by
`tests/test_masks.py::test_build_candidates_never_drops_a_legal_pair`, which
compares the filter against the full cross product at every decision of a real
game. If it ever narrows too far it silently removes moves from the agent's
action space — the hidden capability ceiling invariant 2 is about, and nothing
would crash to tell you.

## What to do next

**Read `docs/TRAINING_LOG.md` first.** Runs and checkpoints are gitignored, so
that file is the only surviving record of runs 2–7 — what each measured, which
explanations died, and the one finding that cost two whole runs to establish:

> Widening the training distribution all at once **erases** what the agent had
> rather than adding to it. Run 4 was beating a Crazy bot 19.8/32 and climbing
> on two map types; the boundary widened it to six and it fell to 10.2/32 and
> never recovered. Runs 5 and 6 started wide and never learned at all.

The high-water mark of the project is **run 4, 22/32 (69%) against Crazy at
eval@550**, and that checkpoint no longer exists. Re-reaching it is the first
milestone for any new run.

Two earlier diagnoses in this file were tested and did **not** survive: sparse
terminal reward and exploration collapse. Both were real and both were fixed,
and neither was the binding constraint — see the "explanations that did not
survive" section of the training log before re-deriving them.

The sizing table below stops at 6.4M. It does **not** extrapolate: "rollout time
is flat across net sizes" held only because the GPU forward was negligible
beside CPU env stepping, which stops being true well before 100M. The training
log has parameter counts and VRAM estimates up to 512×20 (99M).

The sizing measurement that drove those numbers, and which should be redone
before any future scale-up:

| net | params | rollout | update | peak VRAM |
|---|---|---|---|---|
| 64×6 (old) | 0.58M | 1.87s | 2.23s | 1.8 GB |
| 96×8 | 1.57M | 2.07s | 3.07s | 3.0 GB |
| **128×10** | **3.37M** | **2.09s** | **4.39s** | **4.7 GB** |
| 160×12 | 6.17M | 2.10s | 6.97s | 6.8 GB |

The headline: **rollout time is flat across net sizes** — it is CPU-bound, so a
bigger network is nearly free during collection and costs only in the PPO update.
That is why growing the net was cheap and why item 1 below is still the ceiling.

1. **Turn on parallel rollout** and measure it on the training machine (below).
2. **A bigger network still** — 160×12 fits, but only pays off with more
   parallel environments; otherwise the update dominates.

### Parallel rollout: `--workers`

`polytrain/parallel.py` steps, masks and encodes the games on worker processes
over shared memory, while the trainer batches the network. `--workers -1` on
`train_league.py` or `train.py` uses one worker per core less one; the default,
0, is still the single-process loop. (`-Workers` on `train_overnight.ps1`.)

**It must not change results, only time.** Every random draw happens in the
trainer, so self-play is *bit-identical* to `rollout.collect` and no result
depends on the worker count. `tests/test_parallel.py` asserts both. The reward
book-keeping is shared (`_book`, `episode_outcome`, `_credit`, `_advantages`) and
so is the sampling (`HeadSampler`), so change those rather than one of the loops.

Measured on a 4-core cloud box with **no GPU**, 11x11, micro-steps/s:

| 4 cores, CPU only | single process | 3 workers | |
|---|---|---|---|
| 48 games, network excluded | 1,454 | 3,626 | 2.5x |
| 256 games, network excluded | 1,419 | 3,932 | 2.8x |
| 48 games, 96x8 net *on the CPU* | 652 | 784 | 1.2x |

The first two rows are what the workers do; the last shows the ceiling when the
network is the bottleneck. **The speedup with a GPU has not been measured.** Run
`scripts/bench_rollout.py` on the training machine before sizing a run on it.

## The training distribution: four axes, widened on a curriculum

Training used to vary exactly one thing about the world — the map type — and
hold the rest at an 11x11 duel between Imperius and Bardur. An agent trained
that way has never seen a large board, has met **two of the twelve tribes**, and
has never played a game in which diplomacy could pay for itself, because a
treaty with your only opponent is a slower way to draw.

`polytrain/curriculum.py` owns all four axes — size, map type, seat count,
tribes — and how they widen. Presets `legacy` / `duel` / `standard` / `ffa`, or
an inline spec (`11:2,14:2/3,16:2/3/4`); `--curriculum` on `train_league.py`
selects one and overrides `--size`. **Omitting it keeps the old fixed behaviour**,
so existing commands are unchanged.

**Size is per iteration; everything else is per game.** Not a style choice:
`PolicyEncoder.encode` pads a batch to `max(sizes)`, so one 18x18 among 64 games
makes all 64 cost 18x18. Rotating size per game would put the largest board in
nearly every batch. Seat count and tribe do not change tensor shape.

Stage boundaries are **rescaled to the run length** (`with_horizon`), or a
200-iteration experiment would never leave stage one and would be a duel-only
run wearing the name `ffa`.

### Multiplayer was nearly free, except for one thing

The engine seats 16 (9 on tiny) and refuses a map it cannot fill. The spatial
planes are binary own/enemy, so 16 players encode exactly like 2. `heuristic.py`
already scaled its Domination tilt by `n_opponents`. Self-play rollout already
stored every seat.

What was missing was in the **global vector**: relations were two aggregates
("share of opponents at war"), and `A_PEACE_OFFER` takes a **player id** as its
sub-type. The policy was being asked to choose a treaty partner out of a vector
that could not name one. There is now one row per seat, indexed by absolute
player id — `seat_exists, is_me, alive, at_peace, at_war, offered_me, i_offered,
seen_cities, seen_units` — so row *k* describes player *k* and the sub-type
head has something to point at. Every feature is on a real screen: the tribe
list, the diplomacy panel, and your own fog memory. `global_dim` 62 -> **206**,
and `global_layout()` now names the blocks the way `plane_layout()` always did.

Two fixes fell out of the same work: `learner_seats = [i % 2 ...]` pinned the
learner to seats 0 and 1, so on a six-player board four tribes were never
learned from; and `evaluate.play_pair` played two games per map, so seat 2+ was
never played at all. Both now rotate over the seats the game actually has.

### The turn cap is per game now

Real Domination has **no time limit**; ours is a training device, so its shape is
ours to choose. It scales with the board's *linear* size (what a bigger map
costs is travel — crossing a 30x30 is ~3x an 11x11, not 9x) plus a share per
extra tribe. `C.turn_cap_for(size, players)`: 11x11 duel 100, 20x20 8-player
422, clamped to [30, 600]. `state.turn_cap` carries it and **the replay header
carries it too** — it is now part of what determines a game, exactly like
`map_type`, whose absence from that header broke the differential gate for
months. `tests/test_curriculum.py` round-trips a non-default cap through
`check_determinism` for that reason.

### Who plays whom, and why Elo needed fixing

A league iteration used to fill **every** non-learner seat with copies of one
frozen checkpoint, so a six-player game was the learner against five identical
opponents. Now each seat draws its own member (`League.sample_opponents`), and
`make_seat_opponent_fn` groups them so each distinct opponent still runs one
batched forward pass. An opponent that needs to know which game an action is for
opts in with `wants_indices` — arity sniffing does not work here, since these
are all closures with bound defaults. Self-play iterations are unchanged: every
seat is the live net.

**Elo is a two-player rating system, and nobody had noticed.** It asks "what
fraction of a head-to-head did you win?", and scoring a free-for-all as
1-if-you-won hands an *equal-strength* player 1/N rather than the 1/2 Elo
expects. Measured on the real `record_results`, at identical strength:

| seats | winner-take-all | average pairwise |
|---|---|---|
| 2 | +0.5 ± 29.9 | **+0.5 ± 29.9** |
| 3 | −62.1 ± 39.8 | +2.0 ± 32.5 |
| 6 | −129.7 ± 23.0 | +9.2 ± 14.8 |
| 16 | −236.2 ± 28.8 | −0.3 ± 12.8 |

The learner deflated and the pool inflated purely from seat count — and PFSP
samples opponents *by rating*, so this corrupted which opponents it faced.
`rollout.pairwise_score` averages the result against each opponent
individually, which is unbiased at any N and at N = 2 is **identically** the old
1 / 0.5 / 0. That equality is the point: duels and every rating already recorded
are untouched. This was a latent bug, not a new one — N was always 2 before.

**The terminal reward is rank-based** for the same reason: `2 * pairwise - 1`
spans [−1, +1] and at N = 2 is exactly the old +1 / 0 / −1, but in a sixteen-
tribe game the runner-up no longer scores the same −1 as whoever was eliminated
on turn three. `standing()` ranks survival first and then `Game.score`, so it
agrees with `Game.winner()` by construction rather than by coincidence.

### Eval reports where it is weak, not just how weak

`MatchResult.buckets` breaks the win rate down by size, seat count and map type,
and `train_league` logs it. A single average over a curriculum is the wrong
summary: "62%" can be 90% on the small duels the agent has seen a thousand times
and 30% on the crowded boards it barely knows, and the average hides the number
you needed.

**Expect FFA to be slow.** A win among sixteen tribes is rarer and its credit
more diffuse than in a duel, on top of the sparse-terminal-reward problem
already diagnosed as the plateau cause. That is why the wide end is a late
curriculum stage and not the default.

## Training across map types

Rollouts and evals both **rotate map types** — `--map-types` on
`train_league.py`, default `drylands,lakes,continents,archipelago`, picked per
game by seed in `rollout._make_game` and per pair in `evaluate.play_match`. An
agent that only learned dry maps now shows it in the eval line instead of looking
fine until someone puts it on water.

**The map type is never told to the network.** It reads water tile by tile out of
the terrain planes, through fog, and has to conclude for itself that this world
wants Ports and boats rather than Riders and roads. There was briefly a "wetness"
scalar in the global vector; it is gone, because it is a shortcut M5's
screen-reading agent could not reproduce and it makes the strategy switch a
lookup instead of an inference. `tests/test_obs.py` pins the global vector as
identical between a drylands and a water-world map of the same seed.

The map-generation fidelity gaps that were deferred here are **closed** (30 Jul):
landmasses are grown rather than thresholded, Pangea is centre-seeded, and
capitals prefer the coast. See the map-generation section above.

## Traps that have already bitten

- **Checkpoints get clobbered.** A 2-iteration flag test once overwrote a
  300-iteration run because it used the default `--out`. Always pass an explicit
  `--out` for throwaway runs.
- **`torch.multinomial` on a NaN row returns an out-of-range index** rather than
  raising, which later faults inside an unrelated `gather` as an async CUDA
  assert with a misleading traceback. Guarded now in `polynet/net.py`.
- **The viewer used to embed JS/CSS in a Python string**, where escapes were
  treacherous: `\25b8` in a CSS rule parsed as a Python octal escape and the
  glyph came out wrong with nothing in any log to say so. **Fixed structurally** —
  `polyengine/viewer/assets/` holds real `.js`/`.css` files, inlined verbatim,
  and `tests/test_viewer.py` asserts each asset reaches the page byte-identical.
  The other half of the lesson stands: **canvas code cannot be reviewed by
  reading it.** After editing, regenerate a replay and actually look at it —
  headless Edge writes a PNG and both the deer-under-the-warrior and the
  twenty-pixel capital flagpole were found that way and no other.

  ```bash
  & "C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe" --headless=new \
      --disable-gpu --virtual-time-budget=8000 --window-size=1600,1000 \
      --screenshot=shot.png "file:///.../replays/dev.html#f=900"
  ```
- **THIS MACHINE BUGCHECKS UNDER SUSTAINED GPU LOAD.** Four crashes on
  27–28 Jul, every one with *byte-identical* bugcheck parameters:
  `HYPERVISOR_ERROR 0x00020001 (0x28, 0x1, 0x29b92701, 0xfc801000)`, each
  alongside a WHEA **fatal hardware error** (Event ID 1) and corrected
  **PCI Express AER** errors naming the GPU (`PCI\VEN_10DE&DEV_2DB8`, the
  RTX PRO 1000, Dell subsystem `1028`). It presents as HYPERVISOR_ERROR rather
  than the usual `0x124` because VBS is enabled. This is **not a bug in this
  repo** — our workload is just a reliable stress test. Time-to-crash is
  variable (2h43m once, 9 minutes another time), so only the *signature* is
  deterministic, not the timing.

  **Ruled out — do not re-investigate these:**
  - *Wake from sleep.* Two crashes followed a Modern Standby exit within 15
    min, which looked compelling, but a later crash happened with no standby
    transition for 18 minutes beforehand. Correlation was coincidence.
  - *PCIe ASPM.* Already `Off` on AC before any of the crashes.
  - *GPU power limit.* Not settable on this laptop part (`nvidia-smi` reports
    `N/A`; default 50 W, max 65 W).

  **Still untried, in order of likelihood:** NVIDIA driver update/rollback
  (was 32.0.15.9608, 30 Mar 2026), Dell BIOS update, warranty claim. Note the
  PCIe link negotiates **x4 width on a Gen5 link**, which is worth raising with
  Dell alongside the AER errors.

  *Because of this, long runs must be crash-resilient — see below.*
- **Elo used to reset on `--resume`.** Fixed: `League.state_dict()` /
  `load_state_dict()` persist the pool and Elo to `<out>/league.pt`, and
  `--resume` now also restores the Adam optimiser state and RNG. Ratings are
  comparable across a resume boundary again.
- `_fill_by_id` in `rules.py` tolerates missing optional TOML keys; `from_dict`
  derives dtypes from `_allocate()` so adding a state array can't silently break
  serialization (it did once).

## Long runs on a machine that crashes

Because of the bugcheck above, `train_league.py` is built to lose minutes, not
nights. Four mechanisms, all of them tested:

| flag / file | what it does |
|---|---|
| `--save-every N` (default 5) | writes `latest.pt` every N iterations, not just at eval |
| `--auto-resume` | picks up `<out>/latest.pt` if present; safe to pass on a fresh run |
| `checkpoint.save_atomic` | write-to-`.tmp` + `fsync` + `os.replace`, and rotates a `.bak`, so a crash mid-save cannot tear the file |
| `checkpoint.load_resumable` | falls back to `.bak` if the primary is truncated; returns `None` rather than dying |

`scripts/launch.py --config configs/run7.json --out <dir>` wraps all that in a
restart loop on any OS, and `scripts/size_run.py` sizes a run for the machine.

The older Windows form: `scripts/train_overnight.ps1` wraps all that in a restart loop, and
`scripts/Register-Overnight.ps1` registers a **logon** scheduled task so the loop
survives the reboot that follows a bugcheck:

```
crash -> reboot -> logon -> task -> supervisor -> --auto-resume
```

Two power settings matter and are already applied (`powercfg`, AC): idle
standby and hibernate are both **never**. A 10-minute idle sleep once cost a run
68 minutes mid-training. The supervisor additionally holds `ES_SYSTEM_REQUIRED`
for its lifetime, so the machine stays awake even if a Windows update resets the
power plan.

**Remove the task when the run is done**, or training starts on every login:

```bash
powershell -ExecutionPolicy Bypass -File scripts/Register-Overnight.ps1 -Remove
```

Checkpoint promotion now uses a **held-out** gate: with `--league-scripted`,
ScriptedBot is a training opponent, so `best.pt` is selected on the OSLA win rate
instead (`blob["gate_name"]` records which). Selecting on an opponent you train
against measures sparring, not strength.

## What "winning" means

One definition, used everywhere:

> destroy every opponent, or lead on **score** when the turn cap hits.

`Game.score` is Polytopia's published formula (wiki Score page): 5 points per
star of unit cost (super units 50), 20 per territory tile, 5 per explored tile,
100 per city plus 50 per level above 1, 250 per Park, 400 per monument, 100 per
temple, 100 per **tier** of each technology. Stockpiled stars score **nothing**.
The wiki supplies its own anchor — "level 1 city + 9 tiles territory = 280
points" — which `tests/test_score_and_bot.py` pins.

`Game.winner()` and `rollout._score_winner` both use it. They used to be two
different functions and disagreed on **15%** of turn-capped games; that is now
0%, measured the same way.

`agents/heuristic.py` is the *static* eval for baselines and PPO shaping. It is
the score lead over the strongest opponent, plus a **Domination tilt** whose
weights come from the game's own Domination rating rather than from taste:

    battle skills     (enemy killed + 1) / (friendly lost + enemy killed + 1)
    tribes destroyed  eliminated / total opponents (with a continuous
                      "pressure" term so a search has a slope to climb)
    speed skills      100% at 10 turns per enemy

`DOMINATION_WEIGHT = 200` caps the whole tilt at about two cities: enough to
break an even position toward the aggressive line, not enough to buy one kill
with an army. Battle skill being a *ratio* is the point — a raw kill count would
call trading two units for one progress.

## Stealth: how the Cloak actually works

Getting this wrong is easy and the failure is silent, so the rules in full:

- A Cloak is **visible when trained**, and hides the moment it *moves*. It is
  revealed again by capturing a village (and, unimplemented, exploring a ruin or
  breaking ice).
- An adjacent enemy unit gets an **eye symbol on itself** — not the Cloak's
  position. The wiki's illustration is three neighbouring units each showing an
  eye; the player triangulates. The observation carries this as the
  `cloak_sense` plane, flagged on OUR units.
- Walking into a hidden Cloak **reveals it and cancels the move, without
  spending the action**. So the move must be *legal to attempt*, and the mover
  may then attack what it found.

The trap: it is not enough to scrub the Cloak from the observation. Every rule
the enemy's move generation touches has to be blind to it too. A hidden Cloak
used to block its tile and project zone of control, which carved a five-tile
hole in the enemy's reachable set — and the policy samples from that mask, so it
could read the Cloak's exact position out of its own action space with the
observation never mentioning it. `hidden_from()` / `occupied_mask()` in
`movement.py` exist for this, and `attack_targets` filters the same way.
`tests/test_cloak_and_actions.py` asserts the enemy's legal moves are
byte-identical with and without a hidden Cloak nearby.

## Bot difficulty

`ScriptedBot(difficulty=...)` follows what the wiki says separates Midjiwan's
bots: aggression and income, not a different program. Easy/normal/hard/crazy
receive 1/2/3/5 stars per turn, so `income_bonus` carries the surplus over the 2
a level-1 capital already makes; `ScriptedBot.crazy()` is the M5 target. Call
`bot.apply_handicap(game, seat)` once before play, or the handicap is not
applied. Measured over 24 mirrored games (31 Jul, after the unit-skill work):
normal beats Random 100% in 13 turns, crazy beats normal **83%** in 31, hard
beats easy 54% in 45. Crazy's margin grew from 58% because the skills it leans
on — dash, persist, the veteran promotion — did not exist before.

**Difficulty also sets diplomacy**, matching the wiki: "easy bots will almost
always be peaceful until provoked, while crazy bots may be immediately hostile".
Easy and normal open peace talks, hard accepts but tears the treaty up once it is
plainly stronger, crazy neither offers nor accepts. One predicate (`wants_peace`)
decides offering, accepting and breaking, and it has to: the first version used
separate thresholds and produced a **betrayal loop** — a hard bot broke its
treaty (freezing its whole army for the turn), accepted the same tribe's offer
next turn, and broke it again, 39 times across six games, losing more than it won.

Two normal bots now make peace and run to the turn cap (85 turns, decided on
score) about 20 games in 24. That is legitimate Polytopia, but it is worth
knowing before using ScriptedBot as a *training* opponent: peaceful games are
long, and long games mean fewer terminal rewards per iteration. The M5 target,
`ScriptedBot.crazy()`, never makes peace.

## Watching games, and playing them yourself

```bash
# watch a recorded game
.venv\Scripts\python.exe scripts/record_replay.py --net checkpoints_11x11/best.pt \
    --p0 net --p1 scripted --size 11 --map-type continents --open

# play one yourself, in the browser
.venv\Scripts\python.exe scripts/play.py --opponent scripted --map-type lakes --open
.venv\Scripts\python.exe scripts/play.py --opponent net --net checkpoints_big/best.pt --open
```

`polyengine/viewer/` is a **package of real `.js`/`.css` files** inlined at
render time, not a Python string (see the trap below). The replay page is still
a single self-contained document — no server, no CDN — because a replay you
cannot open by double-clicking is a replay nobody looks at. `#f=900&tab=tech`
in the URL deep-links a frame and a panel.

The board is drawn as Polytopia draws it: a **2:1 isometric grid of blocks**,
painter-sorted on `x + y`, with water sunk below land so coastlines have a lip
and mountains raised so they occlude what is behind them. Territory is a
**coloured rope traced along tile edges** where the neighbour's owner differs,
not a tint — a tint has to be kept so faint to avoid fighting the terrain that
it stops being readable, which is what the old viewer did. All the art is canvas
primitives; the moment it became an image asset the page would stop being one
file. The **tech tree is the game's wheel** — tribe at the hub, five branches
subdividing their own angular slice — laid out from `tech_requires` rather than
hardcoded to today's 5/10/10 shape.

Two rules the sprite code exists to serve, both learned by getting them wrong:
a health bar is drawn **only on a damaged unit** (one per unit turned the board
into a field of bright rectangles), and a resource on a tile that already has a
unit or city moves back and shrinks (a Warrior standing on Game looked exactly
like a man riding a deer).

**Play mode is fog-honest, and that is the whole point of it.** The server sends
a frame built by `replay.fog_frame`, which rebuilds the board from the same
`mem_*` arrays `obs.py` reads: unexplored terrain is **erased, not dimmed**, a
remembered enemy has a type and an owner but no HP, and opponent stars, score,
research and kill counts come back as `-1` and print as `?`. Invariant 1 says
the observation may only contain what a human can see; this is the same rule
pointed the other way, and without it "I played the network" means nothing.
`--reveal` turns it off for debugging.

**The play UI never invents a move.** The client posts back an *index* into the
legal list the server just sent, so there is no vocabulary in which the browser
could express an action the engine did not offer. That is invariant 2 enforced
by construction: drift shows up as a button that raises rather than as a silent
capability ceiling, and new engine actions need no UI work at all — promotion,
Heal Others, tile abilities and the diplomacy pair all appeared by themselves.
`PlaySession` lives in `polyengine/viewer/session.py` so it can be tested;
`scripts/play.py` is only a CLI.

**The cost of that design is discoverability, and it has bitten twice.** Showing
only *legal* actions means an illegal one is invisible with no hint it exists,
and the source tile of an action is often somewhere you would never click: a
Capture is offered on the village your unit stands on, an Examine on a ruin, a
harvest on what looks like bare grass. Both "there is no way to train units" and
"I cannot harvest" were really "I could not find it". Three things answer it,
and none of them restate a rule:

- every tile that is the source of *any* legal action is outlined in gold;
- with nothing selected the HUD groups the whole legal list into plain lines
  ("2 tiles can be harvested"), so a new action type gets a line for free;
- a city that cannot train prints the observable facts — support used, whether
  a unit is standing on it, stars — rather than the rule, because a second copy
  of the rules in JavaScript is exactly what would drift from the first.

`tests/test_viewer.py` sweeps twelve games through `PlaySession.apply`, biased
towards the rare verbs, and asserts every offered action applies and that Move,
Attack, Capture, Examine, Train, Build, Research and Reward are all reached in
ordinary play. Promote and Heal Others are too rare for a sweep — a unit needs
three kills, a Mind Bender needs a hurt neighbour — and are pinned directly by
`tests/test_veterans_and_abilities.py` and `tests/test_unit_skills.py` instead.

Replays are gitignored (an 1,800-frame 11×11 game is ~11 MB); regenerate them.
