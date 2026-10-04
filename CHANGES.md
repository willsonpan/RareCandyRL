# Changes in this revision (Showdown parity follow-up)

Audit findings (26 mechanics groups + Imprison interface item): all were already fixed in the uploaded
repository, each with a regression test in `tests/test_showdown_parity.py`; re-verified here.

New engine-vs-Showdown harness: `tests/showdown_differential/` (pinned Showdown `3661ce4`; gen3ou, gen2ou,
gen1ou). Final result: 10,000 / 10,000 [Gen 3] OU, 1,500 / 1,500 [Gen 2] OU and 2,000 / 2,000 [Gen 1] OU
generated battles match Showdown at every decision.

Gen 3 fixes found by the harness (tests in `tests/test_showdown_parity_followup.py`):
- Pursuit never intercepts Baton Pass (README previously claimed it did).
- Exact speed ties and simultaneous switch-ins use Showdown's speedSort shuffle.
- Roar / Whirlwind pick the replacement in Showdown's slot order.
- Double replacements resolve one Pokemon at a time; a faster newcomer's Spikes KO cancels the slower
  one's entry effects (gen 3), and nothing happens after the battle has ended.
- Encore lasts 3-6 turns (the extra turn is a gen 5+ rule).
- Flash Fire is a damage modifier chained with the screens, not an attacking-stat boost.
- Toxic's counter resets on entry (skipped when the entry is cancelled).
- A Choice item stolen with Thief locks the user (gen 3-4 AfterMove lock).

Gen 1 / gen 2 rules (new rule fields set by the gen 1 / gen 2 presets, all copied from Showdown's mods):
`damage_formula`, `accuracy_rule` (replaces `miss_1_256`), `same_type_status` (replaces
`same_type_status_immunity`, now also only par/brn/frz), `no_flinch_sleeping_frozen`, `phazing_last_only`;
plus: +63 maxed stat experience, 61 max PP for 40-PP moves, gen 1 crit chance (was half), gen 1 Recover /
Soft-Boiled (always failed), gen 1 Substitute, gen 1 Wrap user may switch, gen 1 sleep cancels recharge,
gen 1 recovery glitch, gen 2 Rest while asleep, gen 2 Pursuit with a sleeping user, gen 2 Present, gen 2
Belly Drum, gen 2 stat items, gen 2 Toxic -> poison on entry, gen 1-2 confusion damage, Roar entry order in
gen 1-2, partial traps ending for good when their user leaves.

Rules list: options with no Showdown counterpart are kept as opt-in extras and reported by
`Rules.extras()` / `schema()["extraRules"]` (bag items, Switch Priority Clause off, turn limit != 1000,
reveal settings Showdown cannot express). Egg-move / event combinations remain unchecked on purpose
(they never affect a battle). Old saved rules with the replaced fields are translated automatically.

Gen 1 / gen 2 full-parity pass (tests in `tests/test_showdown_parity_gen12.py`):
- New rule fields: `substitute_rule` (gen3 / gen2 / gen1), `protect_rule` (gen3 / gen2), `counter_rule`
  (gen2_3 / gen1), and `faint_handling = "gen1"`.
- Gen 1-2 Toxic counter kept in Showdown's residualdmg volatile (retained through Rest / Heal Bell, passed by
  Baton Pass, powering later poison / burn); gen 1 Leech Seed advances it and heals the full amount.
- Gen 2: type items x1.1 at ModifyDamage; Substitute blocks only some status moves, Swagger's boost passes,
  drain moves miss, recoil 1, stalling moves fail; Protect 127/255 chain; Swagger misses at +6 / 999;
  Miracle Berry cures confusion at once; Nightmare ends on waking; Rain Dance / Sunny Day restart their
  weather; Pursuit ends a faster switcher's Destiny Bond; Perish Song faints resolve before later residuals.
- Gen 3: a weather ability makes a same-kind move weather permanent.
- Gen 1: stored modified stats with the paralysis / burn glitch; Wrap model (2-turn trap that outlasts the
  trapper, locked repeat damage, 0 to Ghosts, miss / paralysis / confusion end the lock); faint skips the rest
  of the turn; Counter from the battle's last damage; Explosion spares a Substitute breaker; recharge order
  (freeze / sleep / trap / flinch first), flinch and Wrap cancel a recharge, sleep moves always hit and
  override the status of a recharging Pokemon, no recharge after breaking a Substitute; asleep / frozen
  Pokemon queue the side's last selected move (priority, use on waking / thawing, 'cannotmove' after a trap).

Interface fixes:
- Dictionary (Pokemon tab): the list and detail panes now fill the dialog and scroll independently (the list
  was capped at 70% of the window, leaving an empty band and a second scrollbar); the list keeps its scroll
  position when you pick an entry.
- Battle log: overlapping refreshes could append the same lines twice (e.g. "sent out ..." after Team Preview).
- Opponent analysis: the move list is labelled as the moveset it probably carries (not its next move), moves
  your active Pokemon is immune to are marked "no effect on you", and an exact Speed match reads "speed tie".

Heuristics and interface (follow-up):
- The bots' damage estimate (`heuristics/score.py`) follows the rules' damage formula: Showdown's gen 1 / gen 2
  getDamage and stat arithmetic under the gen 1 / gen 2 calculation rules (it matches the engine's non-random
  damage exactly when the stats are known), and accuracy is rolled out of 256 under the gen 1 / gen 2 accuracy rules.
- New "Models" page (top bar, lobby and team builder): what each helper does and how to read it.
- Team builder: "Random team" button (whole legal team for the room's rules, team size included); "Opponent bot"
  picker for bot rooms (Random / Max Damage / Greedy / Trained-soon, changeable until Ready; API
  `POST /api/room/<code>/bot`); the team-selector box is labelled "Fill my team".
- Random / common sets never exceed the 510 EV cap (gen 1-2 usage spreads are replaced by a legal spread under
  the IV/EV formula, as the server already did); the stat preview uses +63 for maxed stat experience.
- Human predictor panel shows the temperature and blunder rate it used.

Team builder / battle screen (follow-up 2):
- Saved teams are compacted when loaded (no empty slot before a filled one) and the builder shows only the rules'
  team size (a filled slot beyond it stays visible so it can be removed).
- Opponent analyzer: moves known from an open team sheet are labelled "public", moves actually used "seen"
  (observations carry a new `usedMoves` list); visibility badges for abilities / items only appear when those
  mechanics exist.
- Opponent analyzer, human predictor and verifier start switched off in every new battle room.

Tuned constants (from the joint `tune_heuristics.py` run on the parity-fixed engine; record in `tune_latest.json`):
predictor `T_AT_1000` 6.6 -> 7.92 and `P_BLUNDER_1000` 0.384 -> 0.4608; Greedy `W_TAKEN` 134.4 -> 161.3 and
`W_SWITCH` 18.0 -> 14.4; metagame `W_ITEMS_OFF` 0.30 -> 0.36. Verifier, analyzer and selector constants unchanged.

Team builder (follow-up 3):
- The top bar's selector is now the opponent bot (Random / Max Damage / Greedy / Trained-soon) for bot rooms; the
  separate opponent row is gone. Your own team is filled with "Random team" or "Suggested team" (heuristic).
- Teams carried over from other rules are brought within the EV caps when the builder opens (a gen 1-2 spread
  of 252 everywhere becomes a legal 252/252/4 spread under the IV/EV formula); EV entry is capped at 255 per stat
  and at 510 in total.
- The opponent analyzer's "likely spread" and the bots' stat estimates use a legal spread when the pool's usage
  spread exceeds the 510 cap.
- Dictionary / Rule book / Models buttons appear only in the top-right header (removed the duplicates in the lobby
  and team builder rows); recoil is logged once ("lost N HP from recoil").
