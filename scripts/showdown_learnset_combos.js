#!/usr/bin/env node
// Move combinations that Showdown's team validator rejects for learnset reasons (egg-move chains, event-only moves,
// "incompatible" pairs). Input (JSON): {"format": "gen3ou", "species": {"<id>": {"moves": [...], "ability": "..."}}}
// Output on stdout: {"<id>": [[move, ...], ...]} with minimal illegal combinations only.
//
// Coverage: every single move and every pair of the species' learnset pool is checked. Larger sets are checked when they
// hold at least two moves that are not learnable by level, TM or tutor (egg, event or pre-evolution-only moves): a
// clash needs two or more such moves (checked empirically with tests/showdown_differential and
// scripts/check_team_legality.py). Sketch users (Smeargle) are checked move by move over the whole dex.
// scripts/build_learnset_combos.py runs this; see the README.
//
//     node scripts/showdown_learnset_combos.js <pokemon-showdown checkout> <candidates.json> [--show-messages]
'use strict';
const fs = require('fs');
const path = require('path');

const root = path.resolve(process.argv[2]);
const input = JSON.parse(fs.readFileSync(process.argv[3], 'utf8'));
const showMessages = process.argv.includes('--show-messages');
const { TeamValidator } = require(path.join(root, 'dist/sim/team-validator'));
const { Dex } = require(path.join(root, 'dist/sim/dex'));

const validator = TeamValidator.get(input.format);
const dex = Dex.forFormat(input.format);
const gen = dex.gen;
const LEARNSET = /egg move combination|incompatible|can't learn|can't be sketched|can't be transferred|only obtainable|can only be obtained|from an event/i;
const NOT_LEARNSET = /Hidden Power type/i;   // typed Hidden Power vs default IVs: not a learnset problem

function learnsetProblems(species, ability, moves) {
	const set = {
		name: species, species, ability: ability || '', item: '', moves, nature: '',
		evs: { hp: 0, atk: 0, def: 0, spa: 0, spd: 0, spe: 0 }, level: 100,
	};
	const errors = validator.validateTeam([set]) || [];
	if (showMessages && errors.length) console.error(`${species} [${moves.join(', ')}]: ${errors.join(' | ')}`);
	return errors.filter(e => LEARNSET.test(e) && !NOT_LEARNSET.test(e));
}

// True when the move is a plain learnset move: learnable by level-up, TM or tutor, with no egg or event source in
// this species or any pre-evolution (Showdown checks egg and event sources along the whole chain, so one of those
// makes the move "restricted" even when a pre-evolution also learns it by level).
function normallyLearnable(speciesId, move) {
	let sp = dex.species.get(speciesId);
	let normal = false;
	while (sp && sp.exists) {
		const data = dex.species.getLearnsetData(sp.id);
		const sources = ((data && data.learnset && data.learnset[move]) || []).filter(s => parseInt(s[0], 10) <= gen);
		if (sources.some(s => 'ES'.includes(s[1]))) return false;
		if (sources.some(s => 'LMT'.includes(s[1]))) normal = true;
		sp = sp.prevo ? dex.species.get(sp.prevo) : null;
	}
	return normal;
}

function* combos(items, k, start = 0, acc = []) {
	if (acc.length === k) { yield acc.slice(); return; }
	for (let i = start; i < items.length; i++) {
		acc.push(items[i]);
		yield* combos(items, k, i + 1, acc);
		acc.pop();
	}
}

const out = {};
for (const [sid, info] of Object.entries(input.species)) {
	const pool = [...new Set(info.moves)];
	const bad = [];
	const containsBad = c => bad.some(b => b.every(m => c.includes(m)));
	const flag = c => { if (!containsBad(c) && learnsetProblems(sid, info.ability, c).length) bad.push(c); };
	for (const m of pool) flag([m]);
	const ok = pool.filter(m => !containsBad([m]));
	if (info.sketch) {                       // Sketch users: singletons only ("can't be Sketched"), no learnset sets
		out[sid] = bad.map(b => b.slice().sort());
		if (!out[sid].length) delete out[sid];
		continue;
	}
	for (const c of combos(ok, 2)) flag(c);
	const restricted = ok.filter(m => !normallyLearnable(sid, m));
	const normal = ok.filter(m => normallyLearnable(sid, m));
	for (let k = 3; k <= 4; k++) {
		for (let j = 2; j <= k; j++) {                      // j restricted moves, k - j normal ones
			for (const rc of combos(restricted, j)) {
				for (const nc of combos(normal, k - j)) flag([...rc, ...nc]);
			}
		}
	}
	if (bad.length) out[sid] = bad.map(b => b.slice().sort());
}
process.stdout.write(JSON.stringify(out, null, 1) + '\n');
