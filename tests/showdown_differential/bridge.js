#!/usr/bin/env node
// JSON-lines bridge to Pokemon Showdown's simulator for the differential harness (run.py).
// Usage: node bridge.js <path to a built pokemon-showdown checkout>
// Every random draw is replaced by one fixed 32-bit value per battle ("quantile" mode), so both
// simulators make the same semantic draw (crit / miss / proc / roll) regardless of call counts.
'use strict';
const path = require('path');
const readline = require('readline');
const root = path.resolve(process.argv[2] || path.join(__dirname, 'pokemon-showdown'));
const { Battle } = require(path.join(root, 'dist/sim/battle'));
const { TeamValidator } = require(path.join(root, 'dist/sim/team-validator'));
const { Dex } = require(path.join(root, 'dist/sim/dex'));

const { Pokemon } = require(path.join(root, 'dist/sim/pokemon'));

let battle = null;

function fixedRNG(R) {
	return { next: () => R, getSeed: () => 'fixed', setSeed() {} };
}

// ---------------------------------------------------------------- "labeled" mode
// Every draw gets the 32-bit value hash(seed, turn, purpose): draws for different purposes (accuracy, crit, damage
// roll, sleep turns, ...) are independent, and the value does not depend on how many draws came before, so the two
// simulators stay aligned even where one makes extra rolls (Showdown's per-turn Quick Claw roll, say).
// run.py's ENGINE_LABELS is the engine side of the same purpose names.
const LABEL_COUNTS = {};
const ADDING = [];          // ids of the volatiles being added (their durationCallback draws)
let CUR = null;             // the Battle-level call being served: {method, args}
let LABEL_SEED = 0;

function hash32(str) {      // FNV-1a, then murmur3's fmix32 (run.py hash32 is the same)
	let h = 0x811c9dc5;
	for (let i = 0; i < str.length; i++) {
		h ^= str.charCodeAt(i);
		h = Math.imul(h, 0x01000193) >>> 0;
	}
	h ^= h >>> 16; h = Math.imul(h, 0x85ebca6b) >>> 0;
	h ^= h >>> 13; h = Math.imul(h, 0xc2b2ae35) >>> 0;
	h ^= h >>> 16;
	return h >>> 0;
}

const toId = s => String(s).toLowerCase().replace(/[^a-z0-9]/g, '');
const CORE = {
	speedSort: () => 'speed_tie',
	insertChoice: () => 'speed_tie',                          // a new action placed at random among equal-priority ones
	randomizer: () => 'damage_roll',
	selfDrops: () => 'self_roll',
	getRandomSwitchable: () => 'phaze',
	endTurn: () => 'quickclaw',
	Pokemon: () => 'gender',                                  // new Pokemon(): unspecified gender
	durationCallback: () => `${ADDING[ADDING.length - 1] || '?'}:duration`,
	getDamage: (m, a) => (m === 'random' && a.length === 2 ? 'damage_roll' : 'crit'),
	hitStepAccuracy: () => 'accuracy',
	tryMoveHit: (m, a) => (m === 'randomChance' ? 'accuracy' : 'multihit'),
	hitStepMoveHitLoop: (m, a) => (m === 'randomChance' ? 'accuracy' : m === 'random' && a[0] === 100 ? 'secondary' : 'multihit'),
	secondaries: () => 'secondary',
	moveHit: (m, a) => (m === 'random' && a[0] === 100 && a.length === 1 ? 'self_roll' : 'secondary'),
	damageCallback: () => `damageCallback:${battle.activeMove ? battle.activeMove.id : ''}`,
};

function sdLabel() {
	const names = new Error().stack.split('\n').slice(1)
		.map(l => { const m = /^\s*at (?:new )?([^\s(]+)/.exec(l); return m ? m[1].split('.').pop() : ''; });
	const m = CUR ? CUR.method : 'random', a = CUR ? CUR.args : [];
	for (const n of names) {
		if (CORE[n]) return CORE[n](m, a);
		if (/^on[A-Z]/.test(n)) {
			const eff = battle.effect ? battle.effect.id : '', ev = battle.event ? battle.event.id : '';
			// a handler's pick (Effect Spore's status, Sleep Talk's move) is independent of its proc roll
			return `fx:${eff}:${ev}` + (m === 'sample' ? ':sample' : '');
		}
	}
	return 'unknown:' + names.slice(3, 9).join('<');
}

const LABEL_EXAMPLES = {};  // label -> one call stack and the active move (for checking the label map)
function labeledRNG() {
	return {
		next() {
			const label = sdLabel();
			LABEL_COUNTS[label] = (LABEL_COUNTS[label] || 0) + 1;
			if (!LABEL_EXAMPLES[label]) {
				LABEL_EXAMPLES[label] = {
					stack: new Error().stack.split('\n').slice(2, 12).map(l => l.trim().replace(/\(.*\/dist\//, '(')),
					move: battle && battle.activeMove ? battle.activeMove.id : '', turn: battle ? battle.turn : 0,
				};
			}
			return hash32(`${LABEL_SEED}:${battle ? battle.turn : 0}:${label}`);
		},
		getSeed: () => 'labeled', setSeed() {},
	};
}

let wrapped = false;
function wrapForLabels() {
	if (wrapped) return;
	wrapped = true;
	for (const name of ['random', 'randomChance', 'sample']) {
		const orig = Battle.prototype[name];
		Battle.prototype[name] = function (...args) {
			const prev = CUR;
			CUR = { method: name, args };
			try { return orig.apply(this, args); } finally { CUR = prev; }
		};
	}
	const add = Pokemon.prototype.addVolatile;
	Pokemon.prototype.addVolatile = function (status, ...rest) {
		ADDING.push(toId(typeof status === 'string' ? status : status.id));
		try { return add.call(this, status, ...rest); } finally { ADDING.pop(); }
	};
}

function makeRNG(msg) {
	if (msg.mode === 'labeled') {
		wrapForLabels();
		LABEL_SEED = msg.labelSeed;
		return labeledRNG();
	}
	return fixedRNG(msg.R);
}

// --strict: the timer / counter fields of effect states (statuses, volatiles, side and slot conditions).
// run.py picks the same fields from the engine; objects (moves, effects) are reduced to their id.
const STRICT_KEYS = ['duration', 'time', 'stage', 'counter', 'hp', 'move', 'layers', 'skippedTime', 'sourceEffect'];
function pick(st) {
	const out = {};
	if (!st) return out;
	for (const k of STRICT_KEYS) {
		let v = st[k];
		if (v === undefined || v === null) continue;
		if (typeof v === 'object') v = v.id || '';
		out[k] = v;
	}
	if (st.source && st.source.isActive !== undefined) out.sourceActive = !!(st.source.isActive && st.source.hp > 0);
	return out;
}
function pickAll(conds) {
	const out = {};
	for (const [k, v] of Object.entries(conds || {})) out[k] = pick(v);
	return out;
}

function monState(p) {
	return {
		idx: p.__idx,
		hp: p.hp, maxhp: p.maxhp,
		status: p.fainted || p.hp <= 0 ? 'fnt' : (p.status || ''),
		boosts: { ...p.boosts },
		ability: p.ability === 'noability' ? '' : p.ability, item: p.item || '',
		pp: p.moveSlots.map(m => m.pp),
		sub: p.volatiles['substitute'] ? p.volatiles['substitute'].hp : null,
		stats: { ...p.storedStats },
		volatiles: Object.keys(p.volatiles).sort(),
		trapped: !!p.trapped,
		vstate: pickAll(p.volatiles),
		sstate: p.status ? pick(p.statusState) : {},
		lastMove: p.lastMove ? p.lastMove.id : '',
		lastMoveEncore: p.lastMoveEncore ? p.lastMoveEncore.id : '',
		modStats: p.modifiedStats ? { ...p.modifiedStats } : null,
	};
}

function legal(side) {
	const req = side.activeRequest;
	if (!req || req.wait) return { kind: 'wait' };
	const bench = side.pokemon.filter(p => !p.fainted && !p.isActive).map(p => p.__idx).sort((a, b) => a - b);
	if (req.forceSwitch) return { kind: 'switch', switches: bench };
	if (req.teamPreview) return { kind: 'preview' };
	const act = side.active[0];
	let moves = req.active[0].moves.filter(m => !m.disabled).map(m => m.id);
	// gen 1 hides a partial-trapping lock in late turns ("maybeLocked"): the request lists every move but the lock
	// still decides; compare the semantic choice instead
	const ptl = act.volatiles['partialtrappinglock'];
	if (battle.gen === 1 && ptl && moves.length > 1) moves = [ptl.move];
	const trapped = !!act.trapped || !!req.active[0].trapped;
	return { kind: 'move', moves, switches: trapped ? [] : bench };
}

function state() {
	const b = battle;
	return {
		ended: b.ended, winner: b.winner || '', turn: b.turn,
		weather: b.field.weather || '', weatherDuration: b.field.weatherState.duration || 0,
		sides: b.sides.map(s => ({
			active: s.active[0] ? s.active[0].__idx : null,
			spikes: s.sideConditions['spikes'] ? s.sideConditions['spikes'].layers : 0,
			reflect: !!s.sideConditions['reflect'], lightscreen: !!s.sideConditions['lightscreen'],
			wish: !!(s.slotConditions[0] && s.slotConditions[0]['wish']),
			conds: pickAll(s.sideConditions),
			slot: pickAll(s.slotConditions[0]),
			mons: s.pokemon.slice().sort((a, c) => a.__idx - c.__idx).map(monState),
			legal: b.ended ? { kind: 'end' } : legal(s),
		})),
	};
}

function toChoice(side, choice) {
	// choice: {kind: 'move', id} | {kind: 'switch', idx}
	if (choice.kind === 'switch') {
		const pos = side.pokemon.findIndex(p => p.__idx === choice.idx);
		return `switch ${pos + 1}`;
	}
	const moves = side.activeRequest.active[0].moves;
	let k = moves.findIndex(m => m.id === choice.id);
	if (k < 0 && moves.length === 1 && moves[0].id === 'fight') k = 0;
	if (k < 0) throw new Error(`move ${choice.id} not in request ${JSON.stringify(moves.map(m => m.id))}`);
	return `move ${k + 1}`;
}

function handle(msg) {
	switch (msg.cmd) {
	case 'hpivs': {
		const out = {};
		for (const t of Dex.forGen(msg.gen || 3).types.all()) {
			if (msg.gen === 2 ? t.HPdvs : t.HPivs) out[t.id] = msg.gen === 2 ? t.HPdvs : t.HPivs;
		}
		return out;
	}
	case 'validate': {
		const v = TeamValidator.get(msg.format || 'gen3ou');
		return { p1: v.validateTeam(msg.p1), p2: v.validateTeam(msg.p2) };
	}
	case 'start': {
		battle = new Battle({ formatid: msg.format || 'gen3ou', seed: [1, 2, 3, 4] });
		battle.prng.rng = makeRNG(msg);
		battle.setPlayer('p1', { name: 'P1', team: msg.p1 });
		battle.setPlayer('p2', { name: 'P2', team: msg.p2 });
		for (const s of battle.sides) s.pokemon.forEach((p, i) => { p.__idx = i; });
		battle.prng.rng = makeRNG(msg);
		const st = state();
		st.log = battle.log.slice();
		st.logLen = battle.log.length;
		return st;
	}
	case 'choose': {
		const errors = {};
		for (const [sid, c] of Object.entries(msg.choices)) {
			const side = battle[sid];
			const text = toChoice(side, c);
			const ok = battle.choose(sid, text);
			if (!ok) errors[sid] = side.choice.error || 'rejected';
		}
		const st = state();
		st.errors = errors;
		st.log = battle.log.slice(msg.logFrom || 0);
		st.logLen = battle.log.length;
		return st;
	}
	case 'log':
		return battle.log;
	case 'mc': {
		// native-RNG Monte Carlo (mc.py): play the scenario n times with Showdown's own PRNG (fresh random seeds),
		// every side choosing its default action, and count the outcomes after `turns` turns
		const { PRNG } = require(path.join(root, 'dist/sim/prng'));
		const counts = {};
		for (let i = 0; i < msg.n; i++) {
			const b = new Battle({ formatid: msg.format, seed: PRNG.generateSeed() });
			b.setPlayer('p1', { name: 'P1', team: msg.p1 });
			b.setPlayer('p2', { name: 'P2', team: msg.p2 });
			for (let t = 0; t < msg.turns && !b.ended; t++) {
				for (const s of b.sides) {
					if (s.activeRequest && !s.activeRequest.wait) b.choose(s.id, 'default');
				}
			}
			const key = JSON.stringify(b.sides.map(s => {
				const p = s.pokemon[0];
				return [p.hp, p.fainted ? 'fnt' : (p.status || ''), p.boosts.atk, p.moveSlots[0].pp];
			}).concat([b.winner || '']));
			counts[key] = (counts[key] || 0) + 1;
		}
		return counts;
	}
	case 'dex': {
		// Showdown's per-generation data for the given ids (data_diff.py compares it with the engine's data)
		const d = Dex.forGen(msg.gen);
		const out = { species: {}, moves: {}, items: {}, abilities: {}, types: {} };
		for (const id of msg.species || []) {
			const s = d.species.get(id);
			out.species[id] = !s.exists ? null : {
				types: s.types, baseStats: s.baseStats, abilities: [s.abilities[0], s.abilities[1]].filter(Boolean).map(toId),
				weightkg: s.weightkg, genderRatio: s.gender ? null : s.genderRatio, gender: s.gender || '',
			};
		}
		for (const id of msg.moves || []) {
			const m = d.moves.get(id);
			out.moves[id] = !m.exists ? null : {
				type: m.type, category: m.category, basePower: m.basePower, accuracy: m.accuracy, pp: m.pp,
				priority: m.priority, target: m.target, flags: Object.keys(m.flags).sort(),
				secondaries: m.secondaries || null, boosts: m.boosts || null, status: m.status || null,
				volatileStatus: m.volatileStatus || null, self: m.self || null, drain: m.drain || null,
				recoil: m.recoil || null, multihit: m.multihit || null, critRatio: m.critRatio || 1, heal: m.heal || null,
				selfSwitch: m.selfSwitch || null, forceSwitch: !!m.forceSwitch, selfdestruct: m.selfdestruct || null,
				ohko: !!m.ohko, damage: m.damage || null, sleepUsable: !!m.sleepUsable, stallingMove: !!m.stallingMove,
				weather: m.weather || null, sideCondition: m.sideCondition || null,
			};
		}
		for (const id of msg.items || []) {
			const it = d.items.get(id);
			out.items[id] = !it.exists ? null : { isChoice: !!it.isChoice, isBerry: !!it.isBerry, gen: it.gen };
		}
		for (const id of msg.abilities || []) out.abilities[id] = d.abilities.get(id).exists;
		for (const t of d.types.all()) if (t.isNonstandard !== 'Future') out.types[t.name] = t.damageTaken;
		return out;
	}
	case 'labels':
		return LABEL_COUNTS;
	case 'label_examples':
		return LABEL_EXAMPLES;
	case 'eval':
		return eval(msg.code);
	default:
		throw new Error('unknown cmd ' + msg.cmd);
	}
}

const rl = readline.createInterface({ input: process.stdin });
rl.on('line', line => {
	let out;
	try {
		out = { ok: true, data: handle(JSON.parse(line)) };
	} catch (e) {
		out = { ok: false, error: String(e && e.stack || e) };
	}
	process.stdout.write(JSON.stringify(out) + '\n');
});
