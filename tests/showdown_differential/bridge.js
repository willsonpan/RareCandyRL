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

let battle = null;

function fixedRNG(R) {
	return { next: () => R, getSeed: () => 'fixed', setSeed() {} };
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
		battle.prng.rng = fixedRNG(msg.R);
		battle.setPlayer('p1', { name: 'P1', team: msg.p1 });
		battle.setPlayer('p2', { name: 'P2', team: msg.p2 });
		for (const s of battle.sides) s.pokemon.forEach((p, i) => { p.__idx = i; });
		battle.prng.rng = fixedRNG(msg.R);
		return state();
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
