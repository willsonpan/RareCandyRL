# Phase 1 follow-up: the gate said the learned judge is no better than the HP rule, and judge_influence.py showed the
# judge is not locked out (it reaches 85.6% of real choices and changes 23.3% of them). So the question became which
# search setting the win rate is actually sensitive to. Every arm plays the same 400 gate games (seed 5000000) as
# runs/<run>/results/gate_best.json (judge, stock settings) and gate_hp.json (HP rule), so battle_bot.compare_sweep
# lines them all up game by game and the team-matchup luck cancels.
#
#   .\scripts\sweep_judge.ps1 -Set bar        # the bar for leaving Greedy, and the turn cap     (~35 min)
#   .\scripts\sweep_judge.ps1 -Set budget     # a thinner gap, no skipping, more rollouts/depth  (~85 min)
#   .\scripts\sweep_judge.ps1 -Set combo      # the two settings that gained, together and alone (~50 min)
#   python -m battle_bot.compare_sweep --dir runs/phase1_quick/results --baseline gate_hp
#
# What the three sets found (400 games each, +-5% paired):
#   * bar: raising the bar is clearly WORSE (z=1 -7.1%, z=1.5 -5.6%, z=2 -9.0%), and lowering min_gap to 0.01 / 0 is
#     also worse (-2.9% / -4.2%), so min_gap 0.03 is already near its optimum. The search's edge over Greedy comes from
#     deviating often: filter the noisy deviations and the policy walks back toward Greedy, the 50% opponent.
#   * the turn cap is a dead end: giving the search the stalled endgame past turn 100 (23% of all decisions) is +0.2%.
#   * depth 4 at 4 rollouts is worse (-3.8%): a longer playout per rollout adds more variance than it adds foresight.
#   * 8 rollouts + skip_gap 0 (the "sharp" preset) was the best arm here, +5.6% +- 4.8%, and the judge at that budget
#     the worst non-bar arm, -5.1% +- 4.8% vs the HP rule. Neither replicated on 400 fresh games (seed 7000000):
#     sharp +1.8% +- 5.2%, judge vs HP rule +3.0% +- 4.9%. Picking the extremes of ~15 arms on the same 400 games
#     overstates them (winner's curse). Pooled: sharp ~+3-4%, judge vs HP rule ~-1%, i.e. no difference at any budget.
#   * lesson: a setting chosen on these seeds has to be confirmed on fresh ones before it is believed.

param(
    [ValidateSet("bar", "budget", "combo", "headroom", "width", "checks", "reveal", "reveal_parts")] [string]$Set = "bar",
    [string]$Run = "runs/phase1_quick",
    [string]$Preset = "fast",
    [int]$Games = 400,
    [int]$Workers = [Environment]::ProcessorCount,
    [int]$Seed = 5000000,
    [switch]$Force                                    # re-run arms whose result file already exists
)

$ErrorActionPreference = "Stop"
$env:KMP_DUPLICATE_LIB_OK = "TRUE"
$value = Join-Path $Run "checkpoints/value_it0.npz"
$out = Join-Path $Run "results"
$logs = Join-Path $Run "logs"
$judge = @("--value", $value)

# Every hp_* arm is the control for the judge arm above it: a setting that helps both is a search fix, not a judge win.
$sets = @{
    bar = [ordered]@{
        "sweep_judge_z1"  = $judge + @("--min-z", "1.0")
        "sweep_judge_z15" = $judge + @("--min-z", "1.5")
        "sweep_judge_z2"  = $judge + @("--min-z", "2.0")
        "sweep_hp_z15"    = @("--min-z", "1.5")
        "sweep_judge_cap" = $judge + @("--max-turn", "300")
    }
    budget = [ordered]@{
        "sweep_judge_gap01"  = $judge + @("--min-gap", "0.01")
        "sweep_judge_gap0"   = $judge + @("--min-gap", "0.0")
        "sweep_judge_noskip" = $judge + @("--skip-gap", "0")
        "sweep_hp_gap0"      = @("--min-gap", "0.0")
        "sweep_judge_r8"     = $judge + @("--rollouts", "8")
        "sweep_hp_r8"        = @("--rollouts", "8")
        "sweep_judge_d4"     = $judge + @("--depth", "4")
    }
    combo = [ordered]@{
        "sweep_hp_noskip"       = @("--skip-gap", "0")
        "sweep_judge_noskip_r8" = $judge + @("--skip-gap", "0", "--rollouts", "8")
        "sweep_hp_noskip_r8"    = @("--skip-gap", "0", "--rollouts", "8")
    }
    # Ceilings, not candidates: each arm is cheating in one specific way, so its gain over the plain search bounds what
    # a learned model for that slot could ever buy. privileged searches the real battle (perfect information about the
    # opponent's team and next move) = the ceiling on a belief / opponent model inside determinize.py. cand5 / candall
    # widen the candidate set beyond Greedy's top 3 = the ceiling on a learned candidate proposer. All with the HP rule.
    #   .\scripts\sweep_judge.ps1 -Set headroom -Preset sharp -Seed 7000000
    # pairs against runs/<run>/results/confirm_hp_sharp.json (the same 400 games, HP rule, sharp, Greedy's top 3).
    headroom = [ordered]@{
        "headroom_privileged" = @("--privileged")
        "headroom_cand5"      = @("--candidates", "5")
        "headroom_candall"    = @("--candidates", "0")
    }
    # headroom found Greedy's top 5 instead of top 3 worth +11.9% +- 5.2%; this confirms it on fresh seeds and looks for
    # the best width, every arm on the same seeds (names carry the seed, so a second seed span is a separate set).
    #   .\scripts\sweep_judge.ps1 -Set width -Preset sharp -Seed 7500000
    #   python -m battle_bot.compare_sweep --dir runs/phase1_quick/results --baseline width_s7500000_top3 --only ...
    # Measured on seed 7500000 (400 games each, paired against top3): a clean ladder, +3.5% / +5.0% / +7.2% for
    # top 4 / 5 / 6, costing 7.4 / 8.5 / 10.5 / 11.4 min. Monotone over four widths is much better evidence than any
    # single arm. top8 / all extend the ladder to find where it flattens.
    width = [ordered]@{
        "width_s${Seed}_top3" = @("--candidates", "3")
        "width_s${Seed}_top5" = @("--candidates", "5")
        "width_s${Seed}_top4" = @("--candidates", "4")
        "width_s${Seed}_top6" = @("--candidates", "6")
        "width_s${Seed}_top8" = @("--candidates", "8")
        "width_s${Seed}_all"  = @("--candidates", "0")
    }
    # After Phase 1 (with -Preset sharp): the search under random rules (rulesets.py: bag items off), guessing the
    # opponent's bench from teammates, and a network trained on search labels joining in as a proposer. The fixed-rules
    # arms pair with width_s${Seed}_top6 (the same search, same games); the random-rules ones with rr_s${Seed}_sharp.
    #   .\scripts\sweep_judge.ps1 -Set checks -Preset sharp -Seed 7500000
    # Measured (seed 7500000, 400 games each): random rules 67.8% +- 4.6% (68.5% with bag items on, so no change);
    # teammate guessing -0.9% +- 2.8% under random rules and -0.6% +- 4.6% on gen 3 OU, i.e. nothing; search_it1 as a
    # proposer +0.0% +- 0.0%, all 400 games identical - its move was inside Greedy's top 6 at all 242 decisions checked
    # (and matched Greedy's first choice 90% of the time), so at width 6 it never changed the candidate list.
    # Where is the +14% of perfect information? (DIAGNOSTIC arms that cheat; -Preset sharp -Seed 7500000.) Pair each
    # with width_s${Seed}_top6, the same search guessing everything on the same games.
    reveal = [ordered]@{
        "reveal_s${Seed}_all"   = @("--privileged")
        "reveal_s${Seed}_seen"  = @("--reveal", "seen")
        "reveal_s${Seed}_bench" = @("--reveal", "bench")
    }
    # Measured: all +10.5%, seen +9.9%, bench +4.2% (not clear). Which part of the seen Pokemon's sets is it?
    # Measured: moves +4.0% +- 4.7%, item and ability -2.0% +- 3.0%, stats and HP +3.5% +- 4.7% - shared by moves and stats.
    reveal_parts = [ordered]@{
        "reveal_s${Seed}_moves" = @("--reveal", "seen_moves")
        "reveal_s${Seed}_item"  = @("--reveal", "seen_item")
        "reveal_s${Seed}_stats" = @("--reveal", "seen_stats")
    }
    checks = [ordered]@{
        "rr_s${Seed}_sharp"              = @("--random-rules-share", "1.0")
        "rr_s${Seed}_teammates"          = @("--random-rules-share", "1.0", "--belief", "teammates")
        "s${Seed}_teammates"             = @("--belief", "teammates")
        "s${Seed}_proposer_search_it1"   = @("--policy-checkpoint", "checkpoints/search_it1.pt", "--policy-role", "proposer")
    }
}

$arms = $sets[$Set]
New-Item -ItemType Directory -Force -Path $out, $logs | Out-Null
foreach ($name in $arms.Keys) {
    if ((Test-Path (Join-Path $out "$name.json")) -and -not $Force) {
        Write-Host "=== $name === (done, skipped; -Force re-runs it)" -ForegroundColor DarkGray
        continue
    }
    Write-Host "=== $name ===" -ForegroundColor Cyan
    python -m battle_bot.search_eval --search-preset $Preset --games $Games --workers $Workers --seed $Seed `
        @($arms[$name]) --json (Join-Path $out "$name.json") 2>&1 |
        Tee-Object -FilePath (Join-Path $logs "sweep_judge_$Set.log") -Append | Select-String "result:"
}
