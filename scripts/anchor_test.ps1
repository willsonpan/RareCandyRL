# Does anchoring the policy network to Greedy let it learn from search labels? (model.py greedy_anchor)
#
# The anchor adds Greedy's own ranking to the network's move scores, so it starts as Greedy and has to be pushed off
# it by consistent labels. For each anchor strength: the clone with the anchor switched on and no training, then the
# clone trained on the saved labels with it (the pipeline's net_1 recipe plus the anchor). All on the same 500 games as
# net_0_alone.json (the clone, 43.4%) and net_1_alone.json (trained without the anchor, 44.2%).
#
# Measured: untrained 43.2% at every strength (the clone already plays a top-scored Greedy move at every decision, so
# there is nothing to anchor); trained 44.2% / 45.2% / 46.0% at 1 / 2 / 4, held-out agreement with the search ~57%.
# The reference that matters: Greedy itself scores 45.4% +- 4.4% against Greedy on these same 500 games (seed 0) -
# they favour the opponent's side - so every network here plays at Greedy's level, the clone included.
# 20 epochs at lr 3e-4 (anchor 0 / 2): held-out accuracy peaks at 55.8% / 57.5% and ends at 52.6% / 51.3% while training
# accuracy reaches 70% / 67% - overfitting - and the networks play 42.4% / 41.0%.
#
#   .\scripts\anchor_test.ps1                                   # ~10 min (training is ~1-2 min each on the GPU)
#   .\scripts\anchor_test.ps1 -Anchors 2 -Games 1000 -Seed 20000 -Tag fresh   # confirm one anchor on fresh games
#   .\scripts\anchor_test.ps1 -Anchors 0,2 -Epochs 20 -Lr 3e-4 -SkipUntrained  # longer training (0 = no anchor)
# From another shell use -Command, not -File (-File passes "0,2" as one string, not a list):
#   powershell -ExecutionPolicy Bypass -Command "& .\scripts\anchor_test.ps1 -Anchors 0,2 -Epochs 20 -Lr 3e-4"

param(
    [string]$Run = "runs/phase1_quick",
    [string]$Clone = "checkpoints/bc_gen3ou.pt",
    [double[]]$Anchors = @(1, 2, 4),
    [int]$Epochs = 4,
    [double]$Lr = 1e-4,
    [int]$Games = 500,
    [int]$Seed = 0,
    [string]$Tag = "",
    [switch]$SkipUntrained                            # only the trained networks
)

$ErrorActionPreference = "Stop"
$env:KMP_DUPLICATE_LIB_OK = "TRUE"
$labels = Join-Path $Run "data/search/it1"
$ck = Join-Path $Run "checkpoints"
$res = Join-Path $Run "results"
$suffix = if ($Tag) { "_$Tag" } else { "" }
$inv = [System.Globalization.CultureInfo]::InvariantCulture
$recipe = if ($Epochs -ne 4 -or $Lr -ne 1e-4) { "_e$($Epochs)_lr$($Lr.ToString('0.######', $inv))" } else { "" }

foreach ($a in $Anchors) {
    $name = "anchor$a"
    $untrained = Join-Path $ck "clone_$name.pt"
    $trained = Join-Path $ck "net_1_$name$recipe.pt"
    if (-not $SkipUntrained -and -not (Test-Path $untrained)) {
        python -m battle_bot.train_bc --data $labels --init $Clone --greedy-anchor $a --epochs 0 --out $untrained
    }
    if (-not (Test-Path $trained)) {
        python -m battle_bot.train_bc --data $labels --init $Clone --action-head --greedy-anchor $a --epochs $Epochs `
            --batch-size 512 --lr $Lr.ToString($inv) --num-workers 4 --out $trained --seed 1
    }
    # the leading comma keeps each (name, path) pair whole: @(@(a, b)) would flatten into the two strings
    $arms = @(, @("net_1_$name$recipe", $trained))
    if (-not $SkipUntrained) { $arms = @(, @("clone_$name", $untrained)) + $arms }
    foreach ($arm in $arms) {
        python -m battle_bot.compare --checkpoint $arm[1] --opponents greedy -n $Games --seed $Seed `
            --json (Join-Path $res "$($arm[0])_alone$suffix.json")
    }
}
