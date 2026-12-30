<#
.SYNOPSIS
  Crash-resilient supervisor for a long training run.

.DESCRIPTION
  This dev box bugchecks under sustained GPU load: WHEA logs a fatal hardware
  error alongside corrected PCI Express AER errors on the NVIDIA link
  (PCI\VEN_10DE&DEV_2DB8), and because VBS is running the machine check surfaces
  as HYPERVISOR_ERROR 0x00020001 rather than the usual 0x124. Two crashes so far,
  identical bugcheck parameters, both within ~3 minutes of a run starting.

  Until that hardware fault is fixed, the only way to get a night of training out
  of the machine is to make progress cheap to resume:

    * polytrain.train_league --auto-resume picks up <out>/latest.pt on restart
    * --save-every bounds what a crash costs to a handful of iterations
    * checkpoints are written atomically, so a crash mid-save cannot tear a file
    * this loop restarts training if the process dies
    * Register-Overnight.ps1 re-launches this loop after a *reboot*

  Exit code 0 from the trainer means the run finished; anything else is treated
  as a crash and retried.

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File scripts\train_overnight.ps1
#>
[CmdletBinding()]
param(
  [string]$Out       = "checkpoints_big",
  # ~19s/iteration in practice at 128x10, games=64, rollout=192 on 11x11
  # (25.5s for a full self-play iteration; opponent iterations collect fewer
  # steps and run faster). 5.5 GB of 8.5 GB peak VRAM. 4000 iterations is about
  # 21 hours, so a run started in the morning is still going the next morning
  # rather than finishing at 9pm and leaving the box idle overnight.
  [int]   $Iters     = 4000,
  [int]   $Channels  = 128,
  [int]   $Blocks    = 10,
  [int]   $Size      = 11,
  [int]   $Games     = 64,
  [int]   $Rollout   = 192,
  [int]   $MaxRetries = 200,
  # Widen the training distribution over the run: board size, seat count and
  # tribes. Empty keeps the old fixed 11x11 Imperius-vs-Bardur behaviour.
  [string]$Curriculum = "",
  # 0 defers to each game's own turn cap, which scales with board size and seat
  # count. Pinning it (the old 100) cuts the large boards off before they can
  # be decided, which on a curriculum silently makes every late game a
  # score draw.
  [int]   $MaxTurns   = 0,
  # Processes stepping the games while the trainer runs the network. 0 is the
  # old single-process loop; -1 is one per core less one. Check what it buys on
  # this machine first: python scripts/bench_rollout.py
  [int]   $Workers    = 0,
  [string]$Log       = "runs_big.log"
)

$ErrorActionPreference = "Continue"
$repo = Split-Path -Parent $PSScriptRoot
Set-Location $repo

$py = Join-Path $repo ".venv\Scripts\python.exe"
if (-not (Test-Path $py)) { throw "venv python not found at $py" }

# Refuse to start if a trainer is already running. The logon task fires on every
# login, including logins that happen while a manually-started supervisor is
# still going -- and two trainers sharing one --out directory would interleave
# writes to latest.pt and destroy the run they exist to protect.
$existing = Get-CimInstance Win32_Process -Filter "Name='python.exe'" -ErrorAction SilentlyContinue |
            Where-Object { $_.CommandLine -like '*polytrain.train_league*' }
if ($existing) {
  $msg = "a trainer is already running (pid $($existing.ProcessId | Select-Object -First 1)); exiting"
  Write-Output $msg
  Add-Content -Path $Log -Value "=== $msg ===" -Encoding utf8
  return
}

# Keep the trainer's own output ASCII-safe; the console here is cp1252.
$env:PYTHONIOENCODING = "utf-8"

# Keep the machine awake for as long as this supervisor lives. A 10-minute idle
# sleep timeout once cost this run 68 minutes mid-training (it 200 -> 201 took
# 4074s). powercfg has been set to never sleep on AC, but that is a global
# setting a Windows update can reset; this is scoped to the run and reverts
# automatically when the supervisor exits, so it cannot leave the laptop
# permanently unable to sleep.
if (-not ("Win.Power" -as [type])) {
  Add-Type -Namespace Win -Name Power -MemberDefinition @'
[DllImport("kernel32.dll", SetLastError = true)]
public static extern uint SetThreadExecutionState(uint esFlags);
'@
}
$ES_CONTINUOUS = [uint32]0x80000000
$ES_SYSTEM_REQUIRED = [uint32]0x00000001
[void][Win.Power]::SetThreadExecutionState($ES_CONTINUOUS -bor $ES_SYSTEM_REQUIRED)

$attempt = 0
while ($attempt -lt $MaxRetries) {
  $attempt++
  $banner = "=== attempt $attempt started $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') ==="
  Write-Output $banner
  Add-Content -Path $Log -Value $banner -Encoding utf8

  $trainArgs = @(
    "-u", "-m", "polytrain.train_league",
    "--out", $Out, "--auto-resume",
    "--size", $Size, "--games", $Games, "--rollout", $Rollout,
    "--channels", $Channels, "--blocks", $Blocks,
    "--iters", $Iters,
    "--league-scripted",
    "--snapshot-every", "10", "--save-every", "5", "--league-save-every", "20",
    "--eval-every", "25", "--eval-pairs", "16",
    "--max-turns", $MaxTurns, "--workers", $Workers
  )
  if ($Curriculum) { $trainArgs += @("--curriculum", $Curriculum) }

  & $py @trainArgs 2>&1 |
      ForEach-Object { Add-Content -Path $Log -Value $_ -Encoding utf8; $_ }

  $code = $LASTEXITCODE
  if ($code -eq 0) {
    $msg = "=== run finished cleanly after $attempt attempt(s) ==="
    Write-Output $msg
    Add-Content -Path $Log -Value $msg -Encoding utf8
    break
  }

  $msg = "=== trainer exited $code at $(Get-Date -Format 'HH:mm:ss'); resuming in 20s ==="
  Write-Output $msg
  Add-Content -Path $Log -Value $msg -Encoding utf8
  Start-Sleep -Seconds 20
}
