<#
.SYNOPSIS
  Start, or resume, the local CPU-light benchmark lane as a detached background process.

.DESCRIPTION
  Follows the shared-machine rules: 2 threads per worker, below-normal priority, GPU hidden,
  45-minute cap per run, one run at a time (a second start is refused while one is alive), and
  no deep methods. The process is created through WMI, so it is not tied to this console and
  survives logging out of the terminal that started it. Finished rows are skipped, so running
  this again resumes.

  Progress:  benchmarks\compete\.venv\Scripts\python.exe benchmarks\compete\run.py status --origin local
  Report:    benchmarks\compete\.venv\Scripts\python.exe benchmarks\compete\run.py report
  Stop:      Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
               Where-Object CommandLine -like '*compete*run.py run*--origin local*' |
               ForEach-Object { Stop-Process -Id $_.ProcessId }   (workers stop with it at the next check)

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File benchmarks\compete\local-run.ps1
  powershell -ExecutionPolicy Bypass -File benchmarks\compete\local-run.ps1 -Seeds 0 -Datasets adult
#>
[CmdletBinding()]
param(
  [int[]]$Seeds = @(0, 1, 2),
  [string[]]$Datasets = @('all'),
  [string[]]$Methods = @('light'),
  # ARF is single-threaded and slow at full size: run it after everything else
  [string[]]$Defer = @('arf'),
  [switch]$RetryErrors
)
$ErrorActionPreference = 'Stop'
$compete = $PSScriptRoot
$py = Join-Path $compete '.venv\Scripts\python.exe'
$runPy = Join-Path $compete 'run.py'
if (-not (Test-Path $py)) { throw "compete venv missing: cd $compete; uv sync" }
$logDir = Join-Path $compete 'logs\local'
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$out = Join-Path $logDir 'orchestrator.out'

$running = Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
  Where-Object { $_.CommandLine -like '*compete*run.py*run *--origin local*' }
if ($running) { Write-Host "already running (pid $($running.ProcessId -join ', ')); nothing started"; exit 0 }

$argList = @('run', '--origin', 'local', '--lane', 'cpu', '--methods') + $Methods +
  @('--datasets') + $Datasets + @('--seeds') + ($Seeds | ForEach-Object { "$_" }) +
  @('--threads', '2', '--priority', 'below_normal', '--timeout-min', '45', '--no-gpu')
if ($Defer) { $argList += @('--defer') + $Defer }
if ($RetryErrors) { $argList += '--retry-errors' }
# -E ignores PYTHONPATH/PYTHONHOME from the user environment; the harness sets every thread
# cap and CUDA_VISIBLE_DEVICES="" itself before importing numerical libraries.
$pyCmd = "`"$py`" -E -X utf8 `"$runPy`" " + ($argList -join ' ')
$cmdLine = "cmd.exe /d /c `"$pyCmd >> `"$out`" 2>&1`""
$startup = New-CimInstance -ClassName Win32_ProcessStartup -ClientOnly -Property @{
  ShowWindow = [uint16]0; PriorityClass = [uint32]16384 }   # SW_HIDE, BELOW_NORMAL_PRIORITY_CLASS
$res = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{
  CommandLine = $cmdLine; CurrentDirectory = $compete; ProcessStartupInformation = $startup }
if ($res.ReturnValue -ne 0) { throw "Win32_Process.Create failed with code $($res.ReturnValue)" }
Write-Host "started the local lane (cmd pid $($res.ProcessId)); log: $logDir\lane-cpu.log"
Write-Host "progress: `"$py`" `"$runPy`" status --origin local"
