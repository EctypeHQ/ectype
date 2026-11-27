<#
.SYNOPSIS
  Pull a remote run's result rows and logs back into this checkout.

.DESCRIPTION
  On the box: tars benchmarks/compete/results/<origin> (one Parquet row per dataset/method/seed),
  the finish marker (if present) and logs/<origin> into /tmp. Locally: copies the tarball with
  scp, extracts it into a fresh staging folder and copies only the expected paths into
  benchmarks/compete/results/<origin>/ and benchmarks/compete/logs/<origin>/. Rows of every
  other origin are never touched. It can run mid-way, and repeatedly.

  -Origin names the pass: remote (first pass, the default) or remote3 (final pass: Ectype's
  methods on the release engine). -IncludeSmoke adds the matching smoke origin (smoke, smoke3).
  For an origin other than remote the script ends with the job statuses read from the
  collected rows (run.py progress), when a python with the harness's libraries is found.

  Requires the OpenSSH client (ssh, scp) that ships with Windows.

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File benchmarks\compete\remote\collect.ps1 -HostName 1.2.3.4 -Port 41234 -Origin remote3
#>
[CmdletBinding()]
param(
  [Parameter(Mandatory = $true)][string]$HostName,
  [int]$Port = 22,
  [string]$User = 'root',
  [string]$RemoteDir = '/workspace/ectype',
  [string]$IdentityFile = '',
  [ValidatePattern('^remote[0-9]?$')][string]$Origin = 'remote',
  [string]$PythonExe = '',
  [switch]$IncludeSmoke,
  [switch]$IncludeSynthetic
)
$ErrorActionPreference = 'Stop'
$compete = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$sshArgs = @('-p', "$Port", '-o', 'StrictHostKeyChecking=accept-new')
$scpArgs = @('-P', "$Port", '-o', 'StrictHostKeyChecking=accept-new')
if ($IdentityFile) { $sshArgs += @('-i', $IdentityFile); $scpArgs += @('-i', $IdentityFile) }
$target = "$User@$HostName"

$smoke = $Origin -replace '^remote', 'smoke'          # remote -> smoke, remote3 -> smoke3
$marker = if ($Origin -eq 'remote') { 'ALL_DONE' } else { "ALL_DONE.$Origin" }
$paths = @("results/$Origin", "results/$marker", "logs/$Origin")
if ($IncludeSmoke) { $paths += @("results/$smoke", "results/ALL_DONE.$smoke", "logs/$smoke") }
if ($IncludeSynthetic) { $paths += @("work/synth/$Origin") }

function Get-AllowedPattern {
  # the only relative paths that are copied out of the downloaded tarball
  $o = '(' + [regex]::Escape($Origin) + '|' + [regex]::Escape($smoke) + ')'
  $name = '[A-Za-z0-9_.-]+'
  return '^(' + (@(
    "results/$o/$name/${name}__s\d+\.parquet",
    ('results/' + [regex]::Escape($marker)),
    ('results/ALL_DONE\.' + [regex]::Escape($smoke)),
    "logs/$o/.+\.(log|out|json)",
    ('work/synth/' + [regex]::Escape($Origin) + "/$name/$name\.(parquet|json)")
  ) -join '|') + ')$'
}

$remoteTgz = '/tmp/ectype-compete-collect.tgz'
$cmd = "cd '$RemoteDir/benchmarks/compete' && tar czf $remoteTgz `$(ls -d $($paths -join ' ') 2>/dev/null) && ls -l $remoteTgz"
Write-Host "packing on $target ..."
& ssh @sshArgs $target $cmd
if ($LASTEXITCODE -ne 0) { throw "remote tar failed ($LASTEXITCODE)" }

$stage = Join-Path ([IO.Path]::GetTempPath()) ("ectype-collect-" + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $stage | Out-Null
$local = Join-Path $stage 'collect.tgz'
& scp @scpArgs "${target}:$remoteTgz" $local
if ($LASTEXITCODE -ne 0) { throw "scp failed ($LASTEXITCODE)" }
$x = Join-Path $stage 'x'
New-Item -ItemType Directory -Path $x | Out-Null
& (Join-Path $env:SystemRoot 'System32\tar.exe') -xzf $local -C $x
if ($LASTEXITCODE -ne 0) { throw "extract failed ($LASTEXITCODE)" }

# copy only expected files (no path escapes: every source must lie under the staging folder)
$allowed = Get-AllowedPattern
$copied = 0; $rejected = 0
Get-ChildItem -LiteralPath $x -Recurse -File -Force | ForEach-Object {
  $full = [IO.Path]::GetFullPath($_.FullName)
  if (-not $full.StartsWith($x + '\', [StringComparison]::OrdinalIgnoreCase)) { $rejected++; return }
  $rel = $full.Substring($x.Length + 1).Replace('\', '/')
  if ($rel -notmatch $allowed -or $rel -match '\.\.') { $rejected++; return }
  $dest = Join-Path $compete ($rel.Replace('/', '\'))
  New-Item -ItemType Directory -Force -Path (Split-Path $dest) | Out-Null
  Copy-Item -LiteralPath $full -Destination $dest -Force
  $copied++
}
Remove-Item -Recurse -Force $stage
$rows = @(Get-ChildItem (Join-Path $compete "results\$Origin") -Recurse -Filter '*.parquet' -ErrorAction SilentlyContinue).Count
Write-Host "copied $copied file(s) ($rejected rejected); results/$Origin now holds $rows row file(s)"
if (Test-Path (Join-Path $compete "results\$marker")) {
  Write-Host "$marker marker present: every lane of the remote run has exited"
} else {
  Write-Host "$marker marker NOT present: the remote run has not finished, or a lane died"
}

if (-not $PythonExe) { $PythonExe = Join-Path $compete '.venv\Scripts\python.exe' }
$runPy = Join-Path $compete 'run.py'
if ($Origin -eq 'remote') {
  Write-Host "next: $PythonExe $runPy report"
} else {
  # the statuses that count are in the rows themselves
  $check = @($runPy, 'progress', '--origin', $Origin, '--methods', 'ectype-final', '--seeds', '0', '1', '2', '3', '4')
  if (Test-Path -LiteralPath $PythonExe) {
    & $PythonExe -X utf8 @check
    Write-Host "run.py progress exit code: $LASTEXITCODE (0 = every expected row is there and ok)"
  } else {
    Write-Host "no python at $PythonExe (pass -PythonExe); check the rows with:"
    Write-Host "  python $($check -join ' ')"
  }
  Write-Host "next (gate):   python $runPy compare --base remote2 --new $Origin --base-method ectype-chain --new-method ectype"
  Write-Host "next (report): python $runPy report --origins remote remote2 $Origin"
}
