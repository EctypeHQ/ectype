<#
.SYNOPSIS
  Build the tarball that is copied to the remote box.

.DESCRIPTION
  The tarball is cut from a git COMMIT with `git archive`, never from the working tree. It
  therefore holds exactly the tracked files of that commit under
    src/, benchmarks/ (including compete/), pyproject.toml, uv.lock, LICENSE, NOTICE, README.md
  (the editable build reads README.md as the package readme), minus the result folders
  benchmarks/results/ and benchmarks/compete/results/, plus one generated file:
    benchmarks/compete/ENGINE_COMMIT   {"commit", "tree" (git tree id of src/ectype), "packed_at"}
  which the harness copies into every result row, since the box has no .git.

  What cannot get in, and why:
    - untracked or git-ignored files (.venv, data, logs, work, dist, akv.toml, results/private*,
      anything a tool dropped into the tree): `git archive` only reads the commit;
    - anything outside the repository: a commit has no such paths, symbolic links and
      submodules in the selection are refused, and the only files added from disk are the
      stamp this script writes and, with -IncludeSynthcityEnv, two named files whose resolved
      paths must lie inside the repository;
    - tracked files that should never travel: the script refuses to pack when the selection
      contains a path under internal/, a folder named private*, akv.toml, .env*, a key or
      credentials file, or when `git grep` finds a credential pattern in the selected files.
  After writing the tarball the script lists it again and fails unless its entries are exactly
  the expected set.

  By default the script refuses to run while the working tree differs from the commit under
  the packed paths, so that what you tested is what you send. -AllowDirty packs the commit
  anyway and prints what is left out.

  -ListOnly makes every check above and prints the paths the tarball would hold, one per line,
  on standard output (messages go to standard error). It writes nothing: no tarball, no stamp,
  no temporary file. The list is the set the finished tarball is verified against, so a real
  run either produces exactly these entries or deletes the tarball and fails.

.PARAMETER Commit
  The commit to pack (default HEAD).

.PARAMETER IncludeSynthcityEnv
  Also add benchmarks/compete/envs/synthcity/pyproject.toml and uv.lock from the working tree
  (they are not tracked). Only the first pass, which runs the competitors, needs them; the
  final pass (Ectype's methods) does not.

.PARAMETER ListOnly
  Check and list what would be packed; write nothing.

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File benchmarks\compete\remote\pack.ps1

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File benchmarks\compete\remote\pack.ps1 -ListOnly > would-pack.txt
#>
[CmdletBinding()]
param(
  [string]$OutDir = '',
  [string]$Commit = 'HEAD',
  [switch]$AllowDirty,
  [switch]$IncludeSynthcityEnv,
  [switch]$ListOnly
)
$ErrorActionPreference = 'Stop'
if (-not $OutDir) { $OutDir = Join-Path $PSScriptRoot 'dist' }

$repo = (Resolve-Path (Join-Path $PSScriptRoot '..\..\..')).Path.TrimEnd('\')
$pyproject = Join-Path $repo 'pyproject.toml'
if (-not (Test-Path $pyproject) -or -not (Select-String -Path $pyproject -Pattern '^name = "ectype(-data|hq)?"$' -Quiet)) {
  throw "$repo is not the ectype repository root"
}

# With -ListOnly standard output carries the list and nothing else.
function Write-Note {
  param([string]$Text)
  if ($ListOnly) { [Console]::Error.WriteLine($Text) } else { Write-Host $Text }
}

function Invoke-Git {
  param([Parameter(Mandatory = $true)][string[]]$GitArgs, [int[]]$OkCodes = @(0))
  $out = & git -C $repo -c core.quotepath=off @GitArgs
  if ($OkCodes -notcontains $LASTEXITCODE) { throw "git $($GitArgs -join ' ') failed with exit code $LASTEXITCODE" }
  return $out
}

$top = [string](Invoke-Git @('rev-parse', '--show-toplevel'))
if ([IO.Path]::GetFullPath($top).TrimEnd('\') -ne [IO.Path]::GetFullPath($repo).TrimEnd('\')) {
  throw "$repo is not the top of a git checkout (git says $top)"
}
$full = [string](Invoke-Git @('rev-parse', '--verify', "$Commit^{commit}"))
$head = [string](Invoke-Git @('rev-parse', 'HEAD'))
$srcTree = [string](Invoke-Git @('rev-parse', "${full}:src/ectype"))

$include = @('src', 'benchmarks', 'pyproject.toml', 'uv.lock', 'LICENSE', 'NOTICE', 'README.md')
$excludePrefixes = @('benchmarks/results/', 'benchmarks/compete/results/')
$excludeSpecs = @(':(exclude)benchmarks/results', ':(exclude)benchmarks/compete/results')
$secretName = '^(\.env.*|.*\.pem|.*\.key|.*\.p12|.*\.pfx|id_[a-z0-9]+(\.pub)?|akv\.toml|credentials.*|.*secret.*|\.netrc|\.pypirc)$'
$secretText = @('sk-ant-[A-Za-z0-9_-]{20,}', 'AKIA[0-9A-Z]{16}', '-----BEGIN [A-Z ]*PRIVATE KEY-----',
                'ghp_[A-Za-z0-9]{36}', 'github_pat_[A-Za-z0-9_]{40,}', 'xox[abprs]-[A-Za-z0-9-]{10,}',
                'hf_[A-Za-z0-9]{30,}', 'sk-[A-Za-z0-9]{40,}')
# paths that must never be in the tarball, whatever the commit holds
$forbiddenPath = '(^|/)internal/|(^|/)private[^/]*/|(^|/)akv\.toml$|(^|/)\.git(/|$)|(^|/)\.venv/|^benchmarks/data/|^benchmarks/results/|^benchmarks/compete/(results|logs|work)/|(^|/)\.env|^\.\.|/\.\./|^/|^[A-Za-z]:'

# 1. the working tree must be the commit (unless told otherwise) ---------------------------
if ($full -eq $head) {
  $dirty = @(Invoke-Git (@('status', '--porcelain', '--untracked-files=all', '--') + $include + $excludeSpecs))
  if ($dirty.Count -gt 0) {
    Write-Note "the working tree differs from commit $($full.Substring(0, 12)) under the packed paths:"
    $dirty | Select-Object -First 30 | ForEach-Object { Write-Note "  $_" }
    if (-not $AllowDirty) {
      throw 'nothing was packed: the tarball is cut from the commit, so these changes would be left out. Commit them, or pass -AllowDirty to pack the commit without them.'
    }
    Write-Note 'continuing (-AllowDirty): the tarball holds the commit, WITHOUT the changes listed above'
  }
} else {
  Write-Note "packing commit $($full.Substring(0, 12)), which is not HEAD ($($head.Substring(0, 12))); the working tree is not consulted"
}

# 2. the selection: tracked files of the commit, minus the result folders -----------------
$files = New-Object System.Collections.Generic.List[string]
$problems = New-Object System.Collections.Generic.List[string]
foreach ($line in @(Invoke-Git (@('ls-tree', '-r', $full, '--') + $include))) {
  if ($line -notmatch '^(\d{6}) (\w+) ([0-9a-f]+)\t(.+)$') { throw "cannot parse git ls-tree line: $line" }
  $mode = $Matches[1]; $rel = $Matches[4]
  if ($excludePrefixes | Where-Object { $rel.StartsWith($_) }) { continue }
  if ($mode -eq '120000') { $problems.Add("symbolic link: $rel") }
  elseif ($mode -eq '160000') { $problems.Add("submodule: $rel") }
  if ($rel -match $forbiddenPath) { $problems.Add("forbidden path: $rel") }
  if (($rel -split '/')[-1] -match $secretName) { $problems.Add("secret-like file name: $rel") }
  $files.Add($rel)
}
if ($problems.Count -gt 0) {
  $problems | ForEach-Object { Write-Note "REFUSED: $_" }
  throw "nothing was packed: commit $($full.Substring(0, 12)) tracks $($problems.Count) file(s) that must not be sent"
}
if ($files.Count -eq 0) { throw 'no files selected' }

# 3. credential scan over the selected files of the commit (names only, never the match) ---
$grepArgs = @('grep', '-I', '-l', '-E')
foreach ($pat in $secretText) { $grepArgs += @('-e', $pat) }
$grepArgs += @($full, '--') + $include + $excludeSpecs
$hits = @(Invoke-Git $grepArgs -OkCodes @(0, 1))
if ($hits.Count -gt 0) {
  $hits | ForEach-Object { Write-Note "SECRET? $_" }
  throw 'possible credentials found; nothing was packed'
}

# 4. files added from disk: the stamp, and on request the two synthcity project files ------
$expected = New-Object System.Collections.Generic.List[string]
$files | ForEach-Object { $expected.Add($_) }
$expected.Add('benchmarks/compete/ENGINE_COMMIT')
$addFromDisk = New-Object System.Collections.Generic.List[string]
if ($IncludeSynthcityEnv) {
  foreach ($name in @('pyproject.toml', 'uv.lock')) {
    $p = Join-Path $repo "benchmarks\compete\envs\synthcity\$name"
    if (-not (Test-Path -LiteralPath $p -PathType Leaf)) { throw "missing $p (needed by -IncludeSynthcityEnv)" }
    $item = Get-Item -LiteralPath $p -Force
    $resolved = [IO.Path]::GetFullPath($item.FullName)
    if (($item.Attributes -band [IO.FileAttributes]::ReparsePoint) -or
        -not $resolved.StartsWith($repo + '\', [StringComparison]::OrdinalIgnoreCase)) {
      throw "refusing to add ${p}: it is a link or lies outside the repository"
    }
    foreach ($pat in $secretText) {
      if (Select-String -LiteralPath $p -Pattern $pat -CaseSensitive -Quiet) { throw "possible credentials in $p; nothing was packed" }
    }
    $addFromDisk.Add($resolved.Replace('\', '/'))
    $expected.Add("benchmarks/compete/envs/synthcity/$name")
  }
}
# the same test the finished tarball gets in step 6, made before anything is written
$badExpected = @($expected | Where-Object { $_ -match $forbiddenPath })
if ($badExpected.Count -gt 0) {
  $badExpected | ForEach-Object { Write-Note "FORBIDDEN: $_" }
  throw 'nothing was packed: the selection contains a forbidden path'
}

if ($ListOnly) {
  $sorted = @($expected | Sort-Object -Unique)
  $sorted | ForEach-Object { [Console]::Out.WriteLine($_) }
  Write-Note "would pack $($sorted.Count) files from commit $full"
  Write-Note "src/ectype tree: $srcTree  (compare: git rev-parse <release commit>:src/ectype)"
  Write-Note 'nothing was written (-ListOnly)'
  return
}

$stage = Join-Path ([IO.Path]::GetTempPath()) ('ectype-pack-' + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $stage | Out-Null
$stampFile = Join-Path $stage 'ENGINE_COMMIT'
$stampJson = '{"commit": "' + $full + '", "tree": "' + $srcTree + '", "packed_at": "' +
             [DateTime]::UtcNow.ToString('yyyy-MM-ddTHH:mm:ssZ') + '"}'
[IO.File]::WriteAllText($stampFile, $stampJson + "`n", (New-Object Text.UTF8Encoding $false))
$archiveArgs = @('archive', '--format=tar.gz', '-o', '<out>', '--prefix=benchmarks/compete/',
                 "--add-file=$($stampFile.Replace('\', '/'))")
if ($addFromDisk.Count -gt 0) {
  $archiveArgs += '--prefix=benchmarks/compete/envs/synthcity/'
  foreach ($path in $addFromDisk) { $archiveArgs += "--add-file=$path" }
}

# 5. write the tarball ---------------------------------------------------------------------
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
$stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
$base = "ectype-compete-$stamp-$($full.Substring(0, 12))"
$out = Join-Path $OutDir "$base.tgz"
$list = Join-Path $OutDir "$base.files.txt"
$archiveArgs[3] = $out
$archiveArgs += @('--prefix=', $full, '--') + $include + $excludeSpecs
try {
  Invoke-Git $archiveArgs | Out-Null
} finally {
  Remove-Item -Recurse -Force $stage
}

# 6. verify the archive: exactly the expected files, nothing forbidden --------------------
$tar = Join-Path $env:SystemRoot 'System32\tar.exe'
$entries = @(& $tar -tzf $out | Where-Object { $_ -and -not $_.EndsWith('/') -and $_ -ne 'pax_global_header' })
if ($LASTEXITCODE -ne 0) { Remove-Item -Force $out; throw "listing the tarball failed with exit code $LASTEXITCODE" }
$forbidden = @($entries | Where-Object { $_ -match $forbiddenPath })
$diff = @(Compare-Object ($expected | Sort-Object -Unique) ($entries | Sort-Object -Unique))
if ($forbidden.Count -gt 0 -or $diff.Count -gt 0) {
  $forbidden | ForEach-Object { Write-Host "FORBIDDEN: $_" }
  $diff | Select-Object -First 30 | ForEach-Object {
    Write-Host ("{0}: {1}" -f $(if ($_.SideIndicator -eq '<=') { 'MISSING from the tarball' } else { 'UNEXPECTED in the tarball' }), $_.InputObject)
  }
  Remove-Item -Force $out
  throw 'archive verification failed; the tarball was deleted'
}
[IO.File]::WriteAllText($list, (($entries | Sort-Object) -join "`n") + "`n", (New-Object Text.UTF8Encoding $false))

$sha = (Get-FileHash -Algorithm SHA256 -LiteralPath $out).Hash.ToLower()
$mb = [math]::Round((Get-Item $out).Length / 1MB, 2)
$topDirs = $entries | ForEach-Object { ($_ -split '/')[0..([math]::Min(2, ($_ -split '/').Count - 1))] -join '/' } |
  Group-Object | Sort-Object Name | ForEach-Object { "  {0,5}  {1}" -f $_.Count, $_.Name }
Write-Host "packed $($entries.Count) files ($mb MB) from commit $full"
Write-Host "src/ectype tree: $srcTree  (compare: git rev-parse <release commit>:src/ectype)"
Write-Host "contents by directory:"
$topDirs | Write-Host
Write-Host "tarball: $out"
Write-Host "sha256:  $sha"
Write-Host "file list: $list"
