# build_local.ps1 - builds a release on this PC the way .github/workflows/release.yml does on GitHub, without Actions.
#
#   powershell -ExecutionPolicy Bypass -File release\build_local.ps1 [-Out <folder>] [-Skip frame,windows,linux,package]
#                                     [-Engine auto|wsl|docker] [-Distro Ubuntu-22.04] [-Publish] [-AllowDirty]
#
# Builds the committed HEAD (git archive, so uncommitted changes are left out; -AllowDirty only silences the warning):
#   frame    the Frame bundle (aarch64): ONNX Runtime, ncnn, build, tests, bundle
#   windows  the Windows SteamVR driver with Visual Studio (as the workflow's pc-windows job)
#   linux    the Linux SteamVR driver
#   package  the release downloads (release/build_release.py)
# The Linux parts run on Ubuntu 22.04 (glibc 2.35, as the workflow's runners), in one of:
#   wsl     a WSL Ubuntu 22.04 (-Distro, default Ubuntu-22.04; `wsl --install -d Ubuntu-22.04` adds one next to others).
#           The Frame programs are cross-compiled (full speed) and their tests run through qemu. The first run installs
#           the build tools in that distro as root (release/local/wsl_setup.sh: apt packages only). Caches: ~/.cache/fht-build.
#   docker  Docker Desktop: an arm64 container (emulated, slow the first time) and an amd64 one. Caches: the Docker volume
#           fht-build-cache.
#   auto    (default) wsl if that distro exists, else docker.
# Output: <Out>\release\ (default out\local\release in the repo; out/ is git-ignored). Version: the v* tag on HEAD, else
# dev-<commit>. -Publish (tags only) uploads <Out>\release\* as a GitHub release with the GitHub CLI (gh), like the
# workflow's Publish step; release assets don't use the Actions artifact storage.
#
# Needs: git, WSL Ubuntu 22.04 or Docker Desktop, Visual Studio 2022 or its Build Tools with "Desktop development with
# C++" and CMake on PATH, and gh for -Publish.
param(
    [string]$Out = "",
    [ValidateSet("frame", "windows", "linux", "package")]
    [string[]]$Skip = @(),
    [ValidateSet("auto", "wsl", "docker")]
    [string]$Engine = "auto",
    [string]$Distro = "Ubuntu-22.04",
    [switch]$Publish,
    [switch]$AllowDirty
)
$ErrorActionPreference = "Stop"
$repo = Split-Path -Parent $PSScriptRoot
if (-not $Out) { $Out = Join-Path $repo "out\local" }
$Out = [System.IO.Path]::GetFullPath($Out)

function Say([string]$m) { Write-Host "[fht] $m" -ForegroundColor Cyan }
function Need([string]$cmd, [string]$why) {
    if (-not (Get-Command $cmd -ErrorAction SilentlyContinue)) { throw "$cmd not found: $why" }
}
function Run([string]$exe, [string[]]$argv) {
    & $exe @argv
    if ($LASTEXITCODE -ne 0) { throw "$exe failed (exit code $LASTEXITCODE)" }
}

Need git "install Git for Windows"
Push-Location $repo
try {
    $sha = (git rev-parse --short=7 HEAD).Trim()
    $ErrorActionPreference = "Continue"  # git's "no tag" message on stderr isn't an error here
    $tag = (git describe --exact-match --tags --match "v*" HEAD 2>$null)
    $ok = ($LASTEXITCODE -eq 0)
    $ErrorActionPreference = "Stop"
    if (-not $ok -or -not $tag) { $tag = "" }
    $version = if ($tag) { $tag.Trim() } else { "dev-$sha" }
    $dirty = git status --porcelain --untracked-files=no
    if ($dirty -and -not $AllowDirty) {
        Write-Host "[fht] Note: uncommitted changes are not built (this builds commit $sha). -AllowDirty hides this note." -ForegroundColor Yellow
    }
    if ($Publish -and -not $tag) { throw "-Publish needs a v* tag on HEAD (this is $version)" }

    New-Item -ItemType Directory -Force -Path $Out | Out-Null
    $src = Join-Path $Out "src.tar"
    Say "Exporting commit $sha ($version)"
    # LF line endings, as on GitHub's Linux runners (.gitattributes keeps *.sh LF either way)
    Run git @("-c", "core.autocrlf=false", "-c", "core.eol=lf", "archive", "--format=tar", "-o", $src, "HEAD")
} finally { Pop-Location }

$needLinux = -not ($Skip -contains "frame" -and $Skip -contains "linux" -and $Skip -contains "package")
$ctx = Join-Path $repo "release\local"
function HaveDistro([string]$name) {
    if (-not (Get-Command wsl -ErrorAction SilentlyContinue)) { return $false }
    $list = (& wsl -l -q) -replace "`0", "" | ForEach-Object { $_.Trim() } | Where-Object { $_ }
    return [bool]($list | Where-Object { $_ -eq $name })
}
if ($needLinux -and $Engine -eq "auto") { $Engine = if (HaveDistro $Distro) { "wsl" } else { "docker" } }
# Run a command in the WSL distro (bash -c); -Root runs it as root.
function InWsl([string]$cmd, [switch]$Root) {
    $u = if ($Root) { @("-u", "root") } else { @() }
    Run wsl (@("-d", $Distro) + $u + @("--exec", "bash", "-c", $cmd))
}
if ($needLinux -and $Engine -eq "wsl") {
    if (-not (HaveDistro $Distro)) { throw "WSL distro $Distro not found: wsl --install -d Ubuntu-22.04 (or -Engine docker)" }
    $outW = ((& wsl -d $Distro --exec wslpath -a ($Out -replace "\\", "/")) | Out-String).Trim()
    if (-not $outW) { throw "couldn't map $Out into $Distro" }
    Say "Linux parts in WSL ($Distro)"
    # Full path in the default user's home (root's $HOME differs, and the setup step runs as root)
    $homeW = ((& wsl -d $Distro --exec bash -c 'echo $HOME') | Out-String).Trim()
    if (-not $homeW) { throw "couldn't read the home folder in $Distro" }
    $W = "$homeW/.cache/fht-build"
    InWsl "set -e; rm -rf $W/src && mkdir -p $W/src && tar -xf '$outW/src.tar' -C $W/src"
    $ErrorActionPreference = "Continue"
    & wsl -d $Distro --exec bash -c "command -v aarch64-linux-gnu-g++ && command -v qemu-aarch64-static && command -v patchelf && command -v ccache && dpkg -s libegl-dev:arm64" *> $null
    $ready = ($LASTEXITCODE -eq 0)
    $ErrorActionPreference = "Stop"
    if (-not $ready) {
        Say "Installing the build tools in $Distro (apt, as root; first time only)"
        InWsl "bash $W/src/release/local/wsl_setup.sh" -Root
    }
}
if ($needLinux -and $Engine -eq "docker") {
    Need docker "install Docker Desktop (WSL 2 engine) and start it, or use WSL: wsl --install -d Ubuntu-22.04"
    $ErrorActionPreference = "Continue"
    & docker info *> $null
    $ok = ($LASTEXITCODE -eq 0)
    $ErrorActionPreference = "Stop"
    if (-not $ok) { throw "Docker isn't running: start Docker Desktop" }
}
# Run a script from the exported source inside a build container; /io is $Out.
function InContainer([string]$platform, [string]$image, [string]$script) {
    $cmd = "set -e; mkdir -p /src && tar -xf /io/src.tar -C /src && bash /src/release/local/$script"
    Run docker @("run", "--rm", "--platform", $platform, "-v", "${Out}:/io", "-v", "fht-build-cache:/cache", $image, "bash", "-c", $cmd)
}

if (-not ($Skip -contains "frame")) {
    if ($Engine -eq "wsl") {
        Say "Frame bundle (cross-compiled in WSL; tests through qemu)"
        InWsl "bash $W/src/release/local/frame_cross.sh $W/src $W/arm64 '$outW' $version"
    } else {
        Say "Frame bundle (arm64 container; the first run builds ncnn under emulation and takes a while)"
        Run docker @("build", "--platform", "linux/arm64", "-t", "fht-build:arm64", $ctx)
        InContainer "linux/arm64" "fht-build:arm64" "frame.sh /src /cache/arm64 /io $version"
    }
}

if (-not ($Skip -contains "linux")) {
    Say "Linux SteamVR driver"
    if ($Engine -eq "wsl") {
        InWsl "bash $W/src/release/local/pc_linux.sh $W/src '$outW'"
    } else {
        Run docker @("build", "--platform", "linux/amd64", "-t", "fht-build:amd64", $ctx)
        InContainer "linux/amd64" "fht-build:amd64" "pc_linux.sh /src /io"
    }
}

if (-not ($Skip -contains "windows")) {
    Say "Windows SteamVR driver (Visual Studio)"
    # Visual Studio's own CMake: a cmake from MSYS/Git Bash/Cygwin on PATH mangles Windows paths and lacks the VS generator
    $cmake = $null
    $vswhere = Join-Path ${env:ProgramFiles(x86)} "Microsoft Visual Studio\Installer\vswhere.exe"
    if (Test-Path $vswhere) {
        $vs = (& $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath | Select-Object -First 1)
        if ($vs) {
            $c = Join-Path $vs "Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe"
            if (Test-Path $c) { $cmake = $c }
        }
    }
    if (-not $cmake) {
        $c = Get-Command cmake -ErrorAction SilentlyContinue
        if ($c -and $c.Source -notmatch '(?i)msys|cygwin|mingw|\\usr\\bin') { $cmake = $c.Source }
    }
    if (-not $cmake) { throw "no Windows CMake found: add 'C++ CMake tools for Windows' in the Visual Studio Installer (Desktop development with C++)" }
    Say "Using $cmake"
    $winSrc = Join-Path $Out "src-windows"
    $winBuild = Join-Path $Out "build-windows"
    # git archive dates every file at its commit, so after building a newer commit an older one looks up to date to
    # MSBuild, which then links stale objects. A different commit gets a fresh build folder (the driver alone is quick).
    $winStamp = Join-Path $winBuild "fht-commit.txt"
    if ((Test-Path $winBuild) -and (-not (Test-Path $winStamp) -or (Get-Content $winStamp -Raw).Trim() -ne $sha)) {
        Remove-Item -Recurse -Force $winBuild
    }
    if (Test-Path $winSrc) { Remove-Item -Recurse -Force $winSrc }
    New-Item -ItemType Directory -Force -Path $winSrc | Out-Null
    $tarExe = Join-Path $env:SystemRoot "System32\tar.exe"
    if (-not (Test-Path $tarExe)) { $tarExe = "tar" }
    Run $tarExe @("-xf", $src, "-C", $winSrc)
    Run $cmake @("-S", $winSrc, "-B", $winBuild, "-A", "x64", "-DFHT_BUILD_TESTS=OFF")
    Run $cmake @("--build", $winBuild, "--config", "Release", "--target", "driver_fht")
    Set-Content -Path $winStamp -Value $sha
    Remove-Item (Join-Path $winBuild "fht\bin\win64\*") -Include *.pdb, *.lib, *.exp -ErrorAction SilentlyContinue
    $dest = Join-Path $Out "pc-windows"
    if (Test-Path $dest) { Remove-Item -Recurse -Force $dest }
    New-Item -ItemType Directory -Force -Path $dest | Out-Null
    Copy-Item -Recurse (Join-Path $winBuild "fht") $dest
}

if (-not ($Skip -contains "package")) {
    Say "Release downloads"
    if ($Engine -eq "wsl") {
        InWsl "bash $W/src/release/local/package.sh $W/src $W/amd64 '$outW'"
    } else {
        Run docker @("build", "--platform", "linux/amd64", "-t", "fht-build:amd64", $ctx)
        InContainer "linux/amd64" "fht-build:amd64" "package.sh /src /cache/amd64 /io"
    }
    Say "Done: $(Join-Path $Out 'release')"
    Get-ChildItem (Join-Path $Out "release") | Format-Table Name, Length -AutoSize
}

if ($Publish) {
    Need gh "install the GitHub CLI and run 'gh auth login'"
    Say "Publishing $version"
    Push-Location $repo
    try {
        $files = Get-ChildItem (Join-Path $Out "release") -File | ForEach-Object { $_.FullName }
        Run gh (@("release", "create", $version, "--generate-notes") + $files)
    } finally { Pop-Location }
}
