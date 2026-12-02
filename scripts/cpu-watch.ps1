<#
.SYNOPSIS
    Logs CPU use while a benchmark runs, split into the engine and everything else.

.DESCRIPTION
    Experts held in system RAM are computed on the CPU, so another busy process
    lowers decode speed and spoils a cell.  This samples every process's CPU
    time at a fixed interval and writes one CSV row per interval:

        time, total_pct, basalt_cores, other_cores, top_other, top_other_cores

    "cores" is CPU seconds used per second of wall time.  "other" is every
    process except basalt.exe and the idle process, the benchmark's own Python
    included.  The loop ends when the stop file appears.

.PARAMETER Out
    CSV file to append to; the header is written when the file is new.

.PARAMETER StopFile
    The loop ends once this file exists.

.PARAMETER IntervalS
    Seconds between samples (1 to 600).

.EXAMPLE
    pwsh -NoProfile -File scripts\cpu-watch.ps1 -Out work\cpu.csv -StopFile work\cpu.stop
#>
param(
    [Parameter(Mandatory = $true)][string]$Out,
    [Parameter(Mandatory = $true)][string]$StopFile,
    [int]$IntervalS = 10
)

# -- refuse arguments that could not produce a usable log ---------------------------------------
if ([string]::IsNullOrWhiteSpace($Out) -or [string]::IsNullOrWhiteSpace($StopFile)) {
    Write-Error "cpu-watch: -Out and -StopFile must both name a file"
    exit 2
}
if ($IntervalS -lt 1 -or $IntervalS -gt 600) {
    Write-Error "cpu-watch: -IntervalS must be from 1 to 600, not $IntervalS"
    exit 2
}

$inv = [System.Globalization.CultureInfo]::InvariantCulture
$cores = [Environment]::ProcessorCount

<#
.SYNOPSIS
    One sample: process id -> name and CPU seconds used so far.
#>
function Get-CpuSnapshot {
    $snap = @{}
    foreach ($p in Get-Process -ErrorAction SilentlyContinue) {
        # A protected process gives no CPU time; it is left out of both samples alike.
        if ($null -eq $p -or $null -eq $p.TotalProcessorTime) { continue }
        $snap[$p.Id] = @{ Name = $p.ProcessName; Cpu = $p.TotalProcessorTime.TotalSeconds }
    }
    return $snap
}

# -- the header, once ----------------------------------------------------------------------------
if (-not (Test-Path -LiteralPath $Out)) {
    "time,total_pct,basalt_cores,other_cores,top_other,top_other_cores" |
        Out-File -LiteralPath $Out -Encoding utf8
}

$prev = Get-CpuSnapshot
$clock = [System.Diagnostics.Stopwatch]::StartNew()

while (-not (Test-Path -LiteralPath $StopFile)) {
    Start-Sleep -Seconds $IntervalS
    $now = Get-CpuSnapshot
    $dt = $clock.Elapsed.TotalSeconds
    $clock.Restart()
    if ($dt -le 0) { $prev = $now; continue }

    # -- CPU seconds each process used in the interval, by name -----------------------------------
    $basalt = 0.0
    $byName = @{}
    foreach ($id in $now.Keys) {
        # A process id reused by another program in the interval is not the same process.
        if (-not $prev.ContainsKey($id) -or $prev[$id].Name -ne $now[$id].Name) { continue }
        $used = $now[$id].Cpu - $prev[$id].Cpu
        if ($used -le 0) { continue }
        $name = $now[$id].Name
        if ($name -eq "Idle") { continue }
        if ($name -eq "basalt") { $basalt += $used; continue }
        $byName[$name] = [double]$byName[$name] + $used
    }

    # -- everything but the engine, and the busiest of them ---------------------------------------
    $other = 0.0
    $topName = ""
    $topUsed = 0.0
    foreach ($name in $byName.Keys) {
        $other += $byName[$name]
        if ($byName[$name] -gt $topUsed) { $topUsed = $byName[$name]; $topName = $name }
    }

    $row = [string]::Format($inv, "{0},{1:F1},{2:F2},{3:F2},{4},{5:F2}",
        (Get-Date).ToString("HH:mm:ss", $inv),
        100.0 * ($basalt + $other) / ($dt * $cores),
        $basalt / $dt, $other / $dt,
        ($topName -replace ",", "_"), $topUsed / $dt)
    $row | Out-File -LiteralPath $Out -Encoding utf8 -Append
    $prev = $now
}
