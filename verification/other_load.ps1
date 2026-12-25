# Prints the processor load every $Seconds seconds, in percent of all logical processors, as four numbers:
#   other   sum over all Windows processes except the three below
#   wsl     the WSL virtual machine (vmmemWSL), which contains the benchmark
#   system  the System process, which does work on behalf of others
#   whole   the whole PC. The rest, whole - other - wsl - system, belongs to no process (interrupts and the like).
# It stops when its reader is gone: quiet.py touches the file $Alive at every sample, and without that for two minutes the script ends.
param([int]$Seconds = 10, [string]$Alive)
$n = [Environment]::ProcessorCount
function Snap {
    $p = @{}
    Get-CimInstance Win32_PerfRawData_PerfProc_Process | ForEach-Object { if ($_.Name -ne '_Total' -and $_.Name -ne 'Idle') { $p["$($_.Name -replace '#.*', '')|$($_.IDProcess)"] = [double]$_.PercentProcessorTime } }
    $c = Get-CimInstance Win32_PerfRawData_PerfOS_Processor -Filter "Name='_Total'"
    @{ p = $p; t = [double]$c.Timestamp_Sys100NS; idle = [double]$c.PercentProcessorTime }
}
$a = Snap
while ($true) {
    Start-Sleep -Seconds $Seconds
    if (((Get-Date) - (Get-Item $Alive -ErrorAction SilentlyContinue).LastWriteTime).TotalSeconds -gt 120 -or -not (Test-Path $Alive)) { exit }
    $b = Snap; $dt = $b.t - $a.t; $other = 0.0; $wsl = 0.0; $system = 0.0
    foreach ($k in $b.p.Keys) {
        $d = $b.p[$k]; if ($a.p.ContainsKey($k)) { $d -= $a.p[$k] }   # a process that started since the last sample counts in full
        if ($d -lt 0) { continue }
        $name = $k.Split('|')[0]
        if ($name -like 'vmmem*') { $wsl += $d } elseif ($name -eq 'System') { $system += $d } else { $other += $d }
    }
    $f = 100 / $dt / $n
    [Console]::Out.WriteLine([string]::Format([Globalization.CultureInfo]::InvariantCulture, "load {0:F2} {1:F2} {2:F2} {3:F2}", $other * $f, $wsl * $f, $system * $f, 100 * (1 - ($b.idle - $a.idle) / $dt)))
    [Console]::Out.Flush(); $a = $b
}
