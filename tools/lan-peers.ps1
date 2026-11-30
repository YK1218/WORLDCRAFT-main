# Read-only: can this laptop reach other devices on the Wi-Fi? (Router client isolation blocks this.)
$out = Join-Path (Split-Path -Parent $PSScriptRoot) 'lanpeers.log'
& {
    "lanpeers $(Get-Date)"
    $cfg = Get-NetIPConfiguration | Where-Object { $_.IPv4DefaultGateway } | Select-Object -First 1
    $me = $cfg.IPv4Address.IPAddress
    $gw = $cfg.IPv4DefaultGateway.NextHop
    $prefix = ($me -split '\.')[0..2] -join '.'
    "me=$me gateway=$gw subnet=$prefix.0/24"

    # Fast parallel ping sweep so the ARP table fills with devices that are awake.
    $ping = New-Object System.Collections.ArrayList
    1..254 | ForEach-Object {
        $p = New-Object System.Net.NetworkInformation.Ping
        [void]$ping.Add(@{ ip = "$prefix.$_"; task = $p.SendPingAsync("$prefix.$_", 800) })
    }
    Start-Sleep -Seconds 3
    "`r`n===== Answered ping ====="
    foreach ($x in $ping) {
        try { if ($x.task.Result.Status -eq 'Success') { "{0}  {1} ms" -f $x.ip, $x.task.Result.RoundtripTime } } catch {}
    }
    "`r`n===== ARP neighbours on Wi-Fi (devices the laptop can see at layer 2) ====="
    Get-NetNeighbor -AddressFamily IPv4 -InterfaceAlias $cfg.InterfaceAlias -ErrorAction SilentlyContinue |
        Where-Object { $_.State -in 'Reachable', 'Stale', 'Delay', 'Probe' -and $_.IPAddress -like "$prefix.*" } |
        Select-Object IPAddress, LinkLayerAddress, State | Format-Table -AutoSize | Out-String
    "(end)"
} *>&1 | Out-File -FilePath $out -Encoding utf8 -Width 200
