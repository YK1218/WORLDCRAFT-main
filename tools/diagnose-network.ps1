# Collects everything needed to see why a phone can't reach WorldCraft. Read-only: changes nothing.
$ErrorActionPreference = 'Continue'
$root = Split-Path -Parent $PSScriptRoot
$out = Join-Path $root 'netdiag.log'
$port = 8000
$envFile = Join-Path $root '.env'
if (Test-Path $envFile) {
    $m = Select-String -Path $envFile -Pattern '^\s*WORLDCRAFT_PORT\s*=\s*(\d+)' | Select-Object -First 1
    if ($m) { $port = [int]$m.Matches[0].Groups[1].Value }
}

function Section($t) { "`r`n===== $t =====" }

& {
    "netdiag $(Get-Date)  port=$port"

    Section 'IPv4 addresses'
    Get-NetIPAddress -AddressFamily IPv4 -ErrorAction SilentlyContinue |
        Select-Object InterfaceAlias, IPAddress, PrefixLength, PrefixOrigin, AddressState | Format-Table -AutoSize | Out-String -Width 220

    Section 'Adapters (up)'
    Get-NetAdapter -ErrorAction SilentlyContinue | Where-Object Status -eq 'Up' |
        Select-Object Name, InterfaceDescription, MediaType, LinkSpeed | Format-Table -AutoSize | Out-String -Width 220

    Section 'IP configuration (gateways)'
    Get-NetIPConfiguration -ErrorAction SilentlyContinue | Where-Object { $_.IPv4DefaultGateway } |
        ForEach-Object { "{0}: {1}  gw {2}" -f $_.InterfaceAlias, ($_.IPv4Address.IPAddress -join ','), ($_.IPv4DefaultGateway.NextHop -join ',') }

    Section 'Network profiles (Public blocks inbound unless a rule allows it)'
    Get-NetConnectionProfile -ErrorAction SilentlyContinue |
        Select-Object Name, InterfaceAlias, NetworkCategory, IPv4Connectivity | Format-Table -AutoSize | Out-String -Width 220

    Section 'Address run.py prints for the phone'
    $py = Join-Path $root '.venv\Scripts\python.exe'
    if (Test-Path $py) { & $py -c "import sys; sys.path.insert(0, r'$root'); import run; print(run.lan_ip())" 2>&1 }

    Section "Who is listening on port $port"
    Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue | ForEach-Object {
        $p = Get-Process -Id $_.OwningProcess -ErrorAction SilentlyContinue
        "{0}:{1}  pid {2}  {3}" -f $_.LocalAddress, $_.LocalPort, $_.OwningProcess, $p.Path
    }

    Section 'Firewall profiles'
    Get-NetFirewallProfile -ErrorAction SilentlyContinue |
        Select-Object Name, Enabled, DefaultInboundAction, AllowLocalFirewallRules | Format-Table -AutoSize | Out-String -Width 220

    Section 'Inbound firewall rules for python / port'
    $rules = Get-NetFirewallRule -Direction Inbound -ErrorAction SilentlyContinue
    foreach ($r in $rules) {
        $app = $r | Get-NetFirewallApplicationFilter -ErrorAction SilentlyContinue
        $pf = $r | Get-NetFirewallPortFilter -ErrorAction SilentlyContinue
        $hitApp = $app.Program -match 'python'
        $hitPort = ($pf.LocalPort -contains "$port") -or ($r.DisplayName -match 'WorldCraft')
        if ($hitApp -or $hitPort) {
            "{0} | enabled={1} action={2} profile={3} program={4} proto={5} port={6}" -f `
                $r.DisplayName, $r.Enabled, $r.Action, $r.Profile, $app.Program, $pf.Protocol, ($pf.LocalPort -join ',')
        }
    }

    Section '.env (server settings)'
    if (Test-Path $envFile) { Select-String -Path $envFile -Pattern '^\s*WORLDCRAFT_(HOST|PORT|HTTPS)\s*=' | ForEach-Object { $_.Line } }
    "certs folder exists: $(Test-Path (Join-Path $root 'certs\cert.pem'))"

    Section 'Local reachability'
    foreach ($ip in (Get-NetIPAddress -AddressFamily IPv4 -ErrorAction SilentlyContinue | Where-Object { $_.IPAddress -notlike '127.*' -and $_.IPAddress -notlike '169.254.*' }).IPAddress) {
        $t = Test-NetConnection -ComputerName $ip -Port $port -WarningAction SilentlyContinue
        "{0}:{1} -> {2}" -f $ip, $port, $t.TcpTestSucceeded
    }
} *>&1 | Out-File -FilePath $out -Encoding utf8 -Width 220

Write-Host "Wrote $out"
