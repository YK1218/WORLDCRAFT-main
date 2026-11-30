# Read-only: full firewall profile flags + the python allow rules' address/edge scope. Writes fwprofile.log.
$out = Join-Path (Split-Path -Parent $PSScriptRoot) 'fwprofile.log'
& {
    "fwprofile $(Get-Date)"
    foreach ($store in 'ActiveStore', 'PersistentStore') {
        "`r`n===== Profiles ($store) ====="
        Get-NetFirewallProfile -PolicyStore $store -ErrorAction SilentlyContinue |
            Select-Object Name, Enabled, DefaultInboundAction, AllowInboundRules, AllowLocalFirewallRules, NotifyOnListen |
            Format-Table -AutoSize | Out-String -Width 200
    }
    "`r`n===== Group policy store (domain/GPO overrides) ====="
    Get-NetFirewallProfile -PolicyStore RSOP -ErrorAction SilentlyContinue |
        Select-Object Name, Enabled, DefaultInboundAction, AllowInboundRules | Format-Table -AutoSize | Out-String
    "`r`n===== Python allow rules: scope ====="
    Get-NetFirewallApplicationFilter -PolicyStore ActiveStore -ErrorAction SilentlyContinue |
        Where-Object { $_.Program -match 'python312\\python.exe' } | ForEach-Object {
            $r = $_ | Get-NetFirewallRule
            $a = $r | Get-NetFirewallAddressFilter
            $s = $r | Get-NetFirewallInterfaceTypeFilter
            "{0} dir={1} action={2} profile={3} enabled={4} remote={5} local={6} iftype={7} edge={8}" -f `
                $r.DisplayName, $r.Direction, $r.Action, $r.Profile, $r.Enabled, ($a.RemoteAddress -join ','), ($a.LocalAddress -join ','), $s.InterfaceType, $r.EdgeTraversalPolicy
        }
    "(end)"
} *>&1 | Out-File -FilePath $out -Encoding utf8 -Width 200
