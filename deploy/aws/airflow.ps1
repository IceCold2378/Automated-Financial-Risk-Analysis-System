# Switch Airflow on or off, or open its web page.
param([Parameter(Mandatory)][ValidateSet('on', 'off', 'status', 'ui')][string]$Action)
. "$PSScriptRoot\common.ps1"
$flag = '/fintech-assistant/airflow'

switch ($Action) {
    { $_ -in 'on', 'off' } {
        Invoke-Aws ssm put-parameter --name $flag --type String --value $Action --overwrite --query Version --output text | Out-Null
        Write-Host "Airflow switched $Action. A running server applies this within a minute; it stays $Action until you change it."
    }
    'status' {
        "Airflow switch: $(Invoke-Aws ssm get-parameter --name $flag --query Parameter.Value --output text)"
        "Server:         $((Get-Server).State)"
    }
    'ui' {
        $server = Get-Server
        if ($server.State -ne 'running') { throw "The server is $($server.State). Run: fintech up" }
        if (-not (Get-Command session-manager-plugin -ErrorAction SilentlyContinue)) {
            throw 'Install the plugin once: winget install Amazon.SessionManagerPlugin (then open a new terminal).'
        }
        Write-Host 'Open http://localhost:8080 . Press Ctrl+C here to close the tunnel.'
        & aws ssm start-session --target $server.Id --document-name AWS-StartPortForwardingSession `
            --parameters 'portNumber=8080,localPortNumber=8080' @Aws
    }
}
