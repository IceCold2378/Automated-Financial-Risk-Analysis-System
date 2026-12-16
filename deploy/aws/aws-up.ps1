# Turn everything on: database first, then the server (Airflow starts with it).
. "$PSScriptRoot\common.ps1"
$db = Get-DbState
if ($db -eq 'stopping') { throw 'The database is still stopping. Try again in a few minutes.' }
if ($db -eq 'stopped') { Invoke-Aws rds start-db-instance --db-instance-identifier $DbId --query 'DBInstance.DBInstanceStatus' --output text }
Write-Host 'Waiting for the database (usually 5-10 minutes)...'
$started = Get-Date
while (($db = Get-DbState) -ne 'available') {
    if (((Get-Date) - $started).TotalMinutes -gt 30) { throw "The database is still '$db' after 30 minutes." }
    Write-Host ('  {0:mm\:ss}  database is {1}' -f ((Get-Date) - $started), $db)
    Start-Sleep -Seconds 30
}

$server = Get-Server
if ($server.State -eq 'stopping') { Invoke-Aws ec2 wait instance-stopped --instance-ids $server.Id }
Invoke-Aws ec2 start-instances --instance-ids $server.Id --query 'StartingInstances[0].CurrentState.Name' --output text
Write-Host 'Waiting for the server to pass its health checks (2-5 minutes)...'
Invoke-Aws ec2 wait instance-status-ok --instance-ids $server.Id
Write-Host 'On. It switches itself off 4 hours from now. Airflow needs about 2 more minutes.'
Write-Host 'Airflow UI: .\deploy\aws\fintech airflow ui'
