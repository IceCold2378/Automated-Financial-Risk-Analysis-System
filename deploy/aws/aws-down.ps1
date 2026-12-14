# Turn everything off. Disks and data are kept (about $5 a month).
. "$PSScriptRoot\common.ps1"
$server = Get-Server
if ($server.State -in 'running', 'pending') {
    Invoke-Aws ec2 stop-instances --instance-ids $server.Id --query 'StoppingInstances[0].CurrentState.Name' --output text
}
$db = Get-DbState
if ($db -eq 'available') {
    Invoke-Aws rds stop-db-instance --db-instance-identifier $DbId --query 'DBInstance.DBInstanceStatus' --output text
} elseif ($db -notin 'stopped', 'stopping') {
    Write-Warning "Database is '$db' and cannot be stopped yet. Run this again in a few minutes."
}
Write-Host 'Note: AWS restarts a stopped database after 7 days. Run aws-status.ps1 weekly.'
