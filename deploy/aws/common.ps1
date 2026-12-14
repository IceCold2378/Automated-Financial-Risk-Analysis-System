# Shared by the scripts in this folder.
$ErrorActionPreference = 'Stop'
$Aws = @('--profile', 'fintech', '--region', 'us-east-2')
$DbId = 'fintech-db'

function Invoke-Aws {
    $out = & aws @args @Aws
    if ($LASTEXITCODE -ne 0) { throw "aws $($args -join ' ') failed" }
    $out
}

function Get-Server {
    $id, $state = (Invoke-Aws ec2 describe-instances --filters 'Name=tag:Name,Values=fintech-assistant' `
        "Name=instance-state-name,Values=pending,running,stopping,stopped" `
        --query 'Reservations[].Instances[].[InstanceId,State.Name]' --output text) -split '\s+'
    if (-not $id) { throw 'No fintech-assistant server found.' }
    [pscustomobject]@{ Id = $id; State = $state }
}

function Get-DbState {
    Invoke-Aws rds describe-db-instances --db-instance-identifier $DbId --query 'DBInstances[0].DBInstanceStatus' --output text
}
