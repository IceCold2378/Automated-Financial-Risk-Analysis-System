# Upload the committed (or staged) code. The server installs it when it boots.
. "$PSScriptRoot\common.ps1"
$account = Invoke-Aws sts get-caller-identity --query Account --output text
$bundle = Join-Path $env:TEMP 'fintech-app.tar.gz'
$repo = Resolve-Path "$PSScriptRoot\..\.."
git -C $repo archive --format=tar.gz -o $bundle (git -C $repo write-tree)
if ($LASTEXITCODE -ne 0) { throw 'git archive failed' }
Invoke-Aws s3 cp $bundle "s3://fintech-assistant-inbox-$account/deploy/app.tar.gz" --only-show-errors
$server = Get-Server
if ($server.State -eq 'running') {
    Invoke-Aws ec2 reboot-instances --instance-ids $server.Id
    Write-Host 'Uploaded. The server is rebooting to install it.'
} else {
    Write-Host 'Uploaded. It will be installed the next time you run: fintech up'
}
