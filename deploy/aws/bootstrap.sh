Content-Type: multipart/mixed; boundary="==BOUNDARY=="
MIME-Version: 1.0

--==BOUNDARY==
Content-Type: text/cloud-config

#cloud-config
cloud_final_modules:
  - [scripts-user, always]

--==BOUNDARY==
Content-Type: text/x-shellscript

#!/bin/bash
# EC2 user data: on every boot, install the latest code bundle from S3 if it changed.
exec > >(tee -a /var/log/fintech-setup.log | sed -u 's/^/[fintech] /' > /dev/console) 2>&1
set -euo pipefail
BUCKET=__BUCKET__
if [ ! -x /usr/local/bin/aws ]; then
  apt-get update -q >/dev/null && apt-get install -y -q unzip >/dev/null
  curl -sSfo /tmp/awscli.zip https://awscli.amazonaws.com/awscli-exe-linux-x86_64.zip
  unzip -qo /tmp/awscli.zip -d /tmp && /tmp/aws/install --update >/dev/null
fi
mkdir -p /opt/fintech/app
/usr/local/bin/aws s3 cp "s3://$BUCKET/deploy/app.tar.gz" /tmp/app.tar.gz --region us-east-2 --only-show-errors
new=$(sha256sum /tmp/app.tar.gz | cut -d' ' -f1)
if [ "$new" = "$(cat /opt/fintech/.deployed 2>/dev/null || true)" ]; then
  echo "code unchanged"
  exit 0
fi
tar -xzf /tmp/app.tar.gz -C /opt/fintech/app
bash /opt/fintech/app/deploy/aws/setup-server.sh "$BUCKET"
echo "$new" > /opt/fintech/.deployed
echo "deploy complete"
--==BOUNDARY==--
