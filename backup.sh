#!/bin/bash
# 备份小满的内心：把 brain/ 打成带时间戳的压缩包，保留最近 7 份。
set -e
APP_DIR="$(cd "$(dirname "$0")" && pwd)"
STAMP="$(date +%Y%m%d-%H%M%S)"
mkdir -p "$APP_DIR/snapshots"
tar -czf "$APP_DIR/snapshots/brain-$STAMP.tar.gz" -C "$APP_DIR" brain
ls -1t "$APP_DIR/snapshots"/brain-*.tar.gz 2>/dev/null | tail -n +8 | xargs -r rm -f
echo "已备份：brain-$STAMP.tar.gz"
