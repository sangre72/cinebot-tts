#!/bin/bash
# TTS 데몬 2개 시작 스크립트
# 사용: ./start.sh [cosy|f5|all]

MODE=${1:-all}
THIS_DIR="$(cd "$(dirname "$0")" && pwd)"

start_cosy() {
  echo "[cosy_server] 시작 중 (port 15002)..."
  conda run -n cosyvoice uvicorn cosy_server:app \
    --host 0.0.0.0 --port 15002 \
    --workers 1 \
    --log-level info \
    --app-dir "$THIS_DIR" &
  COSY_PID=$!
  echo "[cosy_server] PID=$COSY_PID"
}

start_f5() {
  echo "[f5_server] 시작 중 (port 15003)..."
  conda run -n f5tts uvicorn f5_server:app \
    --host 0.0.0.0 --port 15003 \
    --workers 1 \
    --log-level info \
    --app-dir "$THIS_DIR" &
  F5_PID=$!
  echo "[f5_server] PID=$F5_PID"
}

case "$MODE" in
  cosy) start_cosy ;;
  f5)   start_f5 ;;
  all)  start_cosy; start_f5 ;;
  *)    echo "사용법: $0 [cosy|f5|all]"; exit 1 ;;
esac

echo "TTS 데몬 시작 완료. health check:"
sleep 3
curl -s http://localhost:15002/health 2>/dev/null && echo "" || echo "[cosy] 아직 기동 중..."
curl -s http://localhost:15003/health 2>/dev/null && echo "" || echo "[f5] 아직 기동 중..."
