#!/usr/bin/env bash
# 本机一键：导出轨迹 → 真机 chirp 采集 → 拉回 → 转 chirp_data.pt + real_vs_sim.png
#
# 前置：Wbot-H5 可 SSH；真机已 source wbot_ros_env 且 wbot_deploy 在跑；机器人挂起、腿臂悬空。
#
#   cd /home/songhat/code_workspace/pace-sim2real-mjlab
#   bash scripts/collect_h5_chirp_real_once.sh

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
REMOTE="${REMOTE:-Wbot-H5}"
REMOTE_DIR="${REMOTE_DIR:-/home/cat/songhat_workspace/pace_real/h5}"
OUT_DIR="${OUT_DIR:-$ROOT/data/h5_20dof_real}"
SIM_PT="${SIM_PT:-$ROOT/data/h5_20dof_sim_30s_6hz/chirp_data.pt}"
DURATION="${DURATION:-30}"
F0="${F0:-0.1}"
F1="${F1:-6.0}"
STAMP="$(date +%H%M%S)"
TRAJ="$OUT_DIR/traj.npz"
REMOTE_OUT="chirp_real_${DURATION}s_${F1%.*}hz_${STAMP}.npz"
LOCAL_OUT="$OUT_DIR/$REMOTE_OUT"
PY="$ROOT/.venv/bin/python"

mkdir -p "$OUT_DIR"
cd "$ROOT"

if [[ ! -f "$SIM_PT" ]]; then
  echo "[ERR] 缺少仿真对比数据: $SIM_PT" >&2
  echo "      先跑仿真 collect，或改 SIM_PT=..." >&2
  exit 1
fi

echo "[1/4] 导出真机轨迹 -> $TRAJ"
PACE_ROBOT_NAME=h5_20dof PYTHONPATH=. "$PY" -m wbot_pace.export_real_traj \
  --duration "$DURATION" --min_frequency "$F0" --max_frequency "$F1" \
  --amp_scale 1.0 --publish_hz 50 --output "$TRAJ"

echo "[2/4] 同步脚本/轨迹到 $REMOTE:$REMOTE_DIR"
ssh "$REMOTE" "mkdir -p '$REMOTE_DIR'"
scp -q "$ROOT/wbot_pace/real/wbot_pace_chirp_real.py" "$TRAJ" "$REMOTE:$REMOTE_DIR/"
ssh "$REMOTE" "cp -f $REMOTE_DIR/$(basename "$TRAJ") $REMOTE_DIR/traj.npz"

echo "[3/4] 真机采集（约 $((DURATION + 15)) s）-> $REMOTE_OUT"
ssh "$REMOTE" "bash -lc '
  set +u
  if [ -f \"\$HOME/wbot_ros_env.sh\" ]; then
    source \"\$HOME/wbot_ros_env.sh\"
  else
    source /opt/ros/foxy/setup.bash
    source /opt/wbot/setup.bash
  fi
  cd $REMOTE_DIR
  python3 wbot_pace_chirp_real.py --traj traj.npz --out $REMOTE_OUT --yes
  ls -lah $REMOTE_OUT
'"

echo "[4/4] 拉回并生成对比图"
scp -q "$REMOTE:$REMOTE_DIR/$REMOTE_OUT" "$LOCAL_OUT"
PYTHONPATH=. "$PY" -m wbot_pace.convert_real \
  --log "$LOCAL_OUT" \
  --output "$OUT_DIR/chirp_data.pt" \
  --sim "$SIM_PT"

echo
echo "完成:"
echo "  log : $LOCAL_OUT"
echo "  pt  : $OUT_DIR/chirp_data.pt"
echo "  图  : $OUT_DIR/real_vs_sim.png"
