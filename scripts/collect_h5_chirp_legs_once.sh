#!/usr/bin/env bash
# 本机一键：只激励腿部(12 DoF) → 仿真 collect → 真机 chirp → real_vs_sim.png
#
# 手臂保持当前姿态不动（excite=legs）。PD 用默认 MOTOR_GROUPS（ankle_pitch 15.3/1.826）。
#
# 前置：Wbot-H5 可 SSH；wbot_deploy 在跑；机器人挂起、腿悬空。
#
#   cd /home/songhat/code_workspace/pace-sim2real-mjlab
#   bash scripts/collect_h5_chirp_legs_once.sh
#
# 每次输出到带时间戳目录：
#   data/h5_20dof_real_legs/YYYY-MM-DD_HH-MM-SS/
#   data/h5_20dof_sim_legs_30s_6hz/YYYY-MM-DD_HH-MM-SS/
#
# 可选环境变量：STAMP DURATION F0 F1 REMOTE SKIP_SIM=1 SKIP_REAL=1

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
REMOTE="${REMOTE:-Wbot-H5}"
REMOTE_DIR="${REMOTE_DIR:-/home/cat/songhat_workspace/pace_real/h5}"
STAMP="${STAMP:-$(date +%Y-%m-%d_%H-%M-%S)}"
BASE_DIR="${BASE_DIR:-$ROOT/data/h5_20dof_real_legs}"
OUT_DIR="${OUT_DIR:-$BASE_DIR/$STAMP}"
SIM_DIR="${SIM_DIR:-$ROOT/data/h5_20dof_sim_legs_30s_6hz/$STAMP}"
SIM_PT="${SIM_PT:-$SIM_DIR/chirp_data.pt}"
DURATION="${DURATION:-30}"
F0="${F0:-0.1}"
F1="${F1:-6.0}"
EXCITE=legs
TRAJ="$OUT_DIR/traj_legs.npz"
REMOTE_OUT="chirp_real_legs_${DURATION}s_${F1%.*}hz_${STAMP}.npz"
LOCAL_OUT="$OUT_DIR/$REMOTE_OUT"
PY="$ROOT/.venv/bin/python"
H5_XML="${PACE_ROBOT_XML:-/home/songhat/code_workspace/unitree_rl_mjlab/src/assets/robots/H5/xmls/h5_20dof.xml}"

mkdir -p "$OUT_DIR" "$SIM_DIR"
echo "[INFO] run stamp=$STAMP"
echo "[INFO] out=$OUT_DIR"
echo "[INFO] sim=$SIM_DIR"
cd "$ROOT"

export PACE_ROBOT_XML="$H5_XML"
export PACE_ROBOT_NAME=h5_20dof
unset PACE_ANKLE_PITCH_KP PACE_ANKLE_PITCH_KD PACE_ANKLE_PITCH_FORCE_SCALE || true

if [[ "${SKIP_SIM:-0}" != "1" ]]; then
  echo "[1/5] 仿真腿部 chirp (PD=默认) -> $SIM_PT"
  PYTHONPATH=.:src "$PY" -c "
from wbot_pace.wbot_pace_env_cfg import motor_groups, JOINT_ORDER
for n,g in zip(JOINT_ORDER, motor_groups()):
  if 'ankle_pitch' in n or n.startswith('left_hip') or n=='left_knee_joint':
    print(f'  {n:28s} kp={g.kp} kd={g.kd}')
"
  PYTHONPATH=.:src "$PY" -m wbot_pace.collect \
    --duration "$DURATION" --min_frequency "$F0" --max_frequency "$F1" \
    --amp_scale 1.0 --excite "$EXCITE" --publish_hz 50 --device cuda:0 \
    --output "$SIM_PT"
else
  echo "[1/5] 跳过仿真 (SKIP_SIM=1)，使用 $SIM_PT"
  [[ -f "$SIM_PT" ]] || { echo "[ERR] 缺少 $SIM_PT"; exit 1; }
fi

if [[ "${SKIP_REAL:-0}" == "1" ]]; then
  echo "[INFO] SKIP_REAL=1，仅仿真完成"
  exit 0
fi

echo "[2/5] 导出真机腿部轨迹 -> $TRAJ"
PACE_ROBOT_NAME=h5_20dof PYTHONPATH=. "$PY" -m wbot_pace.export_real_traj \
  --duration "$DURATION" --min_frequency "$F0" --max_frequency "$F1" \
  --amp_scale 1.0 --excite "$EXCITE" --publish_hz 50 --output "$TRAJ"

echo "[3/5] 同步到 $REMOTE:$REMOTE_DIR"
ssh "$REMOTE" "mkdir -p '$REMOTE_DIR'"
scp -q "$ROOT/wbot_pace/real/wbot_pace_chirp_real.py" "$TRAJ" "$REMOTE:$REMOTE_DIR/"
# 真机脚本读 traj.npz 文件名；复制一份固定名
ssh "$REMOTE" "cp -f $REMOTE_DIR/$(basename "$TRAJ") $REMOTE_DIR/traj.npz"

echo "[4/5] 真机采集（约 $((DURATION + 15)) s）-> $REMOTE_OUT"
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

echo "[5/5] 拉回并生成对比图"
scp -q "$REMOTE:$REMOTE_DIR/$REMOTE_OUT" "$LOCAL_OUT"
PYTHONPATH=. "$PY" -m wbot_pace.convert_real \
  --log "$LOCAL_OUT" \
  --output "$OUT_DIR/chirp_data.pt" \
  --sim "$SIM_PT"

echo
echo "完成 (excite=$EXCITE):"
echo "  sim : $SIM_PT"
echo "  log : $LOCAL_OUT"
echo "  pt  : $OUT_DIR/chirp_data.pt"
echo "  图  : $OUT_DIR/real_vs_sim.png"
