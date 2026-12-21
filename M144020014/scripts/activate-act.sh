# Run with: source ~/桌面/phyai_team/activate-act.sh
if [[ ${BASH_SOURCE[0]} == "$0" ]]; then echo '請使用 source 載入本檔。'; exit 1; fi
_act_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/physical-ai26-course-project"
if [[ ! -x "$_act_dir/.venv/bin/python" ]]; then echo '找不到 ACT 環境。'; unset _act_dir; return 1; fi
cd "$_act_dir" || return 1
unset _act_dir
export PATH="$HOME/.local/bin:$PATH"
source .venv/bin/activate
# Keep uv run from restoring the incompatible CUDA 12.6 wheels in the course lock.
export UV_NO_SYNC=1
echo 'ACT / CUDA 12.8 · 請在此終端機執行 lerobot-train、make test 或 python scripts/store.py。'
