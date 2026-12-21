# Run with: source ~/桌面/phyai_team/activate-sim.sh
if [[ ${BASH_SOURCE[0]} == "$0" ]]; then echo '請使用 source 載入本檔。'; exit 1; fi
cd "$(dirname "${BASH_SOURCE[0]}")/physical-ai26-course-project" || return 1
export PATH="$HOME/.local/bin:$PATH"
source scripts/sim_env.sh
