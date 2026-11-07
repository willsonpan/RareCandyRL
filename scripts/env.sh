# Environment for this machine: the Mac (env_mac.sh) or PACE, Linux (env_pace.sh). Run from the repo root, then:
#   source scripts/env.sh
# The scripts in scripts/ all use this file, so the same copy works on both machines.
case "$(uname -s)" in
  Darwin) source scripts/env_mac.sh ;;
  *)      source scripts/env_pace.sh ;;
esac
