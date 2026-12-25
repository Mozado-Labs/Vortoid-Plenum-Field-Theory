#!/usr/bin/env bash
set -euo pipefail

# VPFT Remote Agent & Linux/WSL2 Environment Bootstrap
# Executed automatically by Antigravity Remote Agents via .agents/environment.json

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

export PATH="$HOME/.local/bin:$HOME/.elan/bin:$PATH"

# Persist PATH, Drive folder ID, headless Colab keyring, and git credential helper across non-interactive Antigravity Remote shells
if [ -d "/opt/antigravity" ]; then
    sed -i '/case \$- in/,/esac/d' "$HOME/.bashrc" 2>/dev/null || true
    touch "$HOME/.bashrc"
    PATH_LINE='export PATH="$HOME/.local/bin:$HOME/.elan/bin:$PATH"'
    DRIVE_LINE='export VPFT_DRIVE_FOLDER_ID="17E6qiqI1NrsJuD_yAyMzaiqr8lrRGmK9"'
    KEYRING_LINE='export PYTHON_KEYRING_BACKEND="keyrings.alt.file.PlaintextKeyring"'
    grep -qxF "$PATH_LINE" "$HOME/.bashrc" || echo "$PATH_LINE" >> "$HOME/.bashrc"
    grep -qxF "$DRIVE_LINE" "$HOME/.bashrc" || echo "$DRIVE_LINE" >> "$HOME/.bashrc"
    grep -qxF "$KEYRING_LINE" "$HOME/.bashrc" || echo "$KEYRING_LINE" >> "$HOME/.bashrc"
    export PYTHON_KEYRING_BACKEND="keyrings.alt.file.PlaintextKeyring"

    mkdir -p "$HOME/.config/python_keyring" "$HOME/.local/share/python_keyring"
    chmod 700 "$HOME/.config/python_keyring" "$HOME/.local/share/python_keyring"
    KEYRING_CFG="$HOME/.config/python_keyring/keyringrc.cfg"
    if [ ! -f "$KEYRING_CFG" ]; then
        cat > "$KEYRING_CFG" <<'EOF'
[backend]
default-keyring=keyrings.alt.file.PlaintextKeyring
EOF
    fi
    chmod 600 "$KEYRING_CFG"

    if [ -x "/opt/antigravity/bin/gh" ] && command -v git >/dev/null 2>&1; then
        HELPER_KEY="credential.https://github.com.helper"
        HELPER="!/opt/antigravity/bin/gh auth git-credential"
        if [ "$(git config --global --get-all "$HELPER_KEY" 2>/dev/null || true)" != "$(printf '\n%s' "$HELPER")" ]; then
            git config --global --replace-all "$HELPER_KEY" "" &&
                git config --global --add "$HELPER_KEY" "$HELPER" || true
        fi
    fi
fi

# 1. Create/update local .venv and install pft5 in editable mode
if command -v uv >/dev/null 2>&1; then
    if [ ! -d ".venv" ]; then
        uv venv .venv
    fi
    uv pip install --python .venv/bin/python -e .
else
    if [ ! -d ".venv" ]; then
        python3 -m venv .venv
    fi
    .venv/bin/pip install --upgrade pip -q
    .venv/bin/pip install -e . -q
fi

# 2. Install google-colab-cli (colab) + headless keyrings.alt for direct GPU execution
if ! command -v colab >/dev/null 2>&1; then
    if command -v uv >/dev/null 2>&1; then
        uv tool install --with keyrings.alt google-colab-cli || .venv/bin/pip install -q google-colab-cli keyrings.alt
    else
        .venv/bin/pip install -q google-colab-cli keyrings.alt
    fi
elif [ -d "/opt/antigravity" ] && [ -x "$HOME/.local/share/uv/tools/google-colab-cli/bin/python" ]; then
    if ! "$HOME/.local/share/uv/tools/google-colab-cli/bin/python" -c "import keyrings.alt" >/dev/null 2>&1; then
        uv tool install --force --with keyrings.alt google-colab-cli
    fi
fi
if [ -x ".venv/bin/colab" ] && ! command -v colab >/dev/null 2>&1; then
    mkdir -p "$HOME/.local/bin"
    ln -sf "$REPO_ROOT/.venv/bin/colab" "$HOME/.local/bin/colab"
fi

# 3. Optional Core Lean 4 v4.28.0 toolchain install (set VPFT_INSTALL_LEAN=1 when editing formal/VPFTCore.lean)
if [ "${VPFT_INSTALL_LEAN:-0}" = "1" ] && ! command -v lean >/dev/null 2>&1; then
    curl -sSf https://raw.githubusercontent.com/leanprover/elan/master/elan-init.sh | sh -s -- -y --default-toolchain "$(cat formal/lean-toolchain | tr -d '\r\n')"
    export PATH="$HOME/.elan/bin:$PATH"
fi

# 4. Fast (<1s) Proof DAG sanity check
.venv/bin/python src/pft5/proof_dag_engine.py --audit-json >/dev/null
echo "[VPFT setup_remote_env] Ready: python=$(.venv/bin/python --version), colab=$(command -v colab || echo '.venv/bin/colab'), DAG=PASS"
