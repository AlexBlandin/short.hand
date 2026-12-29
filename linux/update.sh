#!/usr/bin/env sh
./update-apt.sh

: # The "debissentials"
sudo apt install -y just git cargo python3 gcc clang tcc gdb autoconf automake make clang-tools curl wget micro ssh xz-utils gzip less zstd brotli snappy-tools 7zip sqlite-utils sqlite3-tools qemu-user qemu-system qemu-utils qemu-block-extra pkg-config pkgconf libpcsclite-dev pcscd linux-perf python3-full python3-dev ca-certificates build-essential python3-pip python3-setuptools python3-wheel python3-virtualenv 

: # The rest
uv self update
uv python install 3.15 3.13
uv python upgrade
uv tool install -p 3.15 -U ruff
uv tool install -p 3.15 -U ty@latest
uv tool install -p 3.15 -U pyrefly
uv tool install -p 3.15 -U zuban
uv tool install -p 3.15 -U tldr
uv tool install -p 3.15 -U hf
uv tool install -p 3.15 -U py-spy
uv tool install -p 3.15 -U nvitop
uv tool install -p 3.15 -U --with "av>=16.0.1" git-sim

zp install 0.17.0 --zls
zp install 0.17.1 --zls
zp use 0.17.1

rustup update
cargo binstall cargo-binstall --no-confirm || cargo install cargo-binstall
cargo binstall sccache --no-confirm
cargo binstall cargo-update --no-confirm

cargo binstall just --no-confirm
cargo binstall git-cliff --no-confirm
cargo binstall cargo-edit --no-confirm
cargo binstall cargo-deny --no-confirm
cargo binstall hyperfine --no-confirm
cargo binstall lsd --no-confirm
cargo binstall oxipng --no-confirm
cargo binstall jxl-oxide-cli --no-confirm
cargo binstall pastel --no-confirm
cargo binstall coreutils --no-confirm
cargo binstall findutils --no-confirm
cargo binstall starship --no-confirm
cargo binstall mergiraf --no-confirm
cargo binstall difftastic --no-confirm
cargo binstall presenterm --no-confirm
cargo binstall monolith --no-confirm
cargo binstall cargo-seek --no-confirm
cargo binstall cargo-generate --no-confirm
cargo binstall bacon --no-confirm
cargo binstall cargo-nextest --secure --no-confirm
cargo binstall b3sum --no-confirm
cargo binstall petname --no-confirm
cargo binstall bottom --no-confirm
cargo binstall bat --no-confirm
cargo binstall fd-find --no-confirm
cargo binstall mprocs --no-confirm
cargo binstall ripgrep --no-confirm
cargo binstall ripgrep_all --no-confirm
cargo binstall zoxide --no-confirm
cargo binstall xh --no-confirm
cargo binstall du-dust --no-confirm
cargo binstall fselect --no-confirm
cargo binstall resvg --no-confirm
cargo binstall mask --no-confirm
cargo binstall yazi-fm --no-confirm
cargo binstall mdsf --no-confirm
cargo binstall markless --no-confirm
cargo binstall sqruff --no-confirm
cargo binstall vortex-tui --no-confirm
cargo binstall git-stack git-branch-stash-cli --no-confirm
cargo binstall git-absorb --no-confirm
cargo binstall just-mcp --no-confirm
cargo install --git https://github.com/XAMPPRocky/tokei.git tokei --features all

bun upgrade
bun install -g --save-dev --save-exact @biomejs/biome
bun install -g --exact prettier
bun install -g @just-every/crawl
bun install -g markdownlint-cli2
bun install -g markdownlint-cli
bun install -g remark-cli
bun install -g pele
bun install -g @toon-format/cli
bun install -g jscpd jscpd-server
bun install -g knip
bun install -g aislop
bun install -g typescript-language-server typescript
bun install -g --trust agent-browser

bun install -g ccusage@latest
bun install -g ctx7@latest
: # bunx ctx7 setup

: # claude plugin marketplace update
: # claude plugin marketplace add AlexBlandin/Juzu
: # claude plugin marketplace add AlexBlandin/zig-tools
: # claude plugin add juzu@juzu-tools -s user
: # claude plugin add zig@zig-tools -s user
: # claude mcp add just-mcp -s user -- just-mcp --stdio
