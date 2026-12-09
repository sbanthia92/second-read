# Scripted demo of Second Read in demo mode (no keys, no model calls).
# Regenerate from the repository root with: vhs docs/demo.tape
# Needs vhs (https://github.com/charmbracelet/vhs) and uv.
Output docs/demo.gif

Set Shell "bash"
Set FontSize 18
Set Width 1100
Set Height 700
Set Padding 20
Set TypingSpeed 40ms
Set Theme "Builtin Dark"

Hide
Type "cd $(mktemp -d) && uvx --from second-read secondread --help >/dev/null 2>&1 && clear"
Enter
Sleep 15s
Type "printf 'Mjallby won the 2025 Allsvenskan title with two games to spare.\n' > draft.md && clear"
Enter
Sleep 1s
Show

Type "cat draft.md"
Enter
Sleep 1.5s
Type "# Demo mode: placeholder findings, no keys, no model calls"
Enter
Sleep 1s
Type "uvx --from second-read secondread review draft.md --fake > report.md"
Enter
Sleep 4s
Type "grep -v '^$' report.md | head -n 22"
Enter
Sleep 8s
